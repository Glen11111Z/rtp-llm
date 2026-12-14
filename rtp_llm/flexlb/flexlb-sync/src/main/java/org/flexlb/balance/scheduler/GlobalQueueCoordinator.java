package org.flexlb.balance.scheduler;

import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.endpoint.WorkerEndpoint;
import org.flexlb.balance.eviction.EvictionManager;
import org.flexlb.balance.scheduler.RequestSlot.AdmissionHandle;
import org.flexlb.config.ConfigService;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.service.monitor.BatchSchedulerReporter;
import org.flexlb.telemetry.FlexlbTrace;
import org.flexlb.util.Logger;
import org.flexlb.util.PriorityNormalizer;

import java.util.ArrayDeque;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;
import java.util.concurrent.ScheduledExecutorService;

import java.util.concurrent.ConcurrentHashMap;

import java.util.ArrayList;

import org.flexlb.dao.route.RoleType;

import org.flexlb.config.RoutingConfig.QueuedRequestPolicy;

import org.flexlb.config.RoutingConfig.HotspotReleaseConfig;

import org.flexlb.config.PrefillQueueSheddingConfig;

import org.flexlb.balance.endpoint.PrefillEndpoint;


/**
 * Orders placement attempts by FIFO or priority and assigns bounded parallel planning slots.
 * Capacity-blocked requests wait for relevant changes without stopping other feasible requests;
 * endpoint queues retain grouping and delivery responsibility, and projection and RPCs run outside
 * the queue lock.
 */
final class GlobalQueueCoordinator implements AutoCloseable {
    private static final int MIN_PLANNER_THREADS = 1;
    private static final int INITIAL_PLANNER_WINDOW = 8;

    private final DefaultRouter router;
    private final BatchSchedulerReporter reporter;
    private final EvictionManager evictionManager;
    private final RequestRegistry lifecycle;
    private final PlacementAvailability availability;

    private final boolean priorityOrdering;
    private final int plannerCount;
    private final double scanBudgetMultiplier;

    private final ConfigService configService;
    private final ReentrantLock lock = new ReentrantLock();
    private final Condition changed = lock.newCondition();
    private final OrderedRequestQueue orderedQueue;
    private final PlacementWaitQueue waitingRequests;

    /** Retained until response completion so withdrawal reuses the original FIFO identity. */
    private final Map<CompletableFuture<Response>, GlobalQueueEntry> registered = new ConcurrentHashMap<>();

    // Protected by lock. A slot stays occupied until its result has been handled,
    // including when the request is cancelled while planning.
    private final Set<GlobalQueueEntry> inFlight =
            Collections.newSetFromMap(new IdentityHashMap<>());
    private final ArrayDeque<Plan> completedPlans = new ArrayDeque<>();
    // Decision-thread adaptive concurrency window: halves on AdmissionVersion REPLAN
    // conflicts and recovers additively (or doubles during slow-start) up to plannerCount.
    private int activePlannerLimit;
    private int conflictFreeCommits;
    private boolean conflictObserved;

    /** Published by the decision thread; timeout readers never acquire the queue lock. */
    private volatile Map<String, Object> waitDiagnostics = Map.of("cause", "waiting for placement");

    private final ExecutorService planners;
    private final Thread decisionThread;
    private final AtomicBoolean closed = new AtomicBoolean();
    private final PlacementAvailability.Listener availabilityListener = this::onAvailabilityChanged;

    GlobalQueueCoordinator(
            ConfigService configService,
            DefaultRouter router,
            BatchSchedulerReporter reporter,
            EvictionManager evictionManager,
            RequestRegistry lifecycle,
            PlacementAvailability availability) {
        ConfigService checkedConfig = Objects.requireNonNull(
                configService, "configService");
        this.configService = checkedConfig;
        this.router = Objects.requireNonNull(router, "router");
        this.reporter = Objects.requireNonNull(reporter, "reporter");
        this.evictionManager = Objects.requireNonNull(
                evictionManager, "evictionManager");
        this.lifecycle = Objects.requireNonNull(lifecycle, "lifecycle");
        this.availability = Objects.requireNonNull(availability, "availability");
        this.priorityOrdering = resolvePriorityOrdering(checkedConfig);
        PrefillQueueSheddingConfig sheddingConfig = checkedConfig.loadBalanceConfig()
                .queueScheduler().activePrefillQueueShedding();
        this.shedding = sheddingConfig == null ? null : new PrefillSheddingMonitor(
                sheddingConfig, router, priorityOrdering, this::evictPoolVictim);
        this.orderedQueue = new OrderedRequestQueue(priorityOrdering);
        this.waitingRequests = new PlacementWaitQueue(priorityOrdering, availability);
        this.scanBudgetMultiplier = checkedConfig.loadBalanceConfig().queueScheduler().getScanBudgetMultiplier();

        AtomicInteger plannerId = new AtomicInteger();
        ThreadFactory plannerFactory = task -> {
            Thread thread = new Thread(task,
                    "flexlb-global-planner-" + plannerId.incrementAndGet());
            thread.setDaemon(true);
            return thread;
        };
        this.plannerCount = Math.max(MIN_PLANNER_THREADS,
                checkedConfig.loadBalanceConfig().getInternalRuntime()
                        .getQueuePlannerThreads());
        this.activePlannerLimit = Math.min(this.plannerCount, INITIAL_PLANNER_WINDOW);
        this.planners = Executors.newFixedThreadPool(this.plannerCount, plannerFactory);
        this.decisionThread = new Thread(this::runDecisionLoop,
                "flexlb-global-decision");
        this.decisionThread.setDaemon(true);
        this.decisionThread.setUncaughtExceptionHandler((thread, failure) -> {
            Logger.error("Global queue decision thread failed", failure);
            close();
        });
        availability.addListener(availabilityListener);
        lifecycle.attachGlobalQueue(this);
        if (shedding != null) { shedding.start(); }
        var startup = checkedConfig.loadBalanceConfig();
        HotspotReleaseConfig release = startup.getRouter().getRoles().getPrefill().getHotspotRelease();
        queuedMigration = release != null && release.isEnabled() && release.getQueuedRequestPolicy() != QueuedRequestPolicy.DISABLED
                ? Executors.newSingleThreadScheduledExecutor(Thread.ofPlatform().daemon()
                        .name("flexlb-queued-hotspot-migration").factory()) : null;
        if (queuedMigration != null) {
            // The hotspot sampler refreshes every 100 ms, independently of new placements.
            queuedMigration.scheduleWithFixedDelay(() -> {
                try {
                    migrateQueuedRequests(release, startup.isPrefillCostOrder());
                } catch (RuntimeException failure) {
                    Logger.error("Queued Prefill hotspot migration failed", failure);
                }
            }, 100L, 100L, TimeUnit.MILLISECONDS);
        }
        decisionThread.start();
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        availability.removeListener(availabilityListener);
        signal();
        // Every submitted task must run: late results release their own route ownership.
        planners.shutdown();
        if (Thread.currentThread() != decisionThread) {
            try {
                decisionThread.join(decisionThreadJoinTimeoutMs());
            } catch (InterruptedException interruption) {
                Thread.currentThread().interrupt();
            }
        }
        if (shedding != null) {
            shedding.close();
        }
        awaitPlannerTermination();
        if (queuedMigration != null) {
            queuedMigration.shutdown();
            try {
                queuedMigration.awaitTermination(decisionThreadJoinTimeoutMs(), TimeUnit.MILLISECONDS);
            } catch (InterruptedException interruption) {
                Thread.currentThread().interrupt();
            }
        }
    }

    Map<String, Object> waitDiagnostics() {
        return waitDiagnostics;
    }

    int blockedSize() {
        lock.lock();
        try {
            return waitingRequests.size();
        } finally {
            lock.unlock();
        }
    }

    /** Enqueue without selecting an endpoint on the ingress thread. */
    boolean offer(BalanceContext context, CompletableFuture<Response> future, int priority) {
        Objects.requireNonNull(context, "context");
        Objects.requireNonNull(future, "future");
        GlobalQueueEntry entry =
                new GlobalQueueEntry(
                        context,
                        future,
                        normalizePriority(priority),
                        router.resolvePolicyGroup(context));
        lock.lock();
        try {
            if (closed.get()) {
                return false;
            }
            ScheduledRequest.assignQueueSequence(context); orderedQueue.add(entry);
            registered.put(future, entry);
            FlexlbTrace.schedulingEvent(context.getTraceContext(), "flexlb.queue.enqueued");
            // Completion removes this exact request from the ordering and wait
            // indexes without scanning the backlog.
            if (shedding != null) {
                shedding.arrive(entry);
            } future.whenComplete((ignored, failure) -> completeRequest(entry));
            changed.signal();
            return true;
        } finally {
            lock.unlock();
        }
    }

    int size() {
        lock.lock();
        try {
            return orderedQueue.size();
        } finally {
            lock.unlock();
        }
    }

    /** A withdrawal is not a new request: keep its sequence, context, Future and absolute deadline. */
    boolean requeue(ScheduledRequest previous) {
        lock.lock();
        try {
            if (previous.future().isDone()) {
                return true;
            }
            GlobalQueueEntry entry = registered.get(previous.future());
            if (closed.get() || entry == null) {
                return false;
            }
            if (!entry.removed) {
                throw new IllegalStateException("withdrawn route still has a global queue entry");
            }
            entry.context.setPlanType("");
            entry.context.setPlanCost(0L);
            entry.context.setVictimCount(0);
            orderedQueue.restore(entry);
            FlexlbTrace.recordScheduleEvent(
                    entry.context.getTraceContext(), "flexlb.queue.requeued");
            changed.signal();
            return true;
        } finally {
            lock.unlock();
        }
    }

    private void completeRequest(GlobalQueueEntry entry) {
        registered.remove(entry.future, entry);
        if (entry.removed) {
            return;
        }
        lock.lock();
        try {
            removeRequestUnderLock(entry);
        } finally {
            lock.unlock();
        }
    }

    /**
     * Remove from both indexes atomically. Publication and completion callbacks
     * share this boundary and return any active retry opportunity to its domain.
     * Caller holds {@link #lock}.
     */
    private void removeRequestUnderLock(GlobalQueueEntry entry) {
        if (shedding != null) { shedding.remove(entry); }
        if (orderedQueue.remove(entry)) {
            waitingRequests.remove(entry);
            changed.signal();
        }
    }

    private void runDecisionLoop() {
        try {
            while (!closed.get()) {
                // Commit every plan that finished before this round began, then
                // backfill all freed slots in one scan. A lone completion
                // still backfills immediately because the batch drains first.
                for (Plan completed : drainCompletedPlans()) {
                    processCompletedPlan(completed);
                }
                if (activePlannerLimit == 1) {
                    GlobalQueueEntry inline = claimSingleInlineSlot();
                    if (inline != null) {
                        processCompletedPlan(planInline(inline));
                        continue;
                    }
                } else {
                    claimPlanningSlots().forEach(this::submitPlan);
                }
                awaitIfNoWork();
            }
        } finally {
            closed.set(true);
            availability.removeListener(availabilityListener);
            if (queuedMigration != null) { queuedMigration.shutdownNow(); }
            planners.shutdown();
            if (shedding != null) { shedding.close(); }
            drainOnClose();
        }
    }

    

    private void processCompletedPlan(Plan plan) {
        boolean retry = false;
        try {
            if (!closed.get()) {
                Outcome outcome = commit(plan);
                if (outcome == Outcome.REPLAN) {
                    conflictObserved = true;
                    activePlannerLimit = Math.max(MIN_PLANNER_THREADS, activePlannerLimit / 2);
                    conflictFreeCommits = 0;
                } else if (outcome == Outcome.DONE && activePlannerLimit < plannerCount) {
                    int recoveryThreshold =
                            conflictObserved
                                    ? Math.max(32, activePlannerLimit * 8)
                                    : activePlannerLimit;
                    if (++conflictFreeCommits >= recoveryThreshold) {
                        activePlannerLimit =
                                conflictObserved
                                        ? activePlannerLimit + 1
                                        : Math.min(plannerCount, activePlannerLimit * 2);
                        conflictFreeCommits = 0;
                    }
                }
                retry = outcome == Outcome.REPLAN || (outcome == Outcome.BLOCKED && !park(plan));
            }
        } catch (Throwable failure) {
            removeRequest(plan.entry);
            completeDecisionResponse(
                    plan.entry,
                    error(
                            StrategyErrorType.DISPATCH_FAILED,
                            "Placement failed: " + failure.getMessage()));
            Logger.error(
                    "Global queue commit failed: request_id={}",
                    plan.entry.context.getRequestId(),
                    failure);
        } finally {
            // Release ownership before making this request eligible again.
            closePlan(plan);
            lock.lock();
            try {
                inFlight.remove(plan.entry);
                if (retry && isQueued(plan.entry)) {
                    orderedQueue.markRequestReadyForRetry(plan.entry);
                }
            } finally {
                lock.unlock();
            }
        }
    }

    private Outcome commit(Plan plan) {
        GlobalQueueEntry entry = plan.entry;
        if (entry.removed || entry.future.isDone()) {
            plan.close();
            removeRequest(entry);
            return Outcome.DONE;
        }
        if (plan.failure != null) {
            removeRequest(entry);
            completeDecisionResponse(entry, error(
                    StrategyErrorType.DISPATCH_FAILED,
                    "Placement failed: " + plan.failure.getMessage()));
            return Outcome.DONE;
        }
        PlacementResult<RouteAdmission, PlacementKey> result = plan.result;
        if (result.status() == PlacementResult.Status.REPLAN) {
            return Outcome.REPLAN;
        }
        if (result.status() == PlacementResult.Status.REJECTED) {
            removeRequest(entry);
            completeDecisionResponse(entry, result.failure());
            return Outcome.DONE;
        }
        if (result.status() == PlacementResult.Status.BLOCKED) {
            return Outcome.BLOCKED;
        }
        if (result.status() == PlacementResult.Status.CLOSED) {
            removeRequest(entry);
            return Outcome.DONE;
        }
        RouteAdmission admission = plan.admission();
        try {
            PlacementResult<ScheduledRequest, PlacementKey> publication =
                    admission.tryEnqueue(entry.context, entry.future, lifecycle);
            if (publication.status() == PlacementResult.Status.SUCCESS) {
                removeRequest(entry);
                reportRouteSubmitted(entry.context, publication.value());
                return Outcome.DONE;
            }
            if (publication.status() == PlacementResult.Status.REJECTED
                    || publication.status() == PlacementResult.Status.CLOSED) {
                removeRequest(entry);
                return Outcome.DONE;
            }
            plan.handle.recordPlacement(publication.blocker().role(), publication.diagnostics());
            plan.blockedOn(publication.blocker());
            boolean staleSelection = admission.blockedEndpointChanged();
            if (!staleSelection && tryPriorityRescue(plan, admission.blockedEndpoint())) {
                removeRequest(entry);
                return Outcome.DONE;
            }
            return staleSelection ? Outcome.REPLAN : Outcome.BLOCKED;
        } finally {
            plan.close();
        }
    }

    private void removeRequest(GlobalQueueEntry entry) {
        if (entry.removed) {
            return;
        }
        lock.lock();
        try {
            removeRequestUnderLock(entry);
        } finally {
            lock.unlock();
        }
    }

    private void completeDecisionResponse(GlobalQueueEntry entry, Response response) {
        try {
            lifecycle.publishDecisionResponseAsync(
                    entry.context.getRequestId(), entry.future, response);
        } catch (Throwable failure) {
            Logger.error(
                    "Global queue response publication failed: request_id={}",
                    entry.context.getRequestId(),
                    failure);
        }
    }

    private static Response error(StrategyErrorType type, String detail) {
        return Response.buildErrorResponse(type, detail);
    }

    private void reportRouteSubmitted(BalanceContext context, ScheduledRequest item) {
        FlexlbTrace.schedulingEvent(context.getTraceContext(), "flexlb.prefill_queue.enqueued");
        try {
            reporter.reportRouteSubmitTimeMs(
                    item.prefill().getRole().name(),
                    item.prefillEp().getStatus().getMetricIpPort(),
                    System.currentTimeMillis() - context.getStartTime());
        } catch (Throwable failure) {
            Logger.warn("Failed to record route-submit telemetry", failure);
        }
    }

    private boolean tryPriorityRescue(Plan plan, WorkerEndpoint blockedEndpoint) {
        GlobalQueueEntry entry = plan.entry;
        if (!priorityOrdering || entry.future.isDone()) {
            return false;
        }
        plan.closeAdmissionHandle();
        RouteAdmission admission = plan.admission();
        if (admission == null
                || !evictionManager.tryAdmit(
                        entry.context, entry.future, admission, blockedEndpoint)) {
            return false;
        }
        // A successful rescue consumes the exact route synchronously or
        // transfers it to an asynchronous preemption transaction.
        plan.takeAdmission();
        return true;
    }

    private boolean park(Plan plan) {
        int depth;
        int[] counts;
        boolean parked;
        lock.lock();
        try {
            if (!isQueued(plan.entry)) { return true; }
            parked = waitingRequests.park(plan.entry, plan.waitKey(), plan.availabilitySequence);
            PrefillQueueShedding.Estimate estimate = plan.entry.sheddingEstimate;
            if (estimate != null && estimate.hitTokens() == 0L) {
                plan.entry.knownColdRequest = true;
            }
            plan.entry.lastBlocker = plan.waitKey();
            if (parked && shedding != null && estimate != null) { shedding.blocked(plan.entry); }
            depth = orderedQueue.size();
            counts = orderedQueue.priorityCounts();
        } finally {
            lock.unlock();
        }
        Map<Integer, Integer> priorityCounts = new LinkedHashMap<>();
        for (int priority = 0; priority < counts.length; priority++) {
            if (counts[priority] > 0) { priorityCounts.put(priority, counts[priority]); }
        }
        Map<String, Object> details = new LinkedHashMap<>();
        details.put("cause", plan.waitKey().role().name() + " placement unavailable");
        details.put("role", plan.waitKey().role().name());
        if (plan.waitKey().group() != null) { details.put("group", plan.waitKey().group()); }
        if (plan.waitKey().endpoint() != null) { details.put("endpoint", plan.waitKey().endpoint()); }
        details.put("capturedAtMs", System.currentTimeMillis());
        details.put("queueDepth", depth);
        details.put("priorityCounts", Collections.unmodifiableMap(priorityCounts));
        if (plan.result != null && plan.result.diagnostics() != null) {
            details.put("decision", plan.result.diagnostics());
        }
        waitDiagnostics = Collections.unmodifiableMap(details);
        return parked;
    }

    private static boolean isQueued(GlobalQueueEntry entry) {
        return !entry.removed && !entry.future.isDone();
    }

    private static void closePlan(Plan plan) {
        try {
            plan.close();
        } catch (Throwable failure) {
            Logger.warn("Failed to close global queue route plan", failure);
        }
    }

    private GlobalQueueEntry claimSingleInlineSlot() {
        lock.lock();
        try {
            if (closed.get() || !inFlight.isEmpty() || !completedPlans.isEmpty()) {
                return null;
            }
            List<GlobalQueueEntry> candidates = planningCandidates(1);
            if (candidates.isEmpty()) {
                return null;
            }
            GlobalQueueEntry entry = candidates.get(0);
            inFlight.add(entry);
            return entry;
        } finally {
            lock.unlock();
        }
    }

    private Plan planInline(GlobalQueueEntry entry) {
        try {
            return plan(entry);
        } catch (Throwable failure) {
            return Plan.failure(entry, failure, availability.sequence());
        }
    }

    private List<GlobalQueueEntry> claimPlanningSlots() {
        lock.lock();
        try {
            int slots = activePlannerLimit - inFlight.size();
            if (closed.get() || slots <= 0) {
                return List.of();
            }
            List<GlobalQueueEntry> candidates = planningCandidates(slots);
            inFlight.addAll(candidates);
            return candidates;
        } finally {
            lock.unlock();
        }
    }

    /** Caller holds lock; every examined entry counts against the scan budget. */
    private List<GlobalQueueEntry> planningCandidates(int slots) {
        waitingRequests.resumeReady(slots, entry -> {
            if (shedding != null) { shedding.remove(entry); }
            orderedQueue.markRequestReadyForRetry(entry);
        });
        return orderedQueue.scanForPlanningCandidates(
                slots, calculateScanBudget(slots), entry -> {
                    if (entry.future.isDone()) {
                        removeRequestUnderLock(entry);
                        return false;
                    }
                    return !entry.removed && !inFlight.contains(entry)
                            && !waitingRequests.isWaiting(entry);
                });
    }

    private int calculateScanBudget(int candidates) {
        return (int) Math.min(Integer.MAX_VALUE, Math.ceil(candidates * scanBudgetMultiplier));
    }

    private void awaitIfNoWork() {
        lock.lock();
        try {
            // Check under the same lock as arrivals and result publication: a signal
            // between processing and this check must not leave completed work asleep.
            if (closed.get() || !completedPlans.isEmpty()) { return; }
            if (inFlight.size() < activePlannerLimit && (orderedQueue.hasUnscannedRequests()
                    || waitingRequests.hasReadyRequests())) { return; }
            changed.await();
        } catch (InterruptedException interruption) {
            if (closed.get()) { Thread.currentThread().interrupt(); }
        } finally {
            lock.unlock();
        }
    }

    

    private void drainOnClose() {
        List<GlobalQueueEntry> abandoned;
        List<Plan> completed;
        lock.lock();
        try {
            abandoned = orderedQueue.drain();
            waitingRequests.clear();
            registered.clear();
            completed = List.copyOf(completedPlans);
            completedPlans.clear();
            inFlight.clear();
        } finally {
            lock.unlock();
        }
        completed.forEach(GlobalQueueCoordinator::closePlan);
        for (GlobalQueueEntry entry : abandoned) {
            completeDecisionResponse(
                    entry,
                    error(StrategyErrorType.DISPATCH_FAILED, "request scheduler is shutting down"));
        }
    }

    private void submitPlan(GlobalQueueEntry entry) {
        try {
            planners.execute(
                    () -> {
                        Plan result;
                        try {
                            result = plan(entry);
                        } catch (Throwable failure) {
                            result = Plan.failure(entry, failure, availability.sequence());
                        }
                        publishPlan(result);
                    });
        } catch (Throwable failure) {
            publishPlan(Plan.failure(entry, failure, availability.sequence()));
        }
    }

    private Plan plan(GlobalQueueEntry entry) {
        long availabilitySequence = availability.sequence();
        if (entry.removed || entry.future.isDone()) {
            return Plan.done(entry, availabilitySequence);
        }
        // The decision point is the final hard-deadline gate. A delayed timer
        // must not allow an already expired request to scan the fleet or be
        // published to an endpoint queue.
        if (entry.context.requestExpired(System.currentTimeMillis())) {
            lifecycle.cancelRequest(
                    entry.context.getRequestId(), 0L, CancelReason.DEADLINE_EXCEEDED);
            return Plan.done(entry, availabilitySequence);
        }
        AdmissionHandle handle =
                lifecycle.claimAdmissionHandle(entry.context.getRequestId(), entry.future);
        if (handle == null) {
            return Plan.done(entry, availabilitySequence);
        }
        try {
            // A wakeup grants a fresh fleet-wide decision, not an obligation
            // to return to the endpoint which published the capacity event.
            PlacementResult<RouteAdmission, PlacementKey> result =
                    FlexlbTrace.scheduleDecision(
                            entry.context.getTraceContext(),
                            () -> router.select(entry.context, entry.routingGroup));
            Response failure = result.failure();
            RoleType blocker = result.blocker() == null ? null : result.blocker().role();
            if (failure != null && failure.getCode() == StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode()) {
                blocker = failure.getExhaustedRole();
            } handle.recordPlacement(blocker, result.diagnostics());
            if (shedding != null
                    && result.status() == PlacementResult.Status.BLOCKED) {
                // Advisory fleet estimate captured while the request keeps
                // waiting; eviction decisions read it later.
                entry.sheddingEstimate = router.estimateQueuedWork(
                        entry.context, entry.routingGroup);
            } if (result.status() == PlacementResult.Status.SUCCESS) {
                return Plan.success(entry, handle, result, availabilitySequence);
            }
            handle.close();
            return Plan.result(entry, result, availabilitySequence);
        } catch (Throwable failure) {
            handle.close();
            return Plan.failure(entry, failure, availabilitySequence);
        }
    }

    private void publishPlan(Plan plan) {
        lock.lock();
        try {
            if (!closed.get()) {
                completedPlans.addLast(plan);
                changed.signal();
                return;
            }
        } finally {
            lock.unlock();
        }
        // Shutdown may finish before a slow planner. The producer then owns cleanup.
        closePlan(plan);
    }

    private static boolean resolvePriorityOrdering(ConfigService configService) {
        return configService.loadBalanceConfig().isPriorityOrdering();
    }

    private void signal() {
        lock.lock();
        try {
            changed.signal();
        } finally {
            lock.unlock();
        }
    }

    private void onAvailabilityChanged(PlacementAvailability.Event event) {
        lock.lock();
        try {
            waitingRequests.capacityChanged(event.key());
            // Other planning work may progress even when no parked entry
            // matches this exact edge.
            changed.signal();
        } finally {
            lock.unlock();
        }
    }

    private static int normalizePriority(int priority) {
        return PriorityNormalizer.isValid(priority)
                ? priority
                : PriorityNormalizer.DEFAULT_PRIORITY;
    }

    private void awaitPlannerTermination() {
        try {
            planners.awaitTermination(decisionThreadJoinTimeoutMs(), TimeUnit.MILLISECONDS);
        } catch (InterruptedException interruption) {
            Thread.currentThread().interrupt();
        }
    }

    private long decisionThreadJoinTimeoutMs() {
        return Math.max(
                0L,
                configService
                        .loadBalanceConfig()
                        .getInternalRuntime()
                        .getQueueDecisionThreadJoinTimeoutMs());
    }

    private enum Outcome {
        DONE,
        BLOCKED,
        REPLAN
    }

    /**
     * Carries a completed placement attempt and releases any admission handle not transferred to
     * publication.
     */
    private static final class Plan implements AutoCloseable {
        private final GlobalQueueEntry entry;

        private AdmissionHandle handle;
        // A successful result owns its admission until transfer or close.
        private PlacementResult<RouteAdmission, PlacementKey> result;

        private final Throwable failure;

        private final long availabilitySequence;

        // Retained after admission closes so the request can be parked.
        private PlacementKey waitKey;

        private Plan(
                GlobalQueueEntry entry,
                AdmissionHandle handle,
                PlacementResult<RouteAdmission, PlacementKey> result,
                Throwable failure,
                long availabilitySequence) {
            this.entry = entry;
            this.handle = handle;
            this.result = result;
            this.failure = failure;
            this.availabilitySequence = availabilitySequence;
            if (result != null && result.status() == PlacementResult.Status.BLOCKED) {
                waitKey = result.blocker();
            }
        }

        @Override
        public void close() {
            RouteAdmission ownedAdmission = takeAdmission();
            if (ownedAdmission != null) {
                try {
                    ownedAdmission.close();
                } catch (Throwable failure) {
                    Logger.warn("Failed to close abandoned route plan", failure);
                }
            }
            closeAdmissionHandle();
        }

        static Plan success(
                GlobalQueueEntry entry,
                AdmissionHandle handle,
                PlacementResult<RouteAdmission, PlacementKey> result,
                long availabilitySequence) {
            return new Plan(entry, handle, result, null, availabilitySequence);
        }

        static Plan result(
                GlobalQueueEntry entry,
                PlacementResult<RouteAdmission, PlacementKey> result,
                long availabilitySequence) {
            return new Plan(entry, null, result, null, availabilitySequence);
        }

        static Plan done(GlobalQueueEntry entry, long availabilitySequence) {
            return new Plan(entry, null, PlacementResult.closed(), null, availabilitySequence);
        }

        static Plan failure(GlobalQueueEntry entry, Throwable failure, long availabilitySequence) {
            return new Plan(entry, null, null, failure, availabilitySequence);
        }

        PlacementKey waitKey() {
            return waitKey;
        }

        void blockedOn(PlacementKey key) {
            waitKey = Objects.requireNonNull(key, "waitKey");
        }

        RouteAdmission takeAdmission() {
            RouteAdmission owned = admission();
            result = null;
            return owned;
        }

        RouteAdmission admission() {
            return result == null ? null : result.value();
        }

        void closeAdmissionHandle() {
            AdmissionHandle owned = handle;
            handle = null;
            if (owned != null) {
                owned.close();
            }
        }
    }

private boolean evictPoolVictim(
            PrefillSheddingMonitor.Blocked blocked,
            boolean retry) {
        GlobalQueueEntry victim = blocked.entry();
        lock.lock();
        try {
            if (closed.get() || victim.removed || victim.future.isDone()
                    || inFlight.contains(victim) || !shedding.isCurrent(blocked)
                    || victim.context.requestExpired(System.currentTimeMillis())) {
                return false;
            }
            if (retry) {
                // Cold-request veto: workers still admit, so retry placement
                // instead of dropping work that has not started anywhere.
                shedding.remove(victim);
                waitingRequests.remove(victim);
                orderedQueue.markRequestReadyForRetry(victim);
                changed.signal();
                return false;
            }
            removeRequestUnderLock(victim);
        } finally {
            lock.unlock();
        }
        completeDecisionResponse(victim, error(
                StrategyErrorType.RESOURCE_EXHAUSTED,
                "prefill queue overloaded: request evicted while waiting for placement"));
        Logger.info(
                "Prefill queue shedding evicted request: request_id={}, pool={}",
                victim.context.getRequestId(), victim.routingGroup);
        return true;
    }

void recordPlacementTimeout(CompletableFuture<Response> future) {
        if (shedding != null) {
            GlobalQueueEntry entry = registered.get(future);
            if (entry != null && !entry.removed) { shedding.hardTimeout(entry); }
        }
    }

CompletableFuture<Response> preemptForDispatch(ScheduledRequest item) {
        var binding = item.decodeBinding();
        for (var endpoint : binding.decodeSelector().preemptionCandidates(binding, binding.decodeGroup())) {
            var result = evictionManager.preemptForDispatch(item, endpoint);
            if (result != null) { return result; }
        }
        return null;
    }

private List<Plan> drainCompletedPlans() {
        lock.lock();
        try {
            if (completedPlans.isEmpty()) {
                return List.of();
            }
            List<Plan> ready = new ArrayList<>(completedPlans);
            completedPlans.clear();
            return ready;
        } finally {
            lock.unlock();
        }
    }

boolean hasBetterResidentPrefix(ScheduledRequest item) {
        GlobalQueueEntry entry;
        lock.lock();
        try {
            entry = registered.get(item.future());
            if (closed.get() || entry == null || !entry.removed || entry.future.isDone()) { return false; }
        } finally {
            lock.unlock();
        }
        // Cache-index lookup and endpoint snapshots must not hold either scheduling queue lock.
        return router.hasBetterResidentPrefix(item, entry.routingGroup);
    }

Map<String, PrefillTrafficTrend.Snapshot> prefillTrafficSnapshot() {
        return shedding == null ? Map.of() : shedding.snapshot();
    }

private void migrateQueuedRequests(HotspotReleaseConfig release, boolean costOrdered) {
        if (closed.get()) { return; }
        if (registered.isEmpty()) {
            migrationCursors.clear();
            return;
        }
        int maxAttempts = release.getMaxQueuedMigrationAttempts();
        var sources = router.queuedMigrationSources(release);
        migrationCursors.keySet().retainAll(sources);
        for (var source : sources) {
            if (closed.get()) { return; }
            var cursor = migrationCursors.computeIfAbsent(source, ignored -> new QueuedMigrationCandidates.Cursor());
            ScheduledRequest candidate = QueuedMigrationCandidates.candidate(source, release.getQueuedRequestPolicy(),
                    costOrdered, item -> {
                // Global placement may still be publishing its first route when the source queue is sampled.
                GlobalQueueEntry entry = registered.get(item.future());
                return entry != null && entry.removed && lifecycle.canMigrateQueued(item, maxAttempts);
            }, cursor);
            if (candidate != null && lifecycle.tryMigrateQueued(candidate, maxAttempts,
                    () -> router.selectQueuedMigration(candidate))) {
                // One committed transfer across the fleet. Resample before moving another request.
                migrationCursors.remove(source);
                return;
            }
        }
    }

private final Map<PrefillEndpoint, QueuedMigrationCandidates.Cursor> migrationCursors =
            new IdentityHashMap<>();

private final ScheduledExecutorService queuedMigration;

private final PrefillSheddingMonitor shedding;
}
