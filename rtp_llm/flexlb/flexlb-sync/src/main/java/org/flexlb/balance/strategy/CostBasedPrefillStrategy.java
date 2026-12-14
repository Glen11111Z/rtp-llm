package org.flexlb.balance.strategy;

import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.endpoint.WorkerEndpoint;
import org.flexlb.balance.prediction.PrefillTimePredictor;
import org.flexlb.balance.projection.RouteProjection;
import org.flexlb.balance.scheduler.PlacementKey;
import org.flexlb.cache.domain.CacheMatchQuery;
import org.flexlb.cache.domain.CacheMatchResult;
import org.flexlb.cache.domain.CacheMatchSource;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.RoutingConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.loadbalance.AdmissionRejectReason;
import org.flexlb.dao.loadbalance.DebugInfo;
import org.flexlb.dao.loadbalance.AdmissionRejectReason;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.master.CacheStatus;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.pv.RoutingDecision;
import org.flexlb.dao.route.RoleType;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.sync.status.WorkerDirectory;
import org.flexlb.util.CommonUtils;
import org.flexlb.util.Logger;
import org.springframework.stereotype.Component;

import java.util.AbstractList;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.LinkedHashSet;

import java.util.LinkedHashMap;

import org.springframework.beans.factory.annotation.Autowired;

import org.flexlb.config.RoutingConfig.HotspotReleaseConfig;

import org.flexlb.balance.scheduler.PrefillQueueShedding;

import org.flexlb.balance.prediction.PrefillPredictionBoundary;

import org.flexlb.balance.AdmissionVersion;


/**
 * Captures live Prefill candidates, evaluates execution and cache-affinity costs, then returns the
 * selected generation. A capacity block remains distinct from invalid input or unavailable workers.
 */
@Component
public class CostBasedPrefillStrategy {
    private static final ThreadLocal<PrefillCandidateSet> CANDIDATES =
            ThreadLocal.withInitial(PrefillCandidateSet::new);

    private final WorkerDirectory workerDirectory;
    private final CacheAwareService cacheAwareService;
    private final EngineHealthReporter engineHealthReporter;
    

    @Autowired
    public CostBasedPrefillStrategy(WorkerDirectory workerDirectory,
                                    CacheAwareService cacheAwareService,
                                    EngineHealthReporter engineHealthReporter) {
        this(workerDirectory, cacheAwareService, engineHealthReporter,
                new HotspotRedirectLimiter(), new PrefillHotspots(System::nanoTime));
    }

    public PlacementResult<SelectedRole, PlacementKey> select(
            BalanceContext balanceContext, RoleType roleType, String group) {
        balanceContext.beginRoutingAttempt(roleType);
        return select(balanceContext, roleType, group == null || group.isBlank() ? null : group, null);
    }

    /** Select from candidates that already passed the common hard filters. */
    

    static RoleType provenPoolWideBlocker(
            Map<RoleType, Integer> blockers, int registeredEndpoints) {
        if (registeredEndpoints <= 0) {
            return null;
        }
        for (Map.Entry<RoleType, Integer> blocker : blockers.entrySet()) {
            if (blocker.getValue() >= registeredEndpoints) {
                return blocker.getKey();
            }
        }
        return null;
    }

    private void recordDecision(
            BalanceContext context,
            RoleType role,
            String group,
            int totalWorkers,
            PrefillCandidateSet candidates,
            int selectedIndex,
            String reason,
            Map<String, Integer> rejections) {
        List<RoutingDecision.Candidate> snapshot = new ArrayList<>();
        if (selectedIndex >= 0) {
            snapshot.add(snapshotCandidate(candidates, selectedIndex, true));
        }
        for (int index = 0; index < candidates.size() && snapshot.size() < 5; index++) {
            if (index != selectedIndex) {
                snapshot.add(snapshotCandidate(candidates, index, false));
            }
        }
        context.recordRoutingDecision(
                new RoutingDecision(
                        role,
                        group,
                        "CostBasedPrefill",
                        reason == null ? "COST_BASED" : reason,
                        System.currentTimeMillis(),
                        context.routingAttempt(role),
                        selectedIndex < 0 ? null : candidates.endpointAddress(selectedIndex),
                        totalWorkers,
                        candidates.size(),
                        candidates.size() > snapshot.size(),
                        rejections,
                        snapshot,
                        null));
    }

    private static RoutingDecision.Candidate snapshotCandidate(
            PrefillCandidateSet candidates, int index, boolean selected) {
        long projectedTtftMs = candidates.projectedTtftMs(index);
        return new RoutingDecision.Candidate(
                candidates.endpointAddress(index),
                selected,
                projectedTtftMs < 0L ? null : projectedTtftMs,
                null,
                candidates.prefillMs(index),
                candidates.cacheHit(index),
                candidates.routingCacheMatchTokens(index),
                0L,
                null,
                null,
                null,
                projectedTtftMs < 0L ? "UNMODELED_ENGINE_WORK" : "MODELED",
                candidates.ownershipVersion(index));
    }

    private static PlacementResult<SelectedRole, PlacementKey> classifyAdmissionFailure(
            EndpointDiscovery discovery, int priority, RoleType role, String group) {
        AdmissionRejectReason reason = null;
        int workerCount = 0;
        long observedRequestCount = 0;
        for (var entry : discovery.directory()) {
            PrefillEndpoint endpoint = entry.endpoint();
            if (group != null && !group.equals(endpoint.getStatus().topologySnapshot().group())) {
                continue;
            }
            workerCount++;
            observedRequestCount += endpoint.observedRequestCount();
            AdmissionRejectReason workerReason = endpoint.admissionRejectReason(priority);
            if (reason == null) {
                reason = workerReason;
            } else if (reason == AdmissionRejectReason.UNSPECIFIED
                    || workerReason == AdmissionRejectReason.UNSPECIFIED) {
                reason = AdmissionRejectReason.UNSPECIFIED;
            } else if (reason != workerReason) {
                reason = AdmissionRejectReason.RESOURCE_EXHAUSTED;
            }
        }
        Response failure =
                reason == null
                        ? Response.error(role.getErrorType())
                        : switch (reason) {
                            case HIGHER_PRIORITY_AHEAD, SAME_PRIORITY_AHEAD ->
                                    Response.error(
                                            StrategyErrorType.PRIORITY_ADMISSION_REJECTED, reason);
                            case RESOURCE_EXHAUSTED ->
                                    Response.error(StrategyErrorType.RESOURCE_EXHAUSTED);
                            case UNSPECIFIED ->
                                    Response.error(StrategyErrorType.ADMISSION_UNAVAILABLE);
                        };
        return blockedWithDiagnostics(
                failure,
                new PlacementKey(role, group),
                workerCount,
                Map.of("observedRequests", observedRequestCount));
    }

    private static PlacementResult<SelectedRole, PlacementKey> blockedWithDiagnostics(
            Response failure, PlacementKey key, int workerCount, Map<String, ?> details) {
        return PlacementResult.blocked(
                key,
                failure,
                Map.of(
                        "role",
                        key.role().name(),
                        "workers",
                        workerCount,
                        "observedAtMs",
                        System.currentTimeMillis(),
                        "details",
                        Map.copyOf(details)));
    }

    

    

    /** Fairly rotate only endpoints with the same best cache hit and projected TTFT. */
    

    

    private PrefillCandidateSet evaluateCandidates(
            EndpointDiscovery discovery,
            BalanceContext balanceContext,
            CacheMatchResult cacheMatchResult,
            Map<String, Integer> rejections,
            Map<RoleType, Integer> poolWideBlockers, PrefillEndpoint migrationSource) {
        Request request = balanceContext.getRequest();
        int eligibleSize = discovery.candidates().size();
        PrefillCandidateSet candidates = CANDIDATES.get();
        candidates.reset(eligibleSize);
        long planningAtMs = System.currentTimeMillis();
        RouteProjection.Session projectionSession = RouteProjection.session();

        // Use one endpoint snapshot for both service prediction and decision-group planning.
        for (int i = 0; i < discovery.candidates().size(); i++) {
            EndpointRegistry.PrefillRoutingEntry routingEntry = discovery.candidates().get(i);
            PrefillEndpoint ep = routingEntry.endpoint();
            String endpointAddress = routingEntry.address();
            CacheTokenMatch cacheMatch =
                    calculateCacheMatch(ep, cacheMatchResult, request, balanceContext.getConfig());
            long cacheHit = cacheMatch.effectiveHitTokens();
            if (ep == migrationSource) {
                candidates.addQueuedSource(endpointAddress, ep, cacheHit, cacheMatch.routingHitTokens());
                continue;
            }
            RoleType blockedRole = null;
            RouteProjection.Inputs projectionInputs = ep.captureRouteProjectionInputs();
            PrefillTimePredictor predictor = ep.getPredictor();
            var evaluator = predictor == null ? null : predictor.evaluator();
            var delivery = ep.deliveryProjection();
            var projection =
                    projectCandidate(
                            projectionSession,
                            projectionInputs,
                            request,
                            balanceContext.getPriority(),
                            cacheMatch,
                            evaluator,
                            delivery,
                            planningAtMs);
            String admissionBlock = null;
            if (balanceContext.getConfig().isQueue()
                    && (projection.state() == RouteProjection.Candidate.State.BLOCKED
                            || projection.state() == RouteProjection.Candidate.State.UNAVAILABLE
                            || projection.blockerRole() != null)) {
                long totalKv = ep.getStatus().getTotalKvCacheTokens();
                if (totalKv <= 0L || request.getSeqLen() <= totalKv) {
                    boolean waitAtWorker = "PREFILL_KV_CAPACITY".equals(projection.detail());
                    admissionBlock = waitAtWorker ? null : projection.detail();
                    blockedRole = projection.blockerRole() == null ? ep.getStatus().getRole() : projection.blockerRole();
                    projection =
                            projectCandidate(
                                    projectionSession,
                                    projectionInputs.forBlockedRoutingRank(),
                                    request,
                                    balanceContext.getPriority(),
                                    cacheMatch,
                                    evaluator,
                                    delivery,
                                    planningAtMs);
                }
            }
            if (!projection.selectable() && !projection.engineWorkUnmodeled()) {
                RoleType blockerRole = projection.blockerRole();
                if (blockerRole != null) {
                    poolWideBlockers.merge(blockerRole, 1, Integer::sum);
                }
                rejections.merge(
                        "PROJECTION_" + projection.state().name() + "_" + projection.detail(),
                        1,
                        Integer::sum);
                continue;
            }

            candidates.addCandidate(
                    endpointAddress,
                    ep,
                    projection,
                    admissionBlock == null ? null : new PrefillCandidateSet.AdmissionBlock(admissionBlock, blockedRole),
                    projectionInputs.ownershipVersion(), ep.tokenWorkloadSnapshot());
            if (Logger.isTraceEnabled()) {
                Logger.trace(
                        "Prefill projection - ip: "
                                + endpointAddress
                                + ", order: "
                                + (balanceContext.getConfig().isPriorityOrdering()
                                        ? "PRIORITY"
                                        : "FIFO")
                                + ", hitCache: "
                                + cacheHit
                                + ", ttftMs: "
                                + projection.projectedTtftMsValue());
            }
        }

        return candidates;
    }

    private CacheTokenMatch calculateCacheMatch(
            PrefillEndpoint ep,
            CacheMatchResult cacheMatchResult,
            Request request,
            FlexlbConfig config) {
        if (cacheMatchResult == null || request == null) {
            return CacheTokenMatch.NONE;
        }
        long seqLen = request.getSeqLen();
        if (seqLen <= 0L) {
            return CacheTokenMatch.NONE;
        }
        HostCacheMatch match = cacheMatchResult.hostMatch(ep.getStatus());
        if (match == null) {
            return CacheTokenMatch.NONE;
        }
        long localMatchBlocks = Math.max(0L, match.localMatchBlocks());
        long remoteMatchBlocks = Math.max(0L, match.globalMatchBlocks() - localMatchBlocks);
        RoutingConfig.CacheAffinityConfig affinity =
                config.getRouter().getRoles().getPrefill().getCacheAffinity();
        double remoteDiscount =
                affinity == null ? 0.2 : Math.max(0.0, affinity.getRemoteDiscount());
        double effectiveMatchBlocks = localMatchBlocks + remoteMatchBlocks * remoteDiscount;
        if (effectiveMatchBlocks <= 0.0) {
            return CacheTokenMatch.NONE;
        }
        long blockSize = cacheMatchResult.blockSize();
        if (blockSize <= 0L) {
            blockSize =
                    request.getBlockSize() > 0L
                            ? request.getBlockSize()
                            : request.getCacheKeyBlockSize();
        }
        WorkerStatus status = ep.getStatus();
        CacheStatus cacheStatus = status == null ? null : status.getCacheStatus();
        if (blockSize <= 0L && cacheStatus != null) {
            blockSize = cacheStatus.getBlockSize();
        }
        if (blockSize <= 0L) {
            return CacheTokenMatch.NONE;
        }
        double rawMatchTokens = blockSize * effectiveMatchBlocks;
        long rawHit =
                rawMatchTokens >= Long.MAX_VALUE
                        ? Long.MAX_VALUE
                        : Math.max(0L, Math.round(rawMatchTokens));
        long routingHit = Math.min(seqLen, Math.max(0L, rawHit));
        long effectiveHit = rawHit >= seqLen ? Math.max(0L, seqLen - blockSize) : routingHit;
        return new CacheTokenMatch(effectiveHit, routingHit);
    }

    private static RouteProjection.CandidateView projectCandidate(
            RouteProjection.Session session,
            RouteProjection.Inputs inputs,
            Request request,
            int priority,
            CacheTokenMatch cacheMatch,
            PrefillTimePredictor.Evaluator evaluator,
            RouteProjection.DeliveryProjection delivery,
            long planningAtMs) {
        return session.projectView(
                inputs,
                request.getRequestId(),
                priority,
                planningAtMs,
                Long.MAX_VALUE,
                request.getSeqLen(),
                cacheMatch.effectiveHitTokens(),
                cacheMatch.routingHitTokens(),
                evaluator,
                delivery,
                planningAtMs);
    }

    private EndpointDiscovery discoverAvailableEndpoints(
            BalanceContext context, RoleType roleType, String group) {
        List<EndpointRegistry.PrefillRoutingEntry> directory =
                workerDirectory.prefillRoutingSnapshot(roleType);
        List<EndpointRegistry.PrefillRoutingEntry> matching = new ArrayList<>();
        List<EndpointRegistry.PrefillRoutingEntry> fleet = new ArrayList<>();
        int registered = 0;
        var config = context.getConfig();
        boolean nonBatch = !config.isBatchDispatch();
        boolean canWaitForCapacity = nonBatch && config.isQueue();
        long nowUs = System.nanoTime() / 1000;
        for (EndpointRegistry.PrefillRoutingEntry entry : directory) {
            PrefillEndpoint endpoint = entry.endpoint();
            if (group != null && !group.equals(endpoint.getStatus().topologySnapshot().group())) {
                continue;
            }
            registered++;
            if (nonBatch && !endpoint.getStatus().hasFreshSchedulingStatus(nowUs)) {
                continue;
            }
            fleet.add(entry);
            if (canWaitForCapacity || endpoint.canAcceptRequest()) {
                matching.add(entry);
            }
        }
        return new EndpointDiscovery(fleet, matching, registered);
    }

    private CacheMatchResult getCacheMatchResult(
            BalanceContext balanceContext, RoleType roleType, String group,
            List<EndpointRegistry.PrefillRoutingEntry> candidates) {
        Request request = balanceContext.getRequest();
        long blockSize =
                request.getBlockSize() > 0L
                        ? request.getBlockSize()
                        : request.getCacheKeyBlockSize();
        if (blockSize == 0 && balanceContext.getConfig().isKvcmCacheMatching()
                && request.getBlockCacheKeys() != null && !request.getBlockCacheKeys().isEmpty()) {
            blockSize = commonWorkerBlockSize(candidates);
            if (blockSize == 0) {
                balanceContext.recordCacheQuery(CacheMatchSource.NONE.name(), 0L);
                return CacheMatchResult.empty(CacheMatchSource.NONE);
            }
        }
        CacheMatchResult result =
                cacheAwareService.findMatchingEngines(
                        new CacheMatchQuery(
                                balanceContext.getRequestId(),
                                request.getBlockCacheKeys(),
                                blockSize,
                                roleType,
                                group,
                                masterElectService != null && masterElectService.isNeedConsistency()
                                        ? (masterElectService.isMaster()
                                                ? masterElectService.getLeadershipEpoch()
                                                : -1L)
                                        : null,
                                balanceContext.getConfig().getCacheMatching() instanceof org.flexlb.config.LocalGlobalCacheMatchingConfig local
                                        ? local.isRemoteKvsEnabled() : null));
        CacheMatchResult observed =
                result == null ? CacheMatchResult.empty(CacheMatchSource.LOCAL_SYNC) : result;
        balanceContext.recordCacheQuery(observed.source().name(), observed.queryTimeUs());
        return observed;
    }

    private static long commonWorkerBlockSize(List<EndpointRegistry.PrefillRoutingEntry> candidates) {
        long blockSize = 0L;
        for (var candidate : candidates) {
            long observed = candidate.endpoint().getStatus().committedEngineObservation().blockSize();
            if (observed > 0L) {
                if (blockSize != 0L && blockSize != observed) {
                    return 0L;
                }
                blockSize = observed;
            }
        }
        return blockSize;
    }

    private void reportCacheHitMetrics(
            RoleType roleType, String ipIndex, long hitCacheTokens, long seqLen) {
        double hitRate = seqLen > 0 ? hitCacheTokens / (double) seqLen : 0.0;
        engineHealthReporter.reportCacheHitMetrics(
                roleType, ipIndex, hitCacheTokens, seqLen, hitRate);
    }

    private void reportSelectedEstimates(
            RoleType roleType,
            PrefillEndpoint endpoint,
            FlexlbConfig config,
            long projectedTtftMs,
            long executionTimeMs) {
        String deliveryMode = config.getDispatcher().typeName();
        try {
            engineHealthReporter.reportPrefillSelectedEstimates(
                    roleType,
                    endpoint.getStatus().getMetricIpPort(),
                    deliveryMode,
                    projectedTtftMs,
                    executionTimeMs);
        } catch (RuntimeException telemetryFailure) {
            Logger.warn(
                    "Prefill selected-estimate metric failed: engine={}, delivery_mode={}",
                    endpoint.ipPort(),
                    deliveryMode,
                    telemetryFailure);
        }
    }

    private void reportRoutingCacheMatchMetrics(
            RoleType roleType,
            long selectedHitTokens,
            long candidateMaxHitTokens,
            long totalTokens) {
        engineHealthReporter.reportRoutingSelectedCacheMatchMetrics(roleType, selectedHitTokens);
        engineHealthReporter.reportRoutingCandidateMaxCacheMatchMetrics(
                roleType, candidateMaxHitTokens);
    }

    private SelectedRole buildSelectedRole(
            PrefillEndpoint ep,
            RoleType roleType,
            String requestId,
            long projectedTtftMs,
            long selectedPrefillMs,
            long bestCacheHit,
            long placementVersion,
            WorkerEndpoint.GenerationPin selectedPin) {
        try {
            // Populate DebugInfo so ScheduledRequest.hitCache() can read
            // hitCacheLen for batch metrics.
            DebugInfo debugInfo = new DebugInfo();
            debugInfo.setHitCacheLen(bestCacheHit);

            if (selectedPin == null || selectedPin.endpoint() != ep) {
                throw new IllegalStateException(
                        "selected Prefill endpoint generation changed before handoff");
            }
            WorkerStatus workerStatus = ep.getStatus();
            WorkerStatus.TopologySnapshot topology = workerStatus.topologySnapshot();
            WorkerStatus.EngineObservation status = workerStatus.committedEngineObservation();
            ServerStatus result = new ServerStatus();
            result.setRole(roleType);
            result.setRequestId(requestId);
            if (projectedTtftMs >= 0L) {
                result.setPrefillTime(projectedTtftMs);
            }
            result.setGroup(topology.group());
            result.setServerIp(topology.ip());
            result.setHttpPort(topology.port());
            result.setGrpcPort(CommonUtils.toGrpcPort(topology.port()));
            result.setDpRank(status.dpRank());
            result.setDebugInfo(debugInfo);
            result.setSuccess(true);
            result.setSelectedEngineIndex(topology.engineIndex(), topology.multiEngineNum());
            WorkerEndpoint.GenerationPin ownedPin = selectedPin;
            selectedPin = null;
            return SelectedRole.prefill(ownedPin, result, selectedPrefillMs, placementVersion);
        } finally {
            if (selectedPin != null) {
                selectedPin.close();
            }
        }
    }

    

    

    /**
     * Retains the discovered Prefill candidates and the addresses used for cache matching.
     */
    private record EndpointDiscovery(
            List<EndpointRegistry.PrefillRoutingEntry> directory,
            List<EndpointRegistry.PrefillRoutingEntry> candidates,
            int registeredCount) {

        private EndpointDiscovery {
            candidates = java.util.Objects.requireNonNull(candidates, "candidates");
        }

        /** Zero-copy address view over the exact fleet used by this decision. */
        private List<String> addresses() {
            return new AbstractList<>() {
                @Override
                public String get(int index) {
                    return candidates.get(index).address();
                }

                @Override
                public int size() {
                    return candidates.size();
                }
            };
        }
    }

    /**
     * Separates local and remote cache-hit token estimates for one candidate.
     */
    

private static ServerStatus prefillStatus(PrefillEndpoint ep, RoleType roleType, String requestId,
                                              long projectedTtftMs, long bestCacheHit) {
        DebugInfo debugInfo = new DebugInfo();
        debugInfo.setHitCacheLen(bestCacheHit);
        WorkerStatus workerStatus = ep.getStatus();
        WorkerStatus.TopologySnapshot topology = workerStatus.topologySnapshot();
        WorkerStatus.EngineObservation status = workerStatus.committedEngineObservation();
        ServerStatus result = new ServerStatus();
        result.setRole(roleType);
        result.setRequestId(requestId);
        result.setPrefillTime(projectedTtftMs);
        result.setGroup(topology.group());
        result.setServerIp(topology.ip());
        result.setHttpPort(topology.port());
        if (topology.multiEngineNum() > 1) { result.setEngineIndex(topology.engineIndex()); }
        result.setGrpcPort(CommonUtils.toGrpcPort(topology.port()));
        result.setDpRank(status.dpRank());
        result.setDebugInfo(debugInfo);
        result.setSuccess(true);
        return result;
    }





public PrefillQueueShedding.Estimate estimateQueuedWork(
            BalanceContext balanceContext, RoleType roleType, String group) {
        EndpointDiscovery discovery = discoverEndpoints(roleType, group);
        int workers = discovery.candidates().size();
        if (workers <= 0) {
            return null;
        }
        Request request = balanceContext.getRequest();
        long seqLen = Math.max(0L, request.getSeqLen());
        CacheMatchResult cacheMatchResults = getCacheMatchResult(balanceContext, roleType, group, discovery.candidates());
        long bestHit = 0L;
        long bestWorkMs = -1L;
        for (EndpointRegistry.PrefillRoutingEntry routingEntry : discovery.candidates()) {
            PrefillEndpoint endpoint = routingEntry.endpoint();
            CacheTokenMatch cacheMatch = calculateCacheMatch(
                    endpoint, cacheMatchResults, request, balanceContext.getConfig());
            long hit = Math.max(0L, cacheMatch.effectiveHitTokens());
            bestHit = Math.max(bestHit, hit);
            PrefillTimePredictor predictor = endpoint.getPredictor();
            if (predictor == null) {
                continue;
            }
            try {
                long workMs = PrefillPredictionBoundary.predictSingleRequestMs(
                        predictor.evaluator(), seqLen, hit);
                if (bestWorkMs < 0L || workMs < bestWorkMs) {
                    bestWorkMs = workMs;
                }
            } catch (RuntimeException predictionFailure) {
                // A broken estimator only removes its own candidate from the estimate.
            }
        }
        if (bestWorkMs < 0L) {
            return null;
        }
        return new PrefillQueueShedding.Estimate(seqLen, bestHit, bestWorkMs, workers);
    }

public boolean hasBetterResidentPrefix(BalanceContext context, RoleType role, String group,
                                           PrefillEndpoint provisional) {
        Request request = context.getRequest();
        if (request.getBlockCacheKeys() == null || request.getBlockCacheKeys().isEmpty()) { return false; }
        EndpointDiscovery discovery = discoverEndpoints(role, group);
        if (discovery.candidates().size() < 2 || discovery.directory().isEmpty()) { return false; }
        var matches = getCacheMatchResult(context, role, group, discovery.candidates());
        long current = calculateCacheMatch(provisional, matches, request, context.getConfig()).routingHitTokens();
        for (var candidate : discovery.candidates()) {
            if (candidate.endpoint() != provisional && calculateCacheMatch(candidate.endpoint(), matches, request, context.getConfig()).routingHitTokens() > current) {
                return true;
            }
        }
        return false;
    }

public boolean isPrefillClusterOverloaded(RoleType roleType, String group, long nowMs) {
        List<EndpointRegistry.PrefillRoutingEntry> candidates =
                discoverEndpoints(roleType, group).candidates();
        int waiting = 0;
        for (EndpointRegistry.PrefillRoutingEntry routingEntry : candidates) {
            if (routingEntry.endpoint().getStatus()
                    .committedEngineObservation().waitingQueryLen() > 10) {
                waiting++;
            }
        }
        return queuePressure.observe(roleType, group, candidates.size(), waiting, nowMs);
    }

public PrefillPoolSnapshot prefillPoolSnapshot(RoleType roleType, String group) {
        List<EndpointRegistry.PrefillRoutingEntry> candidates =
                discoverEndpoints(roleType, group).candidates();
        if (candidates.isEmpty()) {
            return null;
        }
        int accepting = 0;
        long pendingTokens = 0L;
        for (EndpointRegistry.PrefillRoutingEntry routingEntry : candidates) {
            PrefillEndpoint endpoint = routingEntry.endpoint();
            if (!endpoint.engineQueueAdmissionBlocked()) {
                accepting++;
            }
            pendingTokens += Math.max(0L, endpoint.pendingTokenWork());
        }
        return new PrefillPoolSnapshot(candidates.size(), accepting, pendingTokens);
    }

public record PrefillPoolSnapshot(int workers, int accepting, long pendingTokens) { }

private PlacementResult<SelectedRole, PlacementKey> registerChoice(
            BalanceContext context, RoleType role, String group, PrefillCandidateSet candidates,
            PrefillCandidateRanking.Choice choice, List<EndpointRegistry.PrefillRoutingEntry> pool,
            HotspotRedirect redirect, PrefillEndpoint migrationSource, CacheMatchResult matches) {
        long seqLen = context.getRequest().getSeqLen();
        FlexlbConfig config = context.getConfig();
        while (choice.index() >= 0) {
            int index = choice.index();
            WorkerEndpoint.GenerationPin pin = null;
            PrefillTokenWorkload.Reservation work = null;
            boolean transferred = false;
            try {
                PrefillEndpoint endpoint = candidates.endpoint(index);
                String address = candidates.endpointAddress(index);
                var block = candidates.admissionBlock(index);
                boolean directCapacityFull = block == null && config.isDirect() && !endpoint.canAcceptRequest();
                pin = workerDirectory.captureEndpoint(role, address);
                if (pin == null || pin.endpoint() != endpoint) {
                    if (redirect != null) { redirect.onAbandon("TARGET_GENERATION_CHANGED"); }
                    var status = endpoint.getStatus();
                    if (pin == null && config.isQueue() && config.isBatchDispatch()
                            && status.isSchedulingStatusStale(System.nanoTime() / 1000)
                            && workerDirectory.exactEndpoint(role, address, status) == endpoint) {
                        context.recordSelectionReason(role, "STATUS_STALE");
                        return PlacementResult.blocked(PlacementKey.exact(role, status.getGroup(), address));
                    }
                    context.recordSelectionReason(role, "ENDPOINT_GENERATION_CHANGED");
                    return PlacementResult.blocked(new PlacementKey(role, group));
                }
                if (migrationSource != null && (endpoint.engineQueueAdmissionBlocked()
                        || !hotspots.sample(role, group, pool, config.getRouter().getRoles().getPrefill().getHotspotRelease())
                                .mayMoveQueuedRequest(migrationSource, endpoint))) {
                    redirect.onAbandon("NO_ELIGIBLE_TARGET");
                    return PlacementResult.blocked(new PlacementKey(role, group));
                }
                if (block != null || directCapacityFull) {
                    if (redirect != null) { redirect.onAbandon("TARGET_ADMISSION_BLOCKED"); }
                    Response failure = block == null ? admissionFailure(endpoint, context.getPriority()).withExhaustedRole(role)
                            : Response.error(StrategyErrorType.RESOURCE_EXHAUSTED).withExhaustedRole(block.exhaustedRole());
                    return PlacementResult.blocked(PlacementKey.exact(role,
                            endpoint.getStatus().topologySnapshot().group(), address), failure, Map.of(
                            "role", role.name(), "workers", pool.size(), "observedAtMs", System.currentTimeMillis(),
                            "selectedEndpoint", address, "cacheHitTokens", candidates.cacheHit(index),
                            "projectedTtftMs", RouteProjection.Candidate.UNKNOWN,
                            "reason", block == null ? "PREFILL_CAPACITY" : block.reason()));
                }

                long hit = candidates.cacheHit(index);
                long duration = candidates.prefillMs(index);
                work = endpoint.tryPlanTokenWork(choice.expectedVersion(candidates),
                        Math.max(0L, seqLen - hit), duration);
                if (work == null) {
                    if (redirect != null) { redirect.onAbandon("TARGET_VERSION_CHANGED"); }
                    return PlacementResult.replan();
                }
                if (choice.redirect()) {
                    var release = config.getRouter().getRoles().getPrefill().getHotspotRelease();
                    long baselineHit = migrationSource == null ? candidates.maximumCacheHit : candidates.cacheHit(choice.hotspotSource());
                    var acquisition = redirectLimiter.tryAcquire(Math.max(0L, baselineHit - hit), release.getMaxExtraComputePermille());
                    if (acquisition instanceof HotspotRedirectLimiter.Rejection denied) {
                        redirect.onAbandon(denied.name());
                        choice = choice.rateLimited();
                        continue;
                    }
                    redirect.attach((HotspotRedirectLimiter.Ticket) acquisition);
                }

                long ttft = candidates.projectedTtftMs(index);
                var status = prefillStatus(endpoint, role, context.getRequestId(), ttft, hit);
                long version = candidates.ownershipVersion(index);
                transferred = true; // The factory consumes the pin, work and redirect even on failure.
                SelectedRole selected = SelectedRole.prefill(pin, status, duration, version, work, redirect);
                try {
                    if (migrationSource == null) {
                        try {
                            cacheAwareService.trackRoutingPrediction(context.getRequestId(), role, group, endpoint.getStatus(), seqLen, hit, matches);
                            engineHealthReporter.reportSelectedCacheSource(role, matches.source().name());
                            var selectedMatch = matches.hostMatch(endpoint.getStatus());
                            if (matches.source() == CacheMatchSource.KVCM && matches.querySucceeded()) {
                                engineHealthReporter.reportKvcmSelectedMatch(role, endpoint.getStatus().getMetricIpPort(),
                                        selectedMatch == null ? 0 : CacheMatchResult.matchedTokens(selectedMatch.localMatchBlocks(), matches.blockSize(), seqLen),
                                        selectedMatch == null ? 0 : CacheMatchResult.matchedTokens(selectedMatch.globalMatchBlocks(), matches.blockSize(), seqLen), seqLen);
                            }
                            context.recordCacheSelection(role, endpoint.getIp(), hit);
                            String selectionReason =
                                    choice.reason() == null ? "COST_BASED" : choice.reason();
                            context.recordSelectionReason(role, selectionReason);
                            recordDecision(
                                    context,
                                    role,
                                    group,
                                    pool.size(),
                                    candidates,
                                    index,
                                    selectionReason,
                                    Map.of());
                        } catch (RuntimeException metricFailure) {
                            Logger.debug("Failed to report selected cache source for {}", address, metricFailure);
                        }
                        ranking.report(candidates, role, group, index, choice.reason());
                        reportSelectedEstimates(role, endpoint, config, ttft, duration);
                        reportCacheHitMetrics(role, endpoint.getStatus().getMetricIpPort(), hit, seqLen);
                        reportRoutingCacheMatchMetrics(role, candidates.routingCacheMatchTokens(index),
                                candidates.maximumRoutingCacheMatchTokens, seqLen);
                    }
                    return PlacementResult.success(selected);
                } catch (RuntimeException | Error failure) {
                    try (selected) { throw failure; }
                }
            } finally {
                if (!transferred) {
                    try (var ownedPin = pin; var ownedWork = work; var ownedRedirect = redirect) {
                        redirect = null;
                    }
                }
            }
        }
        return PlacementResult.blocked(new PlacementKey(role, group));
    }

private PlacementResult<SelectedRole, PlacementKey> select(BalanceContext balanceContext, RoleType roleType,
                                                               String group, PrefillEndpoint migrationSource) {
        // Cache matching sees every live Prefill, including busy or blocked workers.
        EndpointDiscovery discovery = discoverAvailableEndpoints(balanceContext, roleType, group);
        var release = balanceContext.getConfig().getRouter().getRoles().getPrefill().getHotspotRelease();
        if (migrationSource != null && (!release.isEnabled() || !hotspots.sample(roleType, group,
                discovery.candidates(), release).hasQueuedMigrationReceiver(migrationSource, discovery.candidates()))) {
            return PlacementResult.blocked(new PlacementKey(roleType, group));
        }
        if (discovery.candidates().isEmpty()) {
            return classifyAdmissionFailure(discovery, balanceContext.getPriority(), roleType, group);
        }
        CacheMatchResult cacheMatchResults = getCacheMatchResult(balanceContext, roleType, group, discovery.candidates());
        return AdmissionVersion.retryConflicts(() -> {
            Map<String, Integer> rejections = new java.util.HashMap<>();
            Map<RoleType, Integer> blockers = new EnumMap<>(RoleType.class);
            PrefillCandidateSet candidates = evaluateCandidates(discovery, balanceContext, cacheMatchResults,
                    rejections, blockers, migrationSource);
            if (candidates.size() == 0) {
                RoleType blocker = provenPoolWideBlocker(blockers, discovery.registeredCount());
                RoleType exhaustedRole = blocker == null ? roleType : blocker;
                balanceContext.recordSelectionReason(roleType, "NO_AVAILABLE_CANDIDATES");
                recordDecision(balanceContext, roleType, group, discovery.registeredCount(), candidates, -1, "NO_AVAILABLE_CANDIDATES", rejections);
                return blockedWithDiagnostics(Response.error(StrategyErrorType.RESOURCE_EXHAUSTED).withExhaustedRole(exhaustedRole),
                        new PlacementKey(exhaustedRole, group), discovery.candidates().size(), rejections);
            }
            if (release.isEnabled()) {
                if (migrationSource == null) { redirectLimiter.recordPlacement(balanceContext, candidates.maximumCacheHit); }
                candidates.setHotspots(hotspots.sample(roleType, group, discovery.directory(), release));
            }
            PrefillCandidateRanking.Choice choice;
            if (migrationSource == null) {
                choice = ranking.select(candidates, roleType, group, balanceContext);
            } else {
                int source = candidates.indexOf(migrationSource);
                if (source < 0 || !candidates.isHotspot(source)) { return PlacementResult.blocked(new PlacementKey(roleType, group)); }
                choice = ranking.selectQueuedMigration(candidates, roleType, group, balanceContext, source);
            }
            HotspotRedirect redirect = release.isEnabled()
                    ? HotspotRedirect.observe(engineHealthReporter, candidates, choice, migrationSource != null) : null;
            return registerChoice(balanceContext, roleType, group, candidates, choice, discovery.directory(), redirect, migrationSource, cacheMatchResults);
        }, attempt -> attempt.status() == PlacementResult.Status.REPLAN);
    }

public PlacementResult<SelectedRole, PlacementKey> selectQueuedMigration(
            BalanceContext context, RoleType role, String group, PrefillEndpoint source) {
        return select(context, role, group == null || group.isBlank() ? null : group,
                java.util.Objects.requireNonNull(source, "source"));
    }

public List<PrefillEndpoint> queuedMigrationSources(RoleType role, HotspotReleaseConfig config) {
        if (!config.isEnabled()) { return List.of(); }
        var fleet = workerDirectory.prefillRoutingSnapshot(role);
        if (fleet.size() < 2) { return List.of(); }
        var groups = new LinkedHashMap<String, List<EndpointRegistry.PrefillRoutingEntry>>();
        var sources = new LinkedHashSet<PrefillEndpoint>();
        var all = hotspots.sample(role, null, fleet, config);
        for (var entry : fleet) {
            var endpoint = entry.endpoint();
            if (all.isRedirectSource(endpoint)) { sources.add(endpoint); }
            String group = endpoint.getStatus().topologySnapshot().group();
            if (group != null) { groups.computeIfAbsent(group, ignored -> new ArrayList<>()).add(entry); }
        }
        groups.forEach((group, members) -> {
            if (members.size() < 2) { return; }
            var local = hotspots.sample(role, group, members, config);
            for (var entry : members) {
                if (local.isRedirectSource(entry.endpoint())) { sources.add(entry.endpoint()); }
            }
        });
        return List.copyOf(sources);
    }

CostBasedPrefillStrategy(WorkerDirectory workerDirectory,
                             CacheAwareService cacheAwareService,
                             EngineHealthReporter engineHealthReporter,
                             HotspotRedirectLimiter redirectLimiter, PrefillHotspots hotspots) {
        this.hotspots = hotspots;
        this.redirectLimiter = redirectLimiter;
        this.ranking = new PrefillCandidateRanking(engineHealthReporter);
        this.workerDirectory = workerDirectory;
        this.cacheAwareService = cacheAwareService;
        this.engineHealthReporter = engineHealthReporter;
    }



private final PrefillHotspots hotspots;

private final PrefillQueuePressure queuePressure = new PrefillQueuePressure();

private final PrefillCandidateRanking ranking;



private final HotspotRedirectLimiter redirectLimiter;

private EndpointDiscovery discoverEndpoints(
            RoleType roleType,
            String group) {
        List<EndpointRegistry.PrefillRoutingEntry> directory =
                workerDirectory.prefillRoutingSnapshot(roleType);
        List<EndpointRegistry.PrefillRoutingEntry> matching = new ArrayList<>();
        for (EndpointRegistry.PrefillRoutingEntry entry : directory) {
            PrefillEndpoint endpoint = entry.endpoint();
            if (group != null && !group.equals(endpoint.getStatus().topologySnapshot().group())) {
                continue;
            }
            matching.add(entry);
        }
        return new EndpointDiscovery(directory, matching, matching.size());
    }

private static Response admissionFailure(PrefillEndpoint endpoint, int priority) {
        AdmissionRejectReason reason = endpoint.admissionRejectReason(priority);
        return switch (reason) {
            case HIGHER_PRIORITY_AHEAD, SAME_PRIORITY_AHEAD ->
                    Response.error(StrategyErrorType.PRIORITY_ADMISSION_REJECTED, reason);
            case RESOURCE_EXHAUSTED -> Response.error(StrategyErrorType.RESOURCE_EXHAUSTED);
            case UNSPECIFIED -> Response.error(StrategyErrorType.ADMISSION_UNAVAILABLE);
        };
    }

    @Autowired(required = false)
    private org.flexlb.consistency.MasterElectService masterElectService;
}
