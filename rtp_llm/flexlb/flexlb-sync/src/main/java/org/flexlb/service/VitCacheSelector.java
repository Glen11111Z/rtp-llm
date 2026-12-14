package org.flexlb.service;

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import io.opentelemetry.api.trace.Span;
import org.flexlb.balance.strategy.SelectedRole;
import org.flexlb.config.RoutingConfig.VitConfig;
import org.flexlb.constant.MetricConstant;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.enums.FlexMetricType;
import org.flexlb.enums.StatusEnum;
import org.flexlb.metric.FlexMetricTags;
import org.flexlb.metric.FlexMonitor;
import org.flexlb.service.VitCacheDirectory.Candidate;
import org.flexlb.sync.status.WorkerDirectory;
import org.flexlb.telemetry.FlexlbTrace;
import org.springframework.stereotype.Component;

import javax.annotation.PostConstruct;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;

/**
 * Scores ViT snapshots, pins the winner and shares temporary cold-key placements.
 * A placement only scores for the worker and cache instance that recorded it.
 */
@Component
public class VitCacheSelector {
    private static final long MIN_PENDING_TTL_MS = 120_000;
    private static final long MAX_PENDING_TTL_MS = 600_000;
    private static final int MAX_PENDING = 100_000;
    private static final VitConfig DEFAULT_CONFIG = new VitConfig();

    private static final FlexMetricTags TOTAL_IMAGES = FlexMetricTags.of("kind", "total");
    private static final FlexMetricTags HIT_IMAGES = FlexMetricTags.of("kind", "hit");

    private final VitCacheDirectory directory;
    private final WorkerDirectory workers;
    private final FlexMonitor monitor;
    private final Cache<String, Placement> pending =
            Caffeine.newBuilder()
                    .maximumSize(MAX_PENDING)
                    .expireAfterWrite(MAX_PENDING_TTL_MS, TimeUnit.MILLISECONDS)
                    .build();

    public VitCacheSelector(
            VitCacheDirectory directory, WorkerDirectory workers, FlexMonitor monitor) {
        this.directory = directory;
        this.workers = workers;
        this.monitor = monitor;
    }

    /** Count the original image inputs at the ViT-only route entry, including duplicate keys. */
    public void recordVitOnlyInputs(List<String> keys) {
        if (keys != null && !keys.isEmpty()) {
            monitor.report(MetricConstant.VIT_CACHE_AFFINITY_IMAGES, TOTAL_IMAGES, keys.size());
            monitor.prepare(MetricConstant.VIT_CACHE_AFFINITY_IMAGES, HIT_IMAGES);
        }
    }

    /** Holds the selected endpoint generation through the admission handoff. */
    public SelectedRole selectPinned(BalanceContext ctx, String group) {
        VitOperation operation = ctx.getRequest().getSelectedVit() != null
                ? VitOperation.VALIDATE : selectionOperation(ctx);
        return routePinned(ctx, group, operation);
    }

    public ServerStatus select(BalanceContext ctx, String group) {
        VitOperation operation = selectionOperation(ctx);
        try (var selected = routePinned(ctx, group, operation)) {
            return selected == null
                    ? errorStatus(operation.failure)
                    : selected.serverStatus();
        }
    }

    /** Revalidate the exact generation selected during the earlier ViT route. */
    public ServerStatus validate(BalanceContext ctx, String group) {
        try (var selected = routePinned(ctx, group, VitOperation.VALIDATE)) {
            return selected == null
                    ? errorStatus(VitOperation.VALIDATE.failure)
                    : selected.serverStatus();
        }
    }

    private enum VitOperation {
        SELECT(StrategyErrorType.NO_VIT_WORKER), VALIDATE(StrategyErrorType.VIT_ROUTE_STALE),
        INVALID_KEYS(StrategyErrorType.INVALID_REQUEST);

        private final StrategyErrorType failure;

        VitOperation(StrategyErrorType failure) {
            this.failure = failure;
        }
    }

    private static VitOperation selectionOperation(BalanceContext ctx) {
        return validKeys(ctx, ctx.getRequest().getCacheAffinityKeys())
                ? VitOperation.SELECT : VitOperation.INVALID_KEYS;
    }

    private SelectedRole routePinned(BalanceContext ctx, String group, VitOperation operation) {
        boolean validate = operation == VitOperation.VALIDATE;
        Span span = FlexlbTrace.startInternal(
                validate ? "rtp_llm.flexlb.vit.validate" : "rtp_llm.flexlb.vit.select", ctx.getTraceContext());
        var request = ctx.getRequest();
        try {
            if (span != null) {
                FlexlbTrace.setRequestAttributes(span, ctx.getRequestId());
                FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_ROUTE_ONLY, request.isVitRouteOnly());
                var keys = request.getCacheAffinityKeys();
                FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_KEY_COUNT, keys == null ? 0L : (long) keys.size());
                FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_CACHE_AFFINITY, vitConfig(ctx).isCacheAffinityEnabled());
            }
            SelectedRole selected = switch (operation) {
                case VALIDATE -> pinSelectedWorker(ctx, group, span);
                case SELECT -> selectNewWorker(ctx, group, request.getCacheAffinityKeys(), span);
                case INVALID_KEYS -> null;
            };
            if (span != null) {
                if (selected == null) {
                    FlexlbTrace.markBusinessError(FlexlbTrace.withSpan(span, ctx.getTraceContext()),
                            operation.failure.getErrorCode(), validate ? "VIT_ROUTE_STALE" : "VIT_SELECTION_REJECTED");
                } else {
                    ServerStatus status = selected.serverStatus();
                    FlexlbTrace.setAttribute(span, FlexlbTrace.SCHEDULE_CODE, (long) status.getCode());
                    FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_ADDRESS, status.getServerIp() + ":" + status.getGrpcPort());
                    FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_WORKER_GENERATION, status.getWorkerGeneration());
                }
            }
            return selected;
        } catch (RuntimeException | Error failure) {
            if (span != null) {
                FlexlbTrace.markBusinessError(FlexlbTrace.withSpan(span, ctx.getTraceContext()), -1L, "VIT_ROUTING_ERROR");
            }
            throw failure;
        } finally {
            FlexlbTrace.finish(span);
        }
    }

    private static VitConfig vitConfig(BalanceContext ctx) {
        var config = ctx.getConfig();
        VitConfig vit = config == null ? null : config.getRouter().getRoles().getVit();
        return vit == null ? DEFAULT_CONFIG : vit;
    }

    @PostConstruct
    void registerMetrics() {
        monitor.register(MetricConstant.VIT_CACHE_AFFINITY_IMAGES, FlexMetricType.COUNTER);
    }

    private static boolean validKeys(BalanceContext ctx, List<String> keys) {
        return keys != null
                && (!keys.isEmpty() || ctx.getRequest().isVitRouteOnly())
                && keys.size() <= 256
                && keys.stream().noneMatch(k -> k == null || k.isEmpty() || k.length() > 4096);
    }

    private SelectedRole selectNewWorker(
            BalanceContext ctx, String group, List<String> requestKeys, Span span) {
        int mediaCount = ctx.getRequest().isVitRouteOnly() ? requestKeys.size() : 0;
        VitConfig vit = vitConfig(ctx);
        long maxLoadAgeNanos = TimeUnit.MILLISECONDS.toNanos(vit.getLoadMaxAgeMs());
        if (requestKeys.isEmpty() || !vit.isCacheAffinityEnabled()) {
            return selectByLoad(ctx, group, mediaCount, maxLoadAgeNanos, span);
        }
        var keys = List.copyOf(new LinkedHashSet<>(requestKeys));
        // Capture candidates and record cold-key placements under the same lock so concurrent
        // selections cannot overwrite newer placements with a stale pre-lock candidate snapshot.
        synchronized (pending) {
            var candidates = directory.candidates(group, keys);
            return rankAndPin(ctx, group, keys, candidates, mediaCount, vit.getMaxExtraInflightInputs(), maxLoadAgeNanos, span);
        }
    }

    private SelectedRole selectByLoad(BalanceContext ctx, String group, int mediaCount, long maxLoadAgeNanos, Span span) {
        while (true) {
            long nowNanos = System.nanoTime();
            long nowUs = TimeUnit.NANOSECONDS.toMicros(nowNanos);
            WorkerStatus selected = null;
            WorkerStatus.VitLoad selectedSample = null;
            long selectedRoutedInputs = 0;
            long bestLoad = Long.MAX_VALUE;
            int ties = 0;
            for (WorkerStatus worker : workers.vitRoutingSnapshot().values()) {
                if (!VitCacheDirectory.isRoutableForGroup(worker, group, nowUs)) {
                    continue;
                }
                long routedInputs = worker.vitRoutedInputs();
                var sample = worker.vitLoad();
                long load = WorkerStatus.estimateVitLoad(sample, nowNanos, maxLoadAgeNanos, routedInputs);
                if (load < bestLoad) {
                    bestLoad = load;
                    ties = 0;
                }
                if (load == bestLoad && ThreadLocalRandom.current().nextInt(++ties) == 0) {
                    selected = worker;
                    selectedSample = sample;
                    selectedRoutedInputs = routedInputs;
                }
            }
            if (selected == null) {
                return null;
            }
            var result = pinRouteWorker(ctx, group, selected);
            if (result == null) {
                return null;
            }
            if (mediaCount == 0) {
                recordLoad(span, selectedSample, nowNanos, maxLoadAgeNanos);
                return result;
            }
            if (selected.tryRecordVitRoute(selectedRoutedInputs, mediaCount)) {
                try {
                    synchronized (pending) {
                        var snapshot = directory.snapshotFor(selected);
                        rememberPlacement(selected, snapshot == null ? null : snapshot.instance(),
                                snapshot == null ? Set.of() : snapshot.keys(), ctx.getRequest().getCacheAffinityKeys(),
                                ctx.getRequest().getGenerateTimeout());
                    }
                    recordLoad(span, selectedSample, nowNanos, maxLoadAgeNanos);
                    return result;
                } catch (RuntimeException | Error failure) {
                    result.close();
                    throw failure;
                }
            }
            // Another route changed the selected worker's load. Release its pin and rank again.
            result.close();
        }
    }

    private SelectedRole pinRouteWorker(BalanceContext ctx, String group, WorkerStatus worker) {
        var pin = workers.captureEndpoint(RoleType.VIT, worker.routingAddress());
        if (pin == null) {
            return null;
        }
        try {
            if (pin.endpoint().getStatus() == worker
                    && (group == null || Objects.equals(group, worker.getGroup()))) {
                return SelectedRole.stateless(pin, status(worker, ctx.getRequestId()));
            }
        } catch (RuntimeException | Error failure) {
            pin.close();
            throw failure;
        }
        pin.close();
        return null;
    }

    private static ServerStatus status(WorkerStatus worker, String requestId) {
        ServerStatus status = new ServerStatus();
        status.setRole(RoleType.VIT);
        status.setWorkerGeneration(worker.getGenerationId());
        status.setServerIp(worker.getIp());
        status.setHttpPort(worker.getPort());
        status.setGrpcPort(worker.getGrpcPort());
        status.setSelectedEngineIndex(worker.getEngineIndex(), worker.getMultiEngineNum());
        status.setGroup(worker.getGroup());
        status.setRequestId(requestId);
        status.setSuccess(true);
        status.setCode(StatusEnum.SUCCESS.getCode());
        return status;
    }

    private SelectedRole rankAndPin(
            BalanceContext ctx,
            String group,
            List<String> keys,
            Map<String, Candidate> candidates,
            int mediaCount,
            long maxExtraInflightInputs,
            long maxLoadAgeNanos, Span span) {
        long now = System.currentTimeMillis();
        long nowNanos = System.nanoTime();
        List<RankedCandidate> rankedCandidates = new ArrayList<>(candidates.size());
        RankedCandidate lowestLoad = null;
        for (Candidate candidate : candidates.values()) {
            if (group != null && !Objects.equals(group, candidate.worker().getGroup())) {
                continue;
            }
            int pendingHits = 0;
            for (String key : keys) {
                if (hasPendingPlacement(key, candidate, now)) {
                    pendingHits++;
                }
            }
            MatchScore score =
                    new MatchScore(
                            candidate.hashHits(),
                            candidate.embeddingHits(),
                            candidate.gpuHits(),
                            pendingHits);
            var sample = candidate.worker().vitLoad();
            long load = WorkerStatus.estimateVitLoad(sample, nowNanos, maxLoadAgeNanos, candidate.worker().vitRoutedInputs());
            var ranked =
                    new RankedCandidate(
                            candidate, score, sample, load, ThreadLocalRandom.current().nextLong());
            rankedCandidates.add(ranked);
            if (lowestLoad == null || RankedCandidate.LOAD_FIRST.compare(ranked, lowestLoad) < 0) {
                lowestLoad = ranked;
            }
        }
        if (lowestLoad == null) {
            return null;
        }
        long minLoad = lowestLoad.load();
        RankedCandidate choice = lowestLoad;
        for (RankedCandidate ranked : rankedCandidates) {
            boolean withinBudget =
                    minLoad == Long.MAX_VALUE
                            || (ranked.load() != Long.MAX_VALUE
                                    && ranked.load() - minLoad <= maxExtraInflightInputs);
            if (withinBudget && RankedCandidate.CACHE_FIRST.compare(ranked, choice) < 0) {
                choice = ranked;
            }
        }
        Candidate selected = choice.candidate();
        var worker = selected.worker();
        var result = pinRouteWorker(ctx, group, worker);
        if (result == null) {
            return null;
        }
        try {
            if (mediaCount > 0) {
                reportTheoreticalHits(ctx.getRequest().getCacheAffinityKeys(), selected, now);
            }
            rememberPlacement(worker, selected.instance(), selected.hashKeys(), keys, ctx.getRequest().getGenerateTimeout());
            if (mediaCount > 0) {
                worker.recordVitRoute(mediaCount);
            }
            recordLoad(span, choice.sample(), nowNanos, maxLoadAgeNanos);
            return result;
        } catch (RuntimeException | Error failure) {
            result.close();
            throw failure;
        }
    }

    private void rememberPlacement(WorkerStatus worker, String instance, Set<String> residentKeys,
                                   List<String> keys, long timeout) {
        long ttl = Math.min(MAX_PENDING_TTL_MS, Math.max(MIN_PENDING_TTL_MS, timeout));
        Placement placement = new Placement(worker, instance, System.currentTimeMillis() + ttl);
        for (String key : keys) {
            if (!residentKeys.contains(key)) {
                pending.put(key, placement);
            }
        }
    }

    private boolean hasPendingPlacement(String key, Candidate candidate, long now) {
        if (candidate == null || candidate.hasCachedImage(key)) {
            return false;
        }
        Placement placement = pending.getIfPresent(key);
        return placement != null && placement.matches(candidate, now);
    }

    private void reportTheoreticalHits(List<String> keys, Candidate selected, long now) {
        // Use the original input list and count before publishing this route's placements.
        int hits = 0;
        for (String key : keys) {
            if (selected.hasCachedImage(key) || hasPendingPlacement(key, selected, now)) {
                hits++;
            }
        }
        if (hits > 0) {
            monitor.report(MetricConstant.VIT_CACHE_AFFINITY_IMAGES, HIT_IMAGES, hits);
        }
    }

    private SelectedRole pinSelectedWorker(BalanceContext ctx, String group, Span span) {
        ServerStatus selected = ctx.getRequest().getSelectedVit();
        if (selected == null) {
            return rejectSelectedWorker(ctx, span, "missing_selection");
        }
        if (selected.getRole() != RoleType.VIT) {
            return rejectSelectedWorker(ctx, span, "role_mismatch");
        }
        if (selected.getServerIp() == null || selected.getHttpPort() <= 0) {
            return rejectSelectedWorker(ctx, span, "missing_address");
        }
        var pin = workers.captureEndpoint(RoleType.VIT, selected.getPhysicalIpPort());
        if (pin == null) {
            return rejectSelectedWorker(ctx, span, "endpoint_unavailable");
        }
        WorkerStatus worker = pin.endpoint().getStatus();
        String rejection = selectedWorkerRejection(selected, worker, group, pin.generationId(), span);
        if (rejection != null) {
            pin.close();
            return rejectSelectedWorker(ctx, span, rejection);
        }
        if (span != null) {
            recordLoad(span, worker.vitLoad(), System.nanoTime(), TimeUnit.MILLISECONDS.toNanos(vitConfig(ctx).getLoadMaxAgeMs()));
        }
        return SelectedRole.stateless(pin, status(worker, ctx.getRequestId()));
    }

    private static SelectedRole rejectSelectedWorker(BalanceContext ctx, Span span, String reason) {
        FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_VALIDATION_REASON, reason);
        FlexlbTrace.setScheduleAttribute(
                ctx.getTraceContext(), FlexlbTrace.VIT_VALIDATION_REASON, reason);
        return null;
    }

    private static String selectedWorkerRejection(
            ServerStatus selected, WorkerStatus worker, String group, long generation, Span span) {
        if (worker == null) {
            return "endpoint_unavailable";
        }
        if (Objects.requireNonNullElse(selected.getEngineIndex(), 0) != worker.getEngineIndex()) {
            return "engine_index_mismatch";
        }
        if (group != null && !Objects.equals(group, worker.getGroup())) {
            if (span != null) {
                FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_POLICY_GROUP, group);
                FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_CURRENT_GROUP, worker.getGroup());
            }
            return "policy_group_mismatch";
        }
        if (!Objects.equals(selected.getGrpcPort(), worker.getGrpcPort())) {
            if (span != null) {
                FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_ADDRESS, selected.getServerIp() + ":" + selected.getGrpcPort());
                FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_CURRENT_GRPC_PORT, (long) worker.getGrpcPort());
            }
            return "grpc_port_mismatch";
        }
        if (!Objects.equals(selected.getGroup(), worker.getGroup())) {
            if (span != null) {
                FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_SELECTED_GROUP, selected.getGroup());
                FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_CURRENT_GROUP, worker.getGroup());
            }
            return "selected_group_mismatch";
        }
        if (selected.getWorkerGeneration() != generation) {
            FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_WORKER_GENERATION, selected.getWorkerGeneration());
            FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_CURRENT_GENERATION, generation);
            return "generation_mismatch";
        }
        return null;
    }

    private static void recordLoad(Span span, WorkerStatus.VitLoad sample, long nowNanos, long maxAgeNanos) {
        if (span == null) { return; }
        if (sample == null) {
            FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_LOAD_STATE, "missing");
            return;
        }
        long age = Math.max(0L, nowNanos - sample.receivedNanos());
        FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_MM_INFLIGHT_INPUTS, sample.reportedInputs());
        FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_LOAD_SAMPLE_AGE_MS, TimeUnit.NANOSECONDS.toMillis(age));
        FlexlbTrace.setAttribute(span, FlexlbTrace.VIT_LOAD_STATE, age <= maxAgeNanos ? "fresh" : "stale");
    }

    private static ServerStatus errorStatus(StrategyErrorType error) {
        ServerStatus status = new ServerStatus();
        status.setCode(error.getErrorCode());
        status.setMessage(error.getErrorMsg());
        return status;
    }

    /**
     * Checks whether a retained multimodal placement still matches the candidate generation and
     * expiry.
     */
    private record Placement(WorkerStatus worker, String instance, long expiry) {
        boolean matches(Candidate candidate, long now) {
            return candidate != null
                    && worker == candidate.worker()
                    && expiry > now
                    && (instance == null || Objects.equals(instance, candidate.instance()));
        }
    }

    /**
     * Keeps each candidate's cache score and load together for both rankings.
     */
    private record RankedCandidate(
            Candidate candidate, MatchScore score, WorkerStatus.VitLoad sample, long load, long tieBreaker) {
        private static final Comparator<RankedCandidate> CACHE_FIRST =
                Comparator.comparing(RankedCandidate::score, Comparator.reverseOrder())
                        .thenComparingLong(RankedCandidate::load)
                        .thenComparingLong(RankedCandidate::tieBreaker);
        private static final Comparator<RankedCandidate> LOAD_FIRST =
                Comparator.comparingLong(RankedCandidate::load).thenComparing(CACHE_FIRST);
    }

    /**
     * Orders multimodal candidates by the configured cache coverage and residency preference.
     */
    private record MatchScore(int hashHits, int embeddingHits, int gpuHits, int pendingHits)
            implements Comparable<MatchScore> {
        @Override
        public int compareTo(MatchScore other) {
            int result = Integer.compare(hashHits, other.hashHits);
            if (result == 0) {
                result = Integer.compare(embeddingHits, other.embeddingHits);
            }
            if (result == 0) {
                result = Integer.compare(gpuHits, other.gpuHits);
            }
            return result == 0 ? Integer.compare(pendingHits, other.pendingHits) : result;
        }
    }
}
