package org.flexlb.balance.strategy;

import com.sun.management.ThreadMXBean;
import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.delivery.DeliveryMetrics;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.planner.GroupPlanner;
import org.flexlb.balance.prediction.FormulaPredictor;
import org.flexlb.balance.prediction.PrefillBatchFeatures;
import org.flexlb.balance.prediction.PrefillTimePredictor;
import org.flexlb.balance.projection.QueueSnapshot;
import org.flexlb.balance.projection.RouteProjection;
import org.flexlb.balance.projection.WorkSnapshot;
import org.flexlb.balance.scheduler.PlacementKey;
import org.flexlb.balance.scheduler.RequestRegistry;
import org.flexlb.balance.scheduler.RouteDeliveryStrategy;
import org.flexlb.cache.domain.CacheMatchResult;
import org.flexlb.cache.domain.CacheMatchSource;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.master.TaskInfo;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.master.WorkerStatusResponse;
import org.flexlb.dao.route.RoleType;
import org.flexlb.enums.TaskPhase;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.sync.status.WorkerDirectory;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Performance regression tests for Prefill routing with detailed and detail-less foreign tasks.
 */
@Tag("performance-regression")
class ForeignWorkProjectionPerformanceTest {
    private static final String PROD_EXPRESSION =
            "116.2889 + 0.0002552557*totalComputeTokens"
                    + " + 0.0008393186*max(0, totalComputeTokens - 40960)"
                    + " + 0.002305878*max(0, totalComputeTokens - 114688)"
                    + " + 0.002935592*max(0, totalComputeTokens - 524288)"
                    + " + 1.160541e-05*totalHitCacheTokens";

    private static final long NOW_MS = 100_000L;
    private static final int FLEET_SIZE = 16;

    private static final Comparator<GroupPlanner.Item> PRIORITY =
            Comparator.comparingInt(GroupPlanner.Item::priority)
                    .reversed()
                    .thenComparingLong(GroupPlanner.Item::enqueueSeq)
                    .thenComparing(GroupPlanner.Item::requestId);

    @Test
    @Timeout(value = 30, unit = TimeUnit.SECONDS)
    void foreignWorkProjectionReusesPricedSnapshotAcrossRoutingCalls() {
        FormulaPredictor formula = new FormulaPredictor(PROD_EXPRESSION);
        AtomicInteger singleCalls = new AtomicInteger();
        PrefillTimePredictor.Evaluator evaluator = countingEvaluator(formula, singleCalls);
        RouteProjection.DeliveryProjection route =
                new RouteDeliveryStrategy(mock(RequestRegistry.class), mock(DeliveryMetrics.class))
                        .projectionPolicy();
        ThreadMXBean allocationBean = allocationBean();
        long threadId = Thread.currentThread().threadId();

        for (int queueDepth : new int[] {0, 4}) {
            QueueSnapshot queue = queueWithItems(queueDepth);
            long baselineBytes = -1L;
            for (int foreignCount : new int[] {0, 16, 128}) {
                WorkSnapshot snapshot = foreignSnapshot(foreignCount, 0L);
                RouteProjection.Inputs inputs = new RouteProjection.Inputs(queue, snapshot);

                // Warmup JIT and prime both snapshot foreign cache and PredictionBoundary probe
                // cache.
                for (int i = 0; i < 2_000; i++) {
                    var view =
                            RouteProjection.projectView(
                                    inputs,
                                    "probe-" + i,
                                    50,
                                    NOW_MS,
                                    NOW_MS + 60_000L,
                                    108_641L,
                                    30_000L,
                                    30_000L,
                                    evaluator,
                                    route,
                                    NOW_MS + 20L);
                    assertEquals(RouteProjection.Candidate.State.MODELED, view.state());
                }

                int rounds = 5;
                int opsPerRound = 10_000;
                long[] nsPerOpSamples = new long[rounds];
                long[] bytesPerOpSamples = new long[rounds];
                singleCalls.set(0);
                long checksum = 0L;

                for (int round = 0; round < rounds; round++) {
                    long beforeBytes = allocatedBytes(allocationBean, threadId);
                    long startedNs = System.nanoTime();
                    for (int i = 0; i < opsPerRound; i++) {
                        var view =
                                RouteProjection.projectView(
                                        inputs,
                                        "probe",
                                        50,
                                        NOW_MS,
                                        NOW_MS + 60_000L,
                                        108_641L,
                                        30_000L,
                                        30_000L,
                                        evaluator,
                                        route,
                                        NOW_MS + 20L + (i & 15));
                        checksum += view.projectedTtftMsValue();
                    }
                    long elapsedNs = System.nanoTime() - startedNs;
                    long allocatedBytes = allocatedBytes(allocationBean, threadId) - beforeBytes;
                    nsPerOpSamples[round] = elapsedNs / opsPerRound;
                    bytesPerOpSamples[round] =
                            allocationBean == null ? 0L : allocatedBytes / opsPerRound;
                }

                assertTrue(checksum > 0L);
                assertEquals(
                        0,
                        singleCalls.get(),
                        "steady-state routing must reuse cached foreign pricing and probe prediction");
                Arrays.sort(nsPerOpSamples);
                Arrays.sort(bytesPerOpSamples);
                long medianNs = nsPerOpSamples[rounds / 2];
                long maxBytes = bytesPerOpSamples[rounds - 1];
                System.out.printf(
                        "FlexLB foreign projection steady-state: queue_depth=%d foreign=%d median_ns=%d max_ns=%d bytes_per_op=%d eval_calls=%d%n",
                        queueDepth,
                        foreignCount,
                        medianNs,
                        nsPerOpSamples[rounds - 1],
                        maxBytes,
                        singleCalls.get());
                if (allocationBean != null) {
                    if (queueDepth == 0) {
                        assertTrue(
                                maxBytes <= 64L,
                                "empty-queue steady-state foreign projection must be allocation-free; got "
                                        + maxBytes
                                        + " bytes/op");
                    } else if (foreignCount == 0) {
                        baselineBytes = maxBytes;
                    } else {
                        assertTrue(
                                maxBytes <= baselineBytes + 64L,
                                "foreign work added unexpected steady-state allocation: baseline="
                                        + baselineBytes
                                        + " bytes/op, foreign("
                                        + foreignCount
                                        + ")="
                                        + maxBytes
                                        + " bytes/op");
                    }
                }
                assertTrue(
                        medianNs < 10_000L,
                        "steady-state foreign projection median ns too high: " + medianNs);
            }
        }

        QueueSnapshot queue = queueWithItems(4);

        // Cold poll: fresh WorkSnapshot per projection call with F=128 detailed foreign tasks.
        int coldOps = 1_000;
        RouteProjection.Inputs[] coldInputs = new RouteProjection.Inputs[coldOps];
        for (int i = 0; i < coldOps; i++) {
            coldInputs[i] = new RouteProjection.Inputs(queue, foreignSnapshot(128, i + 1L));
        }
        // Prime PredictionBoundary probe cache with a separate snapshot so probe itself stays
        // cached.
        RouteProjection.projectView(
                new RouteProjection.Inputs(queue, foreignSnapshot(128, 9_999L)),
                "probe",
                50,
                NOW_MS,
                NOW_MS + 60_000L,
                108_641L,
                30_000L,
                30_000L,
                evaluator,
                route,
                NOW_MS + 10L);

        singleCalls.set(0);
        long[] coldLatenciesNs = new long[coldOps];
        long beforeColdBytes = allocatedBytes(allocationBean, threadId);
        long coldChecksum = 0L;
        for (int i = 0; i < coldOps; i++) {
            long started = System.nanoTime();
            var view =
                    RouteProjection.projectView(
                            coldInputs[i],
                            "probe",
                            50,
                            NOW_MS,
                            NOW_MS + 60_000L,
                            108_641L,
                            30_000L,
                            30_000L,
                            evaluator,
                            route,
                            NOW_MS + 20L);
            coldLatenciesNs[i] = System.nanoTime() - started;
            coldChecksum += view.projectedTtftMsValue();
        }
        long coldBytesPerPoll =
                allocationBean == null
                        ? 0L
                        : (allocatedBytes(allocationBean, threadId) - beforeColdBytes) / coldOps;
        assertTrue(coldChecksum > 0L);
        // Exactly 128 formula evaluations per cold snapshot; PredictionBoundary's incoming probe
        // cache must NOT be evicted across all 1,000 cold snapshots.
        assertEquals(
                128 * coldOps,
                singleCalls.get(),
                "each cold snapshot prices 128 foreign tasks once without evicting probe cache");
        Arrays.sort(coldLatenciesNs);
        long coldMedianNs = coldLatenciesNs[coldOps / 2];
        long coldP99Ns = coldLatenciesNs[(int) (coldOps * 0.99)];
        System.out.printf(
                "FlexLB foreign projection cold-poll: foreign=128 median_ns=%d p99_ns=%d bytes_per_poll=%d eval_calls=%d%n",
                coldMedianNs, coldP99Ns, coldBytesPerPoll, singleCalls.get());
        assertTrue(coldP99Ns < 5_000_000L, "cold-poll p99 ns too high: " + coldP99Ns);
    }

    @Test
    @Timeout(value = 30, unit = TimeUnit.SECONDS)
    void fleetSelectionWithForeignRequestsStaysFastWithDetailedAndDetailLessTasks() {
        measureFleetScenario("warmup", 0, false);
        long baselineMedianNs = measureFleetScenario("A_no_foreign", 0, false);
        long detailedMedianNs = measureFleetScenario("B_64_detailed_foreign", 64, true);
        long detailLessMedianNs = measureFleetScenario("C_64_detail_less_foreign", 64, false);

        assertTrue(
                detailedMedianNs < Math.max(baselineMedianNs * 4L, 500_000L),
                "16-worker steady-state selection with 64 detailed foreign requests regressed: baseline="
                        + baselineMedianNs
                        + "ns detailed="
                        + detailedMedianNs
                        + "ns");
        assertTrue(
                detailLessMedianNs < Math.max(baselineMedianNs * 4L, 500_000L),
                "16-worker steady-state selection with 64 detail-less foreign requests regressed: baseline="
                        + baselineMedianNs
                        + "ns detailLess="
                        + detailLessMedianNs
                        + "ns");
    }

    private long measureFleetScenario(String label, int foreignPerWorker, boolean detailed) {
        FlexlbConfig config = StrategyTestSupport.config();
        config.getRouter()
                .getRoles()
                .getPrefill()
                .getExecutionTimeEstimator()
                .setExpression(PROD_EXPRESSION);
        config.getDispatcher().setMaxInflightPerPrefillWorker(256);
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        EndpointRegistry registry = StrategyTestSupport.endpointRegistry(configService);
        try {
            List<PrefillEndpoint> endpoints = new ArrayList<>(FLEET_SIZE);
            for (int w = 1; w <= FLEET_SIZE; w++) {
                WorkerStatus status =
                        StrategyTestSupport.workerStatus(
                                RoleType.PREFILL,
                                null,
                                "10.0.0." + w,
                                8080,
                                9080,
                                true,
                                1_000_000L,
                                1_000_000L);
                PrefillEndpoint endpoint =
                        (PrefillEndpoint)
                                StrategyTestSupport.publishEndpoint(
                                        registry,
                                        RoleType.PREFILL,
                                        "10.0.0." + w + ":8080@0",
                                        status);
                endpoints.add(endpoint);
                if (foreignPerWorker > 0) {
                    applyForeignStatus(endpoint, w, foreignPerWorker, detailed);
                }
            }

            CacheAwareService cache = mock(CacheAwareService.class);
            when(cache.findMatchingEngines(any()))
                    .thenReturn(CacheMatchResult.empty(CacheMatchSource.KVCM));
            EngineHealthReporter reporter = mock(EngineHealthReporter.class);
            CostBasedPrefillStrategy strategy =
                    new CostBasedPrefillStrategy(new WorkerDirectory(registry), cache, reporter);

            BalanceContext context = new BalanceContext(config);
            Request request = new Request();
            request.setSeqLen(108_641L);
            request.setPriority(50);
            request.setBlockCacheKeys(List.of());
            context.setRequest(request);
            long expiresAtMs = System.currentTimeMillis() + 60_000L;

            for (int i = 0; i < 200; i++) {
                request.setRequestId("warm-" + i);
                context.setSchedulingMetadata(SchedulingMetadata.explicit(50, expiresAtMs));
                PlacementResult<SelectedRole, PlacementKey> res =
                        strategy.select(context, RoleType.PREFILL, null);
                assertEquals(PlacementResult.Status.SUCCESS, res.status());
                try (SelectedRole ignored = res.value()) {
                    assertEquals(endpoints.size(), FLEET_SIZE);
                }
            }

            int ops = 500;
            long[] latenciesNs = new long[ops];
            ThreadMXBean allocationBean = allocationBean();
            long threadId = Thread.currentThread().threadId();
            long beforeBytes = allocatedBytes(allocationBean, threadId);
            for (int i = 0; i < ops; i++) {
                request.setRequestId("bench-" + i);
                context.setSchedulingMetadata(SchedulingMetadata.explicit(50, expiresAtMs));
                long started = System.nanoTime();
                PlacementResult<SelectedRole, PlacementKey> res =
                        strategy.select(context, RoleType.PREFILL, null);
                latenciesNs[i] = System.nanoTime() - started;
                assertEquals(PlacementResult.Status.SUCCESS, res.status());
                try (SelectedRole selected = res.value()) {
                    assertTrue(selected.prefillWorkMs() > 0L);
                }
            }
            long bytesPerSelect =
                    allocationBean == null
                            ? 0L
                            : (allocatedBytes(allocationBean, threadId) - beforeBytes) / ops;

            var decision = context.getRoutingTelemetry().routingDecisions().get(RoleType.PREFILL);
            assertEquals("MODELED", decision.candidates().getFirst().predictionState());

            Arrays.sort(latenciesNs);
            long medianNs = latenciesNs[ops / 2];
            long p95Ns = latenciesNs[(int) (ops * 0.95)];
            long p99Ns = latenciesNs[(int) (ops * 0.99)];
            System.out.printf(
                    "FlexLB fleet select [%s]: workers=%d foreign_per_worker=%d median_us=%.2f p95_us=%.2f p99_us=%.2f bytes_per_select=%d%n",
                    label,
                    FLEET_SIZE,
                    foreignPerWorker,
                    medianNs / 1_000.0,
                    p95Ns / 1_000.0,
                    p99Ns / 1_000.0,
                    bytesPerSelect);
            return medianNs;
        } finally {
            registry.close();
        }
    }

    private static void applyForeignStatus(
            PrefillEndpoint endpoint, int workerIndex, int foreignCount, boolean detailed) {
        WorkerStatus status = endpoint.getStatus();
        WorkerStatusResponse response =
                StrategyTestSupport.response(
                        RoleType.PREFILL,
                        true,
                        1_000_000L,
                        1_000_000L,
                        status.appliedStatusCursor().statusVersion() + 1L);
        int runningCount = foreignCount / 2;
        int waitingCount = foreignCount - runningCount;
        Map<String, TaskInfo> taskInfo = new LinkedHashMap<>(foreignCount * 2);
        for (int i = 0; i < runningCount; i++) {
            String id = "foreign-" + workerIndex + "-r-" + i;
            taskInfo.put(id, foreignTask(id, TaskPhase.RUNNING, i, detailed));
        }
        for (int i = 0; i < waitingCount; i++) {
            String id = "foreign-" + workerIndex + "-w-" + i;
            taskInfo.put(id, foreignTask(id, TaskPhase.PENDING, runningCount + i, detailed));
        }
        response.setRunningQueryLen(runningCount);
        response.setWaitingQueryLen(waitingCount);
        response.setRunningTaskInfo(taskInfo);
        status.lock.lock();
        try {
            endpoint.applyPreparedStatus(
                            status, status.prepareNewStatus(status.freezeStatusResponse(response)))
                    .run();
        } finally {
            status.lock.unlock();
        }
    }

    private static TaskInfo foreignTask(String id, TaskPhase phase, int index, boolean detailed) {
        TaskInfo task = new TaskInfo();
        task.setRequestId(id);
        task.setPhase(phase);
        if (detailed) {
            long seqLen = 40_000L + (index % 16) * 5_000L;
            long prefix = (index % 8) * 4_000L;
            task.setInputLength(seqLen);
            task.setPrefixLength(prefix);
        } else {
            task.setInputLength(0L);
            task.setPrefixLength(0L);
        }
        return task;
    }

    private static QueueSnapshot queueWithItems(int count) {
        List<GroupPlanner.Item> items = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            items.add(
                    new GroupPlanner.Item(
                            "q-" + i, 40, i + 1L, 10_000L, NOW_MS + 60_000L, 50_000L, 10_000L));
        }
        items.sort(PRIORITY);
        GroupPlanner.Constraints constraints =
                new GroupPlanner.Constraints(4, 1_000_000L, 1_000_000L, 0L, 0L);
        return new QueueSnapshot(NOW_MS, true, PRIORITY, constraints, items, null);
    }

    private static WorkSnapshot foreignSnapshot(int count, long idOffset) {
        if (count == 0) {
            return new WorkSnapshot(NOW_MS, List.of(), List.of(), 0L);
        }
        List<WorkSnapshot.ForeignWork> foreign = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            WorkSnapshot.Phase phase =
                    (i & 1) == 0
                            ? WorkSnapshot.Phase.ENGINE_RUNNING
                            : WorkSnapshot.Phase.ENGINE_QUEUED;
            long seqLen = 40_000L + (i % 16) * 5_000L;
            long hitCache = (i % 8) * 4_000L;
            long elapsedMs = phase == WorkSnapshot.Phase.ENGINE_RUNNING ? 10L : 0L;
            foreign.add(
                    new WorkSnapshot.ForeignWork(
                            "f-" + idOffset + "-" + i, phase, seqLen, hitCache, elapsedMs));
        }
        return new WorkSnapshot(NOW_MS, List.of(), List.of(), 0L, foreign);
    }

    private static PrefillTimePredictor.Evaluator countingEvaluator(
            PrefillTimePredictor.Evaluator delegate, AtomicInteger singleCalls) {
        return new PrefillTimePredictor.Evaluator() {
            @Override
            public Object snapshotIdentity() {
                return delegate.snapshotIdentity();
            }

            @Override
            public long estimateMs(long totalTokens, long hitTokens) {
                singleCalls.incrementAndGet();
                return delegate.estimateMs(totalTokens, hitTokens);
            }

            @Override
            public double predictBatchMs(PrefillBatchFeatures features) {
                return delegate.predictBatchMs(features);
            }

            @Override
            public PrefillTimePredictor.BatchPrediction newBatchPrediction() {
                return delegate.newBatchPrediction();
            }
        };
    }

    private static ThreadMXBean allocationBean() {
        if (ManagementFactory.getThreadMXBean() instanceof ThreadMXBean bean
                && bean.isThreadAllocatedMemorySupported()) {
            bean.setThreadAllocatedMemoryEnabled(true);
            return bean;
        }
        return null;
    }

    private static long allocatedBytes(ThreadMXBean bean, long threadId) {
        return bean == null ? 0L : bean.getThreadAllocatedBytes(threadId);
    }
}
