package org.flexlb.balance.strategy;

import org.flexlb.cache.domain.CacheMatchQuery;
import org.flexlb.config.KvcmCacheMatchingConfig;
import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.endpoint.PrefillState;
import org.flexlb.balance.projection.RouteProjection;
import org.flexlb.balance.scheduler.PlacementKey;
import org.flexlb.balance.scheduler.ScheduledRequest;
import org.flexlb.cache.domain.CacheMatchResult;
import org.flexlb.cache.domain.CacheMatchSource;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.config.ConfigService;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.PreemptionConfig;
import org.flexlb.config.QueueOrderingConfig;
import org.flexlb.config.RoutingConfig;
import org.flexlb.config.SchedulerConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.master.TaskInfo;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.enums.TaskPhase;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.sync.status.WorkerDirectory;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.ArgumentCaptor;
import org.mockito.Mockito;

import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import org.flexlb.balance.prediction.FormulaPredictor;
import org.flexlb.testfixture.PriorityQueueFixture;


/**
 * Checks Prefill selection observations and metric failures without changing valid selection
 * results.
 */
class CostBasedPrefillSelectionMetricTest {
    private static final int FULL_FLEET_SIZE = 750;

    private FlexlbConfig config;
    private EndpointRegistry registry;
    private CacheAwareService cache;
    private EngineHealthReporter reporter;
    private PrefillCandidateRanking ranking;
    private CostBasedPrefillStrategy strategy;
    private BalanceContext context;

    @BeforeEach
    void setUp() {
        config = StrategyTestSupport.config();
        config.getRouter()
                .getRoles()
                .getPrefill()
                .getExecutionTimeEstimator()
                .setExpression("sum(computeTokens)");
        ConfigService configService = mock(ConfigService.class);
        when(configService.loadBalanceConfig()).thenReturn(config);
        registry = StrategyTestSupport.endpointRegistry(configService);
        publish("10.0.0.1", 8080);

        cache = mock(CacheAwareService.class);
        when(cache.findMatchingEngines(any()))
                .thenReturn(CacheMatchResult.empty(CacheMatchSource.KVCM));
        reporter = mock(EngineHealthReporter.class);
        ranking = new PrefillCandidateRanking(reporter);
        strategy = new CostBasedPrefillStrategy(new WorkerDirectory(registry), cache, reporter);

        Request request = new Request();
        request.setRequestId("10001");
        request.setSeqLen(1_000L);
        request.setPriority(50);
        request.setBlockCacheKeys(List.of());
        context = new BalanceContext(config);
        context.setRequest(request);
        context.setSchedulingMetadata(
                SchedulingMetadata.explicit(50, System.currentTimeMillis() + 60_000L));
    }

    @ParameterizedTest
    @ValueSource(longs = {16L, 32L})
    void kvcmUsesOnlyACommonCandidateBlockSize(long secondBlockSize) {
        config.setCacheMatching(new KvcmCacheMatchingConfig());
        context.getRequest().setBlockCacheKeys(List.of(101L));
        publish("10.0.0.2", 8080);
        var first = registry.get(RoleType.PREFILL, "10.0.0.1:8080@0");
        var second = registry.get(RoleType.PREFILL, "10.0.0.2:8080@0");
        StrategyTestSupport.setCacheStatus(first.getStatus(), 16L, 1_000_000L);
        StrategyTestSupport.setCacheStatus(second.getStatus(), secondBlockSize, 1_000_000L);
        try (var selected = select()) {
            assertNotNull(selected);
        }
        if (secondBlockSize == 16L) {
            var query = ArgumentCaptor.forClass(CacheMatchQuery.class);
            verify(cache).findMatchingEngines(query.capture());
            assertEquals(16L, query.getValue().blockSize());
        } else {
            verify(cache, org.mockito.Mockito.never()).findMatchingEngines(any());
        }
    }

    @AfterEach
    void tearDown() {
        registry.close();
    }

    @Test
    void pvCapturesRealCacheQueryAndSelectionAcrossRetries() {
        when(cache.findMatchingEngines(any()))
                .thenReturn(new CacheMatchResult(Map.of(), CacheMatchSource.KVCM, 37L, 100L));
        for (int attempt = 0; attempt < 2; attempt++) {
            try (SelectedRole selected = select()) {
                var decision =
                        context.getRoutingTelemetry().routingDecisions().get(RoleType.PREFILL);
                assertEquals("CostBasedPrefill", decision.strategy());
                assertEquals("10.0.0.1:8080@0", decision.selectedEndpoint());
                assertEquals(1, decision.candidates().size());
                assertTrue(decision.candidates().getFirst().selected());
                assertEquals(
                        selected.serverStatus().getPrefillTime(),
                        decision.candidates().getFirst().projectedTtftMs());
                assertEquals(
                        decision.selectionReason(),
                        context.getRoutingTelemetry().selectionReasons().get(RoleType.PREFILL));
            }
        }
        assertEquals("KVCM", context.getRoutingTelemetry().cacheSource());
        assertEquals(2, context.getRoutingTelemetry().cacheQueryCount());
        assertEquals(74L, context.getRoutingTelemetry().cacheQueryUs());
        assertEquals(
                "10.0.0.1",
                context.getRoutingTelemetry().cacheSelections().get(RoleType.PREFILL).selectedIp());
        assertEquals(1, context.getRoutingTelemetry().routingDecisions().size());
        assertEquals(
                2,
                context.getRoutingTelemetry()
                        .routingDecisions()
                        .get(RoleType.PREFILL)
                        .routingAttempt());
    }

    @Test
    void selectionDoesNotOwnTheRequestDeadline() {
        context.setSchedulingMetadata(
                SchedulingMetadata.explicit(50, System.currentTimeMillis() - 1L));

        try (SelectedRole ignored = select()) {
            assertTrue(ignored.serverStatus().isSuccess());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"10.0.0.1:8080@0", "10.0.0.1:8080"})
    void selectedPrefillReportsInputTokensAlongsideHitTokens(String cacheWorkerKey) {
        when(cache.findMatchingEngines(any()))
                .thenReturn(
                        new CacheMatchResult(
                                Map.of(cacheWorkerKey, HostCacheMatch.local(2)),
                                CacheMatchSource.KVCM,
                                0L,
                                100L));

        try (SelectedRole ignored = select()) {
            verify(reporter)
                    .reportCacheHitMetrics(RoleType.PREFILL, "10.0.0.1:8080", 200L, 1_000L, 0.2);
            verify(reporter)
                    .reportKvcmSelectedMatch(RoleType.PREFILL, "10.0.0.1:8080", 200L, 200L, 1_000L);
        }
    }

    @ParameterizedTest
    @CsvSource({"5,1,false", "50,1,false", "5,2,false", "50,1,true", "10,1,true", "5,1,true"})
    void queuedNonBatchRequestsRemainSelectableAndKeepTheirQueuePosition(
            int incomingPriority, int requestLimit, boolean preemptionConfigured) {
        registry.close();
        config.queueScheduler().getDecision().setMaxRequests(2);
        config.getDispatcher().setMaxInflightPerPrefillWorker(requestLimit);
        config.queueScheduler().getDecision().setMaxCollectionWaitMs(60_000L);
        QueueOrderingConfig ordering = QueueOrderingConfig.priority();
        ordering.setPreemption(null);
        if (preemptionConfigured) {
            PreemptionConfig preemption = new PreemptionConfig();
            preemption.setAllowedVictimStages(Set.of());
            ordering.setPreemption(preemption);
        }
        config.queueScheduler().setOrdering(ordering);
        ConfigService service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        registry = StrategyTestSupport.endpointRegistry(service);
        publish("10.0.0.1", 8080);
        strategy = new CostBasedPrefillStrategy(new WorkerDirectory(registry), cache, reporter);
        PrefillEndpoint endpoint =
                (PrefillEndpoint) registry.get(RoleType.PREFILL, "10.0.0.1:8080@0");
        Request queuedRequest = new Request();
        queuedRequest.setRequestId("9001");
        queuedRequest.setSeqLen(1_000L);
        queuedRequest.setPriority(10);
        BalanceContext queuedContext = new BalanceContext(config);
        queuedContext.setRequest(queuedRequest);
        queuedContext.setSchedulingMetadata(
                SchedulingMetadata.explicit(10, System.currentTimeMillis() + 120_000L));
        ScheduledRequest queued =
                new ScheduledRequest(
                        queuedContext,
                        new CompletableFuture<>(),
                        null,
                        null,
                        null,
                        endpoint,
                        null,
                        null,
                        System.currentTimeMillis());
        assertTrue(StrategyTestSupport.offer(endpoint, queued));
        context.setSchedulingMetadata(
                SchedulingMetadata.explicit(
                        incomingPriority, System.currentTimeMillis() + 120_000L));

        PlacementResult<SelectedRole, PlacementKey> result =
                strategy.select(context, RoleType.PREFILL, null);

        try (SelectedRole selected = result.value()) {
            assertEquals(PlacementResult.Status.SUCCESS, result.status());
            assertEquals("10.0.0.1", selected.serverStatus().getServerIp());
            assertTrue(selected.prefillWorkMs() > 0L);
        }
        assertEquals(
                1,
                endpoint.captureRouteProjectionInputs().queue().activeItems().size(),
                "selection must not evict a lower-priority queued request");
    }

    @ParameterizedTest
    @CsvSource({"false,NON_BATCH", "true,BATCH"})
    void everyDeliveryModeReportsItsSelectionEstimates(boolean batchDelivery, String deliveryMode) {
        config.setDispatcher(batchDelivery ?  DispatcherConfig.batch () : PriorityQueueFixture.smoothCostOrderedNonBatch());

        try (SelectedRole selected = select()) {
            ArgumentCaptor<Long> ttft = ArgumentCaptor.forClass(Long.class);
            ArgumentCaptor<Long> execution = ArgumentCaptor.forClass(Long.class);
            verify(reporter)
                    .reportPrefillSelectedEstimates(
                            Mockito.eq(RoleType.PREFILL),
                            Mockito.eq("10.0.0.1:8080"),
                            Mockito.eq(deliveryMode),
                            ttft.capture(),
                            execution.capture());
            assertEquals(selected.serverStatus().getPrefillTime(), ttft.getValue());
            assertEquals(selected.prefillWorkMs(), execution.getValue());
        }
    }

    @Test
    void batchWaitsForSelectedGenerationToRefresh() {
        config.setScheduler(PriorityQueueFixture.singlePriorityQueue());
        config.setDispatcher(DispatcherConfig.batch());
        String address = "10.0.0.1:8080@0";
        var status = registry.get(RoleType.PREFILL, address).getStatus();
        long freshnessUs = TimeUnit.MINUTES.toMicros(1);
        status.configureStatusFreshness(freshnessUs);
        status.lock.lock();
        try {
            status.recordStatusApplied(System.nanoTime() / 1000 - 2 * freshnessUs);
        } finally {
            status.lock.unlock();
        }

        var blocked = strategy.select(context, RoleType.PREFILL, null);
        assertEquals(PlacementResult.Status.BLOCKED, blocked.status());
        assertEquals(PlacementKey.exact(RoleType.PREFILL, null, address), blocked.blocker());
        assertEquals("STATUS_STALE", context.selectionReason(RoleType.PREFILL));

        status.lock.lock();
        try {
            status.recordStatusApplied(System.nanoTime() / 1000);
        } finally {
            status.lock.unlock();
        }
        try (SelectedRole selected = select()) {
            assertEquals("10.0.0.1", selected.serverStatus().getServerIp());
        }

        status.lock.lock();
        try {
            assertTrue(status.tryClaimHealthRetirement(System.nanoTime() / 1000, 0));
        } finally {
            status.lock.unlock();
        }
        var retiring = strategy.select(context, RoleType.PREFILL, null);
        assertEquals(PlacementResult.Status.BLOCKED, retiring.status());
        assertEquals(new PlacementKey(RoleType.PREFILL, null), retiring.blocker());
        assertEquals("ENDPOINT_GENERATION_CHANGED", context.selectionReason(RoleType.PREFILL));
    }

    @Test
    void telemetryFailureNeverChangesAValidSelection() {
        doThrow(new IllegalStateException("metrics unavailable"))
                .when(reporter)
                .reportPrefillSelectedEstimates(
                        any(), any(), any(), Mockito.anyLong(), Mockito.anyLong());

        try (SelectedRole selected = select()) {
            assertTrue(selected.serverStatus().isSuccess());
            assertEquals("10.0.0.1", selected.serverStatus().getServerIp());
        }
    }

    @Test
    void cacheLeaderInsideTtftCapOverridesTheBaselineCandidate() {
        configureAffinity(600L, 5.0);

        try (SelectedRole selected = select()) {
            assertEquals("10.0.0.2", selected.serverStatus().getServerIp());
            verify(reporter)
                    .reportCacheAffinityDecision(RoleType.PREFILL, "10.0.0.2:8080", "CACHE_LEADER");
        }
    }

    @Test
    void cacheLeaderAtEndOfFullFleetRemainsEligible() {
        configureAffinity(600L, 5.0);
        String cacheLeader = null;
        for (int index = 2; index < FULL_FLEET_SIZE; index++) {
            String ip = "10.2." + index / 250 + '.' + index % 250;
            publish(ip, 8080);
            cacheLeader = ip;
        }
        when(cache.findMatchingEngines(any()))
                .thenReturn(
                        new CacheMatchResult(
                                Map.of(cacheLeader + ":8080", HostCacheMatch.local(5)),
                                CacheMatchSource.KVCM,
                                0L,
                                100L));

        try (SelectedRole selected = select()) {
            assertEquals(
                    cacheLeader,
                    selected.serverStatus().getServerIp(),
                    "cache-first must inspect the complete 750-node fleet");
            var decision = context.getRoutingTelemetry().routingDecisions().get(RoleType.PREFILL);
            assertTrue(decision.snapshotTruncated());
            assertEquals(5, decision.candidates().size());
            assertEquals(
                    5,
                    decision.candidates().stream()
                            .map(candidate -> candidate.endpoint())
                            .distinct()
                            .count());
            assertEquals(cacheLeader + ":8080@0", decision.candidates().getFirst().endpoint());
            assertTrue(decision.candidates().getFirst().selected());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void fullCacheLeaderIsSkippedByDirectAndStillEligibleForQueue(boolean direct) {
        registry.close();
        if (direct) {
            config.setScheduler(SchedulerConfig.direct());
        }
        config.getDispatcher().setMaxInflightPerPrefillWorker(1);
        ConfigService service = mock(ConfigService.class);
        when(service.loadBalanceConfig()).thenReturn(config);
        registry = StrategyTestSupport.endpointRegistry(service);
        strategy = new CostBasedPrefillStrategy(new WorkerDirectory(registry), cache, reporter);
        publish("10.0.0.1", 8080);
        configureAffinity(1_000L, 30.0);
        var hot = (PrefillEndpoint) registry.get(RoleType.PREFILL, "10.0.0.2:8080@0");
        var cold = (PrefillEndpoint) registry.get(RoleType.PREFILL, "10.0.0.1:8080@0");

        try (var hotReservation = occupyRouteSlot(hot, "10002")) {
            assertFalse(hot.canAcceptRequest());
            try (var selected = select()) {
                assertEquals(
                        direct ? "10.0.0.1" : "10.0.0.2", selected.serverStatus().getServerIp());
            }
            if (direct) {
                try (var coldReservation = occupyRouteSlot(cold, "10003")) {
                    var result = strategy.select(context, RoleType.PREFILL, null);
                    assertEquals(PlacementResult.Status.BLOCKED, result.status());
                    assertEquals(
                            StrategyErrorType.PRIORITY_ADMISSION_REJECTED.getErrorCode(),
                            result.failure().getCode());
                }
            } else {
                assertFalse(hot.routeAdmissionAvailability().isAvailable());
            }
        }
        assertTrue(hot.routeAdmissionAvailability().isAvailable());
        try (var selected = select()) {
            assertEquals("10.0.0.2", selected.serverStatus().getServerIp());
        }
    }

    @Test
    void exactCostTiesRotateWithoutShrinkingTheCandidateFleet() {
        publish("10.0.0.2", 8080);
        publish("10.0.0.3", 8080);

        Set<String> selectedIps = new HashSet<>();
        for (int index = 0; index < 3; index++) {
            context.getRequest().setRequestId(Long.toString(30_000L + index));
            try (SelectedRole selected = select()) {
                selectedIps.add(selected.serverStatus().getServerIp());
            }
        }

        assertEquals(Set.of("10.0.0.1", "10.0.0.2", "10.0.0.3"), selectedIps);
    }

    @ParameterizedTest
    @CsvSource({"400,5.0,OVER_CAP", "600,60.0,LOW_CACHE_HIT"})
    void cacheAffinityGateUsesTheConfiguredBaselineCandidate(
            long maxExtraTtftMs, double minPrefixHitPercent, String reason) {
        config.getRouter().getRoles().getPrefill().getHotspotRelease().setEnabled(false); configureAffinity(maxExtraTtftMs, minPrefixHitPercent);

        try (SelectedRole selected = select()) {
            assertEquals("10.0.0.1", selected.serverStatus().getServerIp());
            verify(reporter).reportCacheAffinityDecision(RoleType.PREFILL, "10.0.0.1:8080", reason);
        }
    }

    @ParameterizedTest
    @CsvSource({"20,300,1", "19,300,0", "20,299,0"})
    void cacheAffinityDefaultsGateCacheLeaderByQueueTimeoutAndPrefixHit(
            long queueTimeoutMs, long hitTokens, int expectedCandidate) {
        config.getScheduler().setQueueTimeoutMs(queueTimeoutMs);
        config.getRouter().getRoles().getPrefill().getHotspotRelease().setEnabled(false);
        var candidates = candidates(new long[] {100, 110}, new long[] {0, hitTokens});
        assertEquals(expectedCandidate, rank(candidates));
    }

    @Test
    void nonBatchEqualTtftFavorsHigherCacheHit() {
        configureFocusedAffinity();
        PrefillCandidateSet candidates = candidates(new long[] {100L, 100L}, new long[] {0L, 500L});

        for (int attempt = 0; attempt < 3; attempt++) {
            assertEquals(
                    1,
                    rank(candidates));
        }
    }

    @Test
    void equalMaximumCacheHitPreservesBestOnlySelection() {
        configureFocusedAffinity();
        PrefillCandidateSet candidates =
                candidates(new long[] {100L, 105L, 1_000L}, new long[] {500L, 500L, 0L});

        int selectedIndex =
                rank(candidates);

        assertEquals(0, selectedIndex, "equal cache hit must preserve the minimum-TTFT baseline");
        verify(reporter)
                .reportCacheAffinityDecision(
                        RoleType.PREFILL,
                        "10.1.0." + (selectedIndex + 1) + ":8080",
                        "NO_CACHE_LEAD");
    }

    @Test
    void strictlyGreaterCacheHitOverridesTheBaselineCandidate() {
        configureFocusedAffinity();
        PrefillCandidateSet candidates =
                candidates(new long[] {100L, 105L, 1_000L}, new long[] {500L, 600L, 0L});

        int selectedIndex =
                rank(candidates);

        assertEquals(1, selectedIndex);
        verify(reporter)
                .reportCacheAffinityDecision(RoleType.PREFILL, "10.1.0.2:8080", "CACHE_LEADER");
    }

    @Test
    void cacheLeaderRemainsPreferredAcrossRepeatedSelections() {
        configureAffinity(600L, 5.0);

        try (SelectedRole selected = select()) {
            assertEquals("10.0.0.2", selected.serverStatus().getServerIp());
        }
        context.getRequest().setRequestId("20002");

        try (SelectedRole selected = select()) {
            assertEquals("10.0.0.2", selected.serverStatus().getServerIp());
        }
        verify(reporter, times(2))
                .reportCacheAffinityDecision(RoleType.PREFILL, "10.0.0.2:8080", "CACHE_LEADER");
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void unknownEngineTokenDemandDoesNotPreventCountBasedAdmission(boolean missingTokenDemand) {
        var endpoint = (PrefillEndpoint) registry.get(RoleType.PREFILL, "10.0.0.1:8080@0");
        var status = endpoint.getStatus();
        var response =
                StrategyTestSupport.response(
                        RoleType.PREFILL,
                        true,
                        1_000_000L,
                        1_000_000L,
                        status.appliedStatusCursor().statusVersion() + 1L);
        var task = new TaskInfo();
        task.setRequestId("1");
        task.setPhase(TaskPhase.RUNNING);
        task.setInputLength(missingTokenDemand ? 0L : 100L);
        response.setRunningQueryLen(1L);
        response.setRunningTaskInfo(Map.of("1", task));
        status.lock.lock();
        try {
            endpoint.applyPreparedStatus(
                            status, status.prepareNewStatus(status.freezeStatusResponse(response)))
                    .run();
        } finally {
            status.lock.unlock();
        }
        assertTrue(endpoint.captureRouteProjectionInputs().work().hasUnknownWork());

        context.getRequest().setRequestId("40001");
        var result = strategy.select(context, RoleType.PREFILL, null);
        assertEquals(PlacementResult.Status.SUCCESS, result.status());
        try (SelectedRole selected = result.value()) {
            assertEquals("10.0.0.1", selected.serverStatus().getServerIp());
        }
    }

    private PrefillState.RouteReservation occupyRouteSlot(PrefillEndpoint endpoint, String id) {
        BalanceContext occupiedContext = new BalanceContext(config);
        Request occupied = new Request();
        occupied.setRequestId(id);
        occupied.setSeqLen(100);
        occupiedContext.setRequest(occupied);
        occupiedContext.setSchedulingMetadata(
                SchedulingMetadata.explicit(50, System.currentTimeMillis() + 60_000L));
        ScheduledRequest incumbent =
                new ScheduledRequest(
                        occupiedContext,
                        new CompletableFuture<>(),
                        null,
                        null,
                        null,
                        endpoint,
                        null,
                        null,
                        System.currentTimeMillis());
        try (var pin = endpoint.tryPinGeneration()) {
            var reservation = endpoint.reserveUnqueuedRoute(pin, incumbent, 1L).reservation();
            assertNotNull(reservation);
            return reservation;
        }
    }

    private SelectedRole select() {
        PlacementResult<SelectedRole, PlacementKey> result =
                strategy.select(context, RoleType.PREFILL, null);
        assertEquals(PlacementResult.Status.SUCCESS, result.status());
        return result.value();
    }

    private void configureFocusedAffinity() {
        config.getRouter().getRoles().getPrefill().getHotspotRelease().setEnabled(false);
        RoutingConfig.CacheAffinityConfig affinity =
                new RoutingConfig.CacheAffinityConfig();
        affinity.setEnabled(true);
        affinity.setMaxExtraTtftMs(10L);
        affinity.setMinPrefixHitPercent(0.0);
        config.getRouter().getRoles().getPrefill().setCacheAffinity(affinity);
    }

    private PrefillCandidateSet candidates(long[] ttftMs, long[] hitTokens) {
        assertEquals(ttftMs.length, hitTokens.length);
        PrefillCandidateSet candidates = new PrefillCandidateSet();
        candidates.reset(ttftMs.length);
        for (int i = 0; i < ttftMs.length; i++) {
            String ip = "10.1.0." + (i + 1);
            PrefillEndpoint endpoint = mock(PrefillEndpoint.class);
            when(endpoint.getIp()).thenReturn(ip);
            WorkerStatus status = mock(WorkerStatus.class);
            when(status.getMetricIpPort()).thenReturn(ip + ":8080");
            when(endpoint.getStatus()).thenReturn(status);
            candidates.addCandidate(
                    ip + ":8080",
                    endpoint,
                    new RouteProjection.Candidate(
                            RouteProjection.Candidate.State.MODELED,
                            ttftMs[i],
                            ttftMs[i],
                            RouteProjection.Candidate.InitialHeadDisposition.NONE,
                            "",
                            null,
                            hitTokens[i],
                            hitTokens[i]),
                    i + 1L);
        }
        return candidates;
    }

    private void configureAffinity(long maxExtraTtftMs, double minPrefixHitPercent) {
        config.getRouter()
                .getRoles()
                .getPrefill()
                .getExecutionTimeEstimator()
                .setExpression("sum(computeTokens) + 2*sum(hitCacheTokens)");
        RoutingConfig.CacheAffinityConfig affinity = new RoutingConfig.CacheAffinityConfig();
        affinity.setEnabled(true);
        affinity.setMaxExtraTtftMs(maxExtraTtftMs);
        affinity.setMinPrefixHitPercent(minPrefixHitPercent);
        config.getRouter().getRoles().getPrefill().setCacheAffinity(affinity);

        publish("10.0.0.2", 8080);
        context.getRequest().setRequestId("20001");
        context.getRequest().setBlockCacheKeys(List.of(1L, 2L, 3L, 4L, 5L));
        context.getRequest().setCacheKeyBlockSize(100L);
        when(cache.findMatchingEngines(any()))
                .thenReturn(
                        new CacheMatchResult(
                                Map.of("10.0.0.2:8080", HostCacheMatch.local(5)),
                                CacheMatchSource.KVCM,
                                0L,
                                100L));
    }

    private void publish(String ip, int port) {
        WorkerStatus status =
                StrategyTestSupport.workerStatus(
                        RoleType.PREFILL, null, ip, port, port + 1, true, 1_000_000L, 1_000_000L);
        StrategyTestSupport.publishEndpoint(
                registry, RoleType.PREFILL, status.getLogicalIpPort(), status);
    }

@Test
    void forecastsRoundedToZeroFavorLessOutstandingWorkAmongEqualTtftAndCacheHits() {
        var formula = new FormulaPredictor("sum(computeTokens) / 20000000");
        long estimate = formula.estimateMs(53_880L, 0L);
        assertEquals(0L, estimate);
        config.getRouter().getRoles().getPrefill().setCacheAffinity(null);
        var candidates = new PrefillCandidateSet();
        candidates.reset(3);
        var prediction = new RouteProjection.Candidate(RouteProjection.Candidate.State.MODELED, estimate, estimate, RouteProjection.Candidate.InitialHeadDisposition.NONE, "", null, 0L, 0L);
        // The first worker has 50 accepted tokens, the second has a zero-token plan, and the third is idle.
        candidates.addCandidate("a", mock(PrefillEndpoint.class), prediction, null, 0,
                new PrefillTokenWorkload.Snapshot(50, 0, 0, 0, 1));
        candidates.addCandidate("b", mock(PrefillEndpoint.class), prediction, null, 0,
                new PrefillTokenWorkload.Snapshot(0, 0, 1, 0, 0));
        candidates.addCandidate("c", mock(PrefillEndpoint.class), prediction, null, 0,
                new PrefillTokenWorkload.Snapshot(0));

        var choice = ranking.select(candidates, RoleType.PREFILL, null, context);
        assertEquals(2, choice.index());
    }

@ParameterizedTest
    @CsvSource({"0,1", "11,0"})
    void queueSheddingCountsAcceptingEnginesIndependentlyOfFullDispatchSlots(
            int waiting, int expectedAccepting) {
        config.getDispatcher().setMaxInflightPerPrefillWorker(1);
        var balance = new RoutingConfig.TokenBalanceConfig();
        balance.setEngineQueueAdmissionThreshold(10L);
        config.getRouter().getRoles().getPrefill().setTokenBalance(balance);
        var source = WorkerStatus.createDiscovered(RoleType.PREFILL, "target", "10.0.0.2", 8080, 8081, "test");
        var response = StrategyTestSupport.response(RoleType.PREFILL, true, 1_000_000L, 1_000_000L, 1L);
        response.setRunningQueryLen(1);
        response.setWaitingQueryLen(waiting);
        StrategyTestSupport.publish(source, response);
        var endpoint = (PrefillEndpoint) StrategyTestSupport.publishEndpoint(
                registry, RoleType.PREFILL, "10.0.0.2:8080", source);

        assertFalse(endpoint.canAcceptRequest(), "the running request occupies the only dispatch slot");
        var snapshot = strategy.prefillPoolSnapshot(RoleType.PREFILL, "target");
        assertEquals(1, snapshot.workers());
        assertEquals(expectedAccepting, snapshot.accepting());
    }

    @Test
    void detailedForeignEngineWorkContributesToProjectedTtftAndAvoidsBlackHole() {
        publish("10.0.0.2", 8080);
        var first = (PrefillEndpoint) registry.get(RoleType.PREFILL, "10.0.0.1:8080@0");
        var response =
                StrategyTestSupport.response(
                        RoleType.PREFILL,
                        true,
                        1_000_000L,
                        1_000_000L,
                        first.getStatus().appliedStatusCursor().statusVersion() + 1L);
        var task = new TaskInfo();
        task.setRequestId("foreign-1");
        task.setPhase(TaskPhase.PENDING);
        task.setInputLength(5_000L);
        task.setPrefixLength(1_000L);
        response.setWaitingQueryLen(1L);
        response.setRunningTaskInfo(Map.of("foreign-1", task));
        applyStatus(first, response);

        try (SelectedRole selected = select()) {
            assertEquals("10.0.0.2", selected.serverStatus().getServerIp());
        }
        var decision = context.getRoutingTelemetry().routingDecisions().get(RoleType.PREFILL);
        assertNotNull(decision);
        var firstSnapshot =
                decision.candidates().stream()
                        .filter(c -> "10.0.0.1:8080@0".equals(c.endpoint()))
                        .findFirst()
                        .orElseThrow();
        var secondSnapshot =
                decision.candidates().stream()
                        .filter(c -> "10.0.0.2:8080@0".equals(c.endpoint()))
                        .findFirst()
                        .orElseThrow();
        assertEquals("MODELED", firstSnapshot.predictionState());
        assertEquals(5_000L, firstSnapshot.projectedTtftMs());
        assertEquals("MODELED", secondSnapshot.predictionState());
        assertEquals(1_000L, secondSnapshot.projectedTtftMs());
    }

    @Test
    void detailLessForeignEngineWorkIsIgnoredWhilePreservingLocalWork() {
        publish("10.0.0.2", 8080);
        var first = (PrefillEndpoint) registry.get(RoleType.PREFILL, "10.0.0.1:8080@0");
        var second = (PrefillEndpoint) registry.get(RoleType.PREFILL, "10.0.0.2:8080@0");

        var zeroLenTask = new TaskInfo();
        zeroLenTask.setRequestId("foreign-zero");
        zeroLenTask.setPhase(TaskPhase.PENDING);
        zeroLenTask.setInputLength(0L);
        var firstResponse =
                StrategyTestSupport.response(
                        RoleType.PREFILL,
                        true,
                        1_000_000L,
                        1_000_000L,
                        first.getStatus().appliedStatusCursor().statusVersion() + 1L);
        firstResponse.setWaitingQueryLen(1L);
        firstResponse.setRunningQueryLen(1L);
        firstResponse.setRunningTaskInfo(Map.of("foreign-zero", zeroLenTask));
        applyStatus(first, firstResponse);

        try (var secondWork = occupyRouteSlot(second, "local-2", 3_000L)) {
            context.getRequest().setRequestId("40101");
            try (SelectedRole selected = select()) {
                assertEquals("10.0.0.1", selected.serverStatus().getServerIp());
            }
            var firstSnapshot =
                    context.getRoutingTelemetry().routingDecisions().get(RoleType.PREFILL).candidates().stream()
                            .filter(c -> "10.0.0.1:8080@0".equals(c.endpoint()))
                            .findFirst()
                            .orElseThrow();
            assertEquals("MODELED", firstSnapshot.predictionState());
            assertEquals(1_000L, firstSnapshot.projectedTtftMs());
        }

        // Known committed work on first must be preserved even when detail-less unknown work exists.
        try (var firstWork = occupyRouteSlot(first, "local-1", 5_000L)) {
            context.getRequest().setRequestId("40102");
            try (SelectedRole selected = select()) {
                assertEquals("10.0.0.2", selected.serverStatus().getServerIp());
            }
            var firstSnapshot =
                    context.getRoutingTelemetry().routingDecisions().get(RoleType.PREFILL).candidates().stream()
                            .filter(c -> "10.0.0.1:8080@0".equals(c.endpoint()))
                            .findFirst()
                            .orElseThrow();
            assertEquals("MODELED", firstSnapshot.predictionState());
            assertEquals(6_000L, firstSnapshot.projectedTtftMs());
        }
    }

    @Test
    void unmodeledCandidateNeverBeatsModeledWorkerInRanking() {
        config.getRouter().getRoles().getPrefill().getHotspotRelease().setEnabled(false);
        config.getRouter().getRoles().getPrefill().getCacheAffinity().setEnabled(true);
        config.getRouter().getRoles().getPrefill().getCacheAffinity().setMaxExtraTtftMs(1_000L);
        config.getRouter().getRoles().getPrefill().getCacheAffinity().setMinPrefixHitPercent(0.0);

        for (long unmodeledCacheHit : new long[] {0L, 500L}) {
            PrefillCandidateSet set = new PrefillCandidateSet();
            set.reset(2);
            PrefillEndpoint unmodeledEp = mock(PrefillEndpoint.class);
            PrefillEndpoint modeledEp = mock(PrefillEndpoint.class);
            when(unmodeledEp.tokenWorkloadSnapshot()).thenReturn(new PrefillTokenWorkload.Snapshot(0L));
            when(modeledEp.tokenWorkloadSnapshot()).thenReturn(new PrefillTokenWorkload.Snapshot(0L));
            set.addCandidate(
                    "10.0.0.1:8080",
                    unmodeledEp,
                    new RouteProjection.Candidate(
                            RouteProjection.Candidate.State.UNMODELED_ENGINE_WORK,
                            RouteProjection.Candidate.UNKNOWN,
                            100L,
                            RouteProjection.Candidate.InitialHeadDisposition.NONE,
                            "ENGINE_WORK_UNOBSERVABLE",
                            null,
                            unmodeledCacheHit,
                            unmodeledCacheHit),
                    1L);
            set.addCandidate(
                    "10.0.0.2:8080",
                    modeledEp,
                    new RouteProjection.Candidate(
                            RouteProjection.Candidate.State.MODELED,
                            134L,
                            134L,
                            RouteProjection.Candidate.InitialHeadDisposition.NONE,
                            "",
                            null,
                            0L,
                            0L),
                    1L);

            assertEquals(1, ranking.select(set, RoleType.PREFILL, null, context).index());
        }
    }

    private void applyStatus(
            PrefillEndpoint endpoint, org.flexlb.dao.master.WorkerStatusResponse response) {
        WorkerStatus status = endpoint.getStatus();
        status.lock.lock();
        try {
            endpoint.applyPreparedStatus(
                            status, status.prepareNewStatus(status.freezeStatusResponse(response)))
                    .run();
        } finally {
            status.lock.unlock();
        }
    }

    private PrefillState.RouteReservation occupyRouteSlot(
            PrefillEndpoint endpoint, String id, long predictedMs) {
        BalanceContext occupiedContext = new BalanceContext(config);
        Request occupied = new Request();
        occupied.setRequestId(id);
        occupied.setSeqLen(100);
        occupiedContext.setRequest(occupied);
        occupiedContext.setSchedulingMetadata(
                SchedulingMetadata.explicit(50, System.currentTimeMillis() + 60_000L));
        ScheduledRequest incumbent =
                new ScheduledRequest(
                        occupiedContext,
                        new CompletableFuture<>(),
                        null,
                        null,
                        null,
                        endpoint,
                        null,
                        null,
                        System.currentTimeMillis());
        try (var pin = endpoint.tryPinGeneration()) {
            var reservation = endpoint.reserveUnqueuedRoute(pin, incumbent, predictedMs).reservation();
            assertNotNull(reservation);
            return reservation;
        }
    }

    private int rank(PrefillCandidateSet candidates) {
        var ranking = new PrefillCandidateRanking(reporter);
        var choice = ranking.select(candidates, RoleType.PREFILL, null, context);
        ranking.report(candidates, RoleType.PREFILL, null, choice.index(), choice.reason());
        return choice.index();
    }
}
