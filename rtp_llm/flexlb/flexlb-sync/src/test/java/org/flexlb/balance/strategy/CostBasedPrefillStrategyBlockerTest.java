package org.flexlb.balance.strategy;

import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.cache.domain.CacheMatchQuery;
import org.flexlb.cache.domain.CacheMatchResult;
import org.flexlb.cache.domain.CacheMatchSource;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.LocalGlobalCacheMatchingConfig;
import org.flexlb.consistency.MasterElectService;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.AdmissionRejectReason;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.master.CacheStatus;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.master.WorkerStatusResponse;
import org.flexlb.dao.route.RoleType;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.sync.status.WorkerDirectory;
import org.flexlb.testfixture.PriorityQueueFixture;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

/**
 * Regression contracts for Decode capacity projected through Prefill.
 */
class CostBasedPrefillStrategyBlockerTest {
    @Test
    void failureUsesOneScopedFleetAndAggregatesReasonsIndependentlyOfOrder() {
        for (RoleType role : List.of(RoleType.PREFILL, RoleType.PDFUSION)) {
            for (AdmissionRejectReason first : AdmissionRejectReason.values()) {
                for (AdmissionRejectReason second : AdmissionRejectReason.values()) {
                    var directory = mock(WorkerDirectory.class);
                    var cache = mock(CacheAwareService.class);
                    var strategy =
                            new CostBasedPrefillStrategy(
                                    directory, cache, mock(EngineHealthReporter.class));
                    var outside =
                            rejectedEndpoint(role, "other", AdmissionRejectReason.UNSPECIFIED);
                    var firstEndpoint = rejectedEndpoint(role, "target", first);
                    var secondEndpoint = rejectedEndpoint(role, "target", second);
                    when(directory.prefillRoutingSnapshot(role))
                            .thenReturn(
                                    List.of(
                                            new EndpointRegistry.PrefillRoutingEntry(
                                                    "first", firstEndpoint),
                                            new EndpointRegistry.PrefillRoutingEntry(
                                                    "outside", outside),
                                            new EndpointRegistry.PrefillRoutingEntry(
                                                    "second", secondEndpoint)));
                    var config = PriorityQueueFixture.create();
                    config.setDispatcher(DispatcherConfig.batch());
                    var context = new BalanceContext(config);
                    var request = new Request();
                    request.setRequestId("1");
                    request.setSeqLen(100L);
                    context.setRequest(request);
                    context.setSchedulingMetadata(SchedulingMetadata.explicit(50, Long.MAX_VALUE));

                    var result = strategy.select(context, role, "target");
                    var failure = result.failure();

                    // Missing provenance dominates; mixed known blockers are capacity, not
                    // arbitrary priority.
                    int expectedCode =
                            first == AdmissionRejectReason.UNSPECIFIED
                                            || second == AdmissionRejectReason.UNSPECIFIED
                                    ? 8432
                                    : first != second
                                                    || first
                                                            == AdmissionRejectReason
                                                                    .RESOURCE_EXHAUSTED
                                            ? 8431
                                            : 8430;
                    assertEquals(
                            expectedCode, failure.getCode(), role + " " + first + " " + second);
                    assertEquals(2, result.diagnostics().get("workers"));
                    verify(directory).prefillRoutingSnapshot(role);
                    verify(outside, never()).admissionRejectReason(anyInt());
                    verifyNoInteractions(cache);
                }
            }
        }
    }

    @Test
    void everyRegisteredEndpointMustProveTheSameBlocker() {
        assertNull(CostBasedPrefillStrategy.provenPoolWideBlocker(Map.of(RoleType.DECODE, 3), 4));
        assertNull(
                CostBasedPrefillStrategy.provenPoolWideBlocker(
                        Map.of(RoleType.DECODE, 2, RoleType.PREFILL, 2), 4));
        assertEquals(
                RoleType.DECODE,
                CostBasedPrefillStrategy.provenPoolWideBlocker(Map.of(RoleType.DECODE, 4), 4));
    }

    private static PrefillEndpoint rejectedEndpoint(
            RoleType role, String group, AdmissionRejectReason reason) {
        var endpoint = mock(PrefillEndpoint.class);
        var ledger = new PrefillTokenWorkload();
        when(endpoint.tokenWorkloadSnapshot()).thenAnswer(call -> ledger.snapshot());
        when(endpoint.tryPlanTokenWork(org.mockito.ArgumentMatchers.anyLong(), org.mockito.ArgumentMatchers.anyLong(), org.mockito.ArgumentMatchers.anyLong())).thenAnswer(call ->
                ledger.tryPlan(call.getArgument(0), call.getArgument(1), call.getArgument(2)) );
        when(endpoint.getStatus())
                .thenReturn(
                        WorkerStatus.createDiscovered(role, group, "worker", 8080, 8090, "test"));
        when(endpoint.admissionRejectReason(50)).thenReturn(reason);
        return endpoint;
    }

    @Test
    void demotedZkMasterDoesNotPassNullLeadershipEpochToLocalGlobalCache() {
        FlexlbConfig lgcConfig = new FlexlbConfig();
        lgcConfig.setCacheMatching(new LocalGlobalCacheMatchingConfig());

        WorkerStatus w1 = prefillWorkerWithBlockSize("10.0.0.1", 16L);
        PrefillEndpoint ep1 = mock(PrefillEndpoint.class);
        when(ep1.getStatus()).thenReturn(w1);
        EndpointRegistry.PrefillRoutingEntry entry =
                new EndpointRegistry.PrefillRoutingEntry(w1.routingAddress(), ep1);

        CacheAwareService cache = mock(CacheAwareService.class);
        when(cache.findMatchingEngines(any()))
                .thenReturn(CacheMatchResult.empty(CacheMatchSource.LOCAL_GLOBAL_CACHE));

        MasterElectService demoted = mock(MasterElectService.class);
        when(demoted.isNeedConsistency()).thenReturn(true);
        when(demoted.isMaster()).thenReturn(false);
        when(demoted.getLeadershipEpoch()).thenReturn(0L);

        CostBasedPrefillStrategy strategy =
                new CostBasedPrefillStrategy(
                        mock(WorkerDirectory.class), cache, mock(EngineHealthReporter.class));
        ReflectionTestUtils.setField(strategy, "masterElectService", demoted);

        BalanceContext ctx = new BalanceContext(lgcConfig);
        Request req = new Request();
        req.setRequestId("lgc-demoted");
        req.setSeqLen(256L);
        req.setBlockCacheKeys(List.of(1L, 2L));
        req.setCacheKeyBlockSize(16L);
        req.setBlockSize(16L);
        ctx.setRequest(req);

        ReflectionTestUtils.invokeMethod(
                strategy, "getCacheMatchResult", ctx, RoleType.PREFILL, "default", List.of(entry));

        ArgumentCaptor<CacheMatchQuery> query = ArgumentCaptor.forClass(CacheMatchQuery.class);
        verify(cache).findMatchingEngines(query.capture());
        assertNotNull(
                query.getValue().leadershipEpoch(),
                "Demoted ZK master must NOT pass null leadershipEpoch (which bypasses epoch fencing in TheoryCacheKeyHistory)");
    }

    private static WorkerStatus prefillWorkerWithBlockSize(String ip, long blockSize) {
        WorkerStatus status =
                WorkerStatus.createDiscovered(RoleType.PREFILL, "default", ip, 8080, 9090, "site");
        WorkerStatusResponse resp = new WorkerStatusResponse();
        resp.setRole(RoleType.PREFILL);
        resp.setAlive(true);
        resp.setStatusVersion(1L);
        resp.setLatestFinishedVersion(0L);
        resp.setTotalKvCacheTokens(65_536L);
        resp.setAvailableKvCacheTokens(65_536L);
        CacheStatus cs = new CacheStatus();
        cs.setBlockSize(blockSize);
        resp.setCacheStatus(cs);
        resp.setRunningTaskInfo(Map.of());
        resp.setFinishedTaskInfo(Map.of());
        status.lock.lock();
        try {
            var obs = status.freezeStatusResponse(resp);
            status.publishPreparedStatus(status.prepareNewStatus(obs));
            status.recordSuccessfulPoll(true);
            status.recordStatusApplied(System.nanoTime() / 1_000L);
        } finally {
            status.lock.unlock();
        }
        return status;
    }
}
