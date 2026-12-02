package org.flexlb.dispatcher;

import com.alibaba.fastjson2.JSONArray;
import com.alibaba.fastjson2.JSONObject;
import org.flexlb.balance.strategy.BackendCandidateProvider;
import org.flexlb.consistency.LBStatusConsistencyService;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpHeaders;
import reactor.core.publisher.Mono;
import reactor.test.StepVerifier;

import java.time.Duration;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

/** Exercises the assignment lifetime around the real fanout pipeline. */
class AdaptiveFanoutTest {
    @Test
    void arpcOnlyBackendCannotCreateAPhantomRawAssignment() {
        Fixture f = new Fixture();
        var target = org.flexlb.dao.loadbalance.BatchScheduleTarget.of(
                new org.flexlb.dao.master.WorkerHost("10.0.0.1", 8000),
                org.flexlb.dao.route.RoleType.PDFUSION, org.flexlb.enums.EngineType.EMBEDDING);
        when(f.backends.snapshot()).thenReturn(List.of(new BackendCandidateProvider.Candidate("be", 1, target)));
        assertThrows(DispatchTargetUnavailableException.class, () -> f.allocator.acquire(true));
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));
        f.close();
    }

    @Test
    void emptyPoolFailsBeforeAnyOutboundRequestOrAssignment() {
        Fixture f = new Fixture();
        f.pool.update(List.of());
        StepVerifier.create(f.call()).expectError(DispatchTargetUnavailableException.class).verify(Duration.ofSeconds(5));
        verifyNoInteractions(f.client);
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));
        f.close();
    }

    @Test
    void backendAssignmentIsWrittenToNestedConfigAndBothCountersAreReleased() {
        Fixture f = new Fixture();
        f.cfg.setPreAssignBe(true);
        var target = org.flexlb.dao.loadbalance.BatchScheduleTarget.of(
                new org.flexlb.dao.master.WorkerHost("10.0.0.1", 8000),
                org.flexlb.dao.route.RoleType.PDFUSION, org.flexlb.enums.EngineType.LLM);
        when(f.backends.snapshot()).thenReturn(List.of(new BackendCandidateProvider.Candidate("PDFUSION:10.0.0.1:8000", 1, target)));
        when(f.client.postBytes(anyString(), anyString(), any(), any(), any(), any())).thenAnswer(call -> {
            assertEquals(2, DispatcherTestSupport.activeTotal(f.tracker));
            JSONObject body = BatchBodyParser.parseObject(call.getArgument(2));
            JSONObject address = body.getJSONObject("generate_config").getJSONArray("role_addrs").getJSONObject(0);
            assertEquals("10.0.0.1", address.getString("ip"));
            assertEquals(8001, address.getIntValue("grpc_port"));
            return Mono.error(new AggregateResponseTooLargeException(1));
        });
        var batch = new BatchChunkAssembler(JSONObject.of("prompt_batch", JSONArray.of("a")),
                BatchEndpointSpec.ROOT, SubBatchSpec.parse("size:1"));
        StepVerifier.create(f.fanout().dispatchAdaptive("/batch_infer", batch, BatchEndpointSpec.ROOT,
                        new HttpHeaders(), "", f.allocator, true))
                .expectError(AggregateResponseTooLargeException.class).verify(Duration.ofSeconds(5));
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));
        f.close();
    }

    @Test
    void consistencyEnabledMidFanoutStopsLaterBackendAssignments() {
        Fixture f = new Fixture();
        f.cfg.setMaxAggregateResponseBytes(FeClient.MAX_RESPONSE_BYTES);
        when(f.client.postBytes(anyString(), anyString(), any(), any(), any(), any())).thenAnswer(call -> {
            when(f.consistency.isNeedConsistency()).thenReturn(true);
            return Mono.just("{\"response_batch\":[\"first\"]}".getBytes());
        });
        var target = org.flexlb.dao.loadbalance.BatchScheduleTarget.of(
                new org.flexlb.dao.master.WorkerHost("10.0.0.1", 8000),
                org.flexlb.dao.route.RoleType.PDFUSION, org.flexlb.enums.EngineType.LLM);
        when(f.backends.snapshot()).thenReturn(List.of(new BackendCandidateProvider.Candidate("be", 1, target)));
        var batch = new BatchChunkAssembler(JSONObject.of("prompt_batch", JSONArray.of("a", "b")),
                BatchEndpointSpec.ROOT, SubBatchSpec.parse("size:1"));
        var results = f.fanout().dispatchAdaptive("/batch_infer", batch, BatchEndpointSpec.ROOT,
                new HttpHeaders(), "", f.allocator, true).block(Duration.ofSeconds(5));
        assertEquals(JSONArray.of("first", null), ResponseMerger.merge(results, BatchEndpointSpec.ROOT,
                new JSONObject()).body().getJSONArray("response_batch"));
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));
        f.close();
    }

    @Test
    void assignmentIsLazyAndCancelledOrFailedCallsReleaseIt() throws Exception {
        Fixture f = new Fixture();
        CountDownLatch sent = new CountDownLatch(1);
        when(f.client.postBytes(anyString(), anyString(), any(), any(), any(), any()))
                .thenAnswer(call -> Mono.defer(() -> { sent.countDown(); return Mono.never(); }));
        Mono<List<SubBatchResult>> call = f.call();
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));
        var subscription = call.subscribe();
        assertTrue(sent.await(5, TimeUnit.SECONDS));
        assertEquals(1, DispatcherTestSupport.activeTotal(f.tracker));
        subscription.dispose();
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));

        when(f.client.postBytes(anyString(), anyString(), any(), any(), any(), any()))
                .thenReturn(Mono.error(new java.util.concurrent.TimeoutException()));
        assertFalse(f.call().block(Duration.ofSeconds(5)).getFirst().success());
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));
        f.close();
    }

    @Test
    void successfulAndMalformedResponsesReleaseBeforePublishingResult() {
        Fixture f = new Fixture();
        for (String response : List.of("{\"response_batch\":[\"ok\"]}", "{\"response_batch\":[]}")) {
            when(f.client.postBytes(anyString(), anyString(), any(), any(), any(), any()))
                    .thenReturn(Mono.just(response.getBytes(java.nio.charset.StandardCharsets.UTF_8)));
            f.call().doOnNext(result -> assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker))).block(Duration.ofSeconds(5));
        }
        f.close();
    }

    @Test
    void requestBudgetFailureReleasesAssignmentWithoutSending() {
        Fixture f = new Fixture();
        f.cfg.setMaxAggregateRequestBytes(1);
        StepVerifier.create(f.call()).expectError(AggregateRequestTooLargeException.class).verify(Duration.ofSeconds(5));
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));
        verifyNoInteractions(f.client);
        f.close();
    }

    @Test
    void concurrentLimitDoesNotCountQueuedChunksAndResubscriptionDoesNotReuseLease() throws Exception {
        Fixture f = new Fixture();
        f.cfg.setMaxAggregateResponseBytes(FeClient.MAX_RESPONSE_BYTES); // One actual in-flight slot.
        CountDownLatch sent = new CountDownLatch(1);
        AtomicInteger sends = new AtomicInteger();
        when(f.client.postBytes(anyString(), anyString(), any(), any(), any(), any()))
                .thenAnswer(call -> Mono.defer(() -> { sends.incrementAndGet(); sent.countDown(); return Mono.never(); }));
        JSONObject body = JSONObject.of("prompt_batch", JSONArray.of("a", "b", "c"));
        var batch = new BatchChunkAssembler(body, BatchEndpointSpec.ROOT, SubBatchSpec.parse("size:1"));
        Mono<List<SubBatchResult>> call = f.fanout().dispatchAdaptive("/batch_infer", batch,
                BatchEndpointSpec.ROOT, new HttpHeaders(), "", f.allocator, false);
        var subscription = call.subscribe();
        assertTrue(sent.await(5, TimeUnit.SECONDS));
        assertEquals(1, sends.get());
        assertEquals(1, DispatcherTestSupport.activeTotal(f.tracker));
        subscription.dispose();
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));
        when(f.client.postBytes(anyString(), anyString(), any(), any(), any(), any()))
                .thenReturn(Mono.just("{\"response_batch\":[\"ok\"]}".getBytes()));
        assertEquals(3, call.block(Duration.ofSeconds(5)).size());
        assertEquals(0, DispatcherTestSupport.activeTotal(f.tracker));
        f.close();
    }

    @Test
    void preassignmentWithConsistencyFailsAtStartupButFeOnlyRemainsAllowed() {
        Fixture f = new Fixture();
        when(f.consistency.isNeedConsistency()).thenReturn(true);
        f.cfg.setPreAssignBe(true);
        assertThrows(IllegalArgumentException.class, f.allocator::validateConfiguration);
        f.cfg.setPreAssignBe(false);
        assertDoesNotThrow(f.allocator::validateConfiguration);
        f.close();
    }

    private static final class Fixture {
        final DispatchConfig cfg = new DispatchConfig();
        final FeClient client = mock(FeClient.class);
        final DispatchLoadTracker tracker = new DispatchLoadTracker();
        final LBStatusConsistencyService consistency = mock(LBStatusConsistencyService.class);
        final BackendCandidateProvider backends = mock(BackendCandidateProvider.class);
        final FePool pool;
        final DispatchTargetAllocator allocator;

        Fixture() {
            cfg.setDiscoveryFailureGraceMs(0);
            cfg.setPreAssignBe(false);
            cfg.setFeAllocation(DispatchConfig.FeAllocation.LOCAL);
            cfg.setTargetSelection(DispatchConfig.TargetSelection.LEAST_ACTIVE);
            pool = DispatcherTestSupport.fePool(List.of("http://localhost:12345"), cfg);
            allocator = new DispatchTargetAllocator(pool, backends, tracker, cfg, consistency);
        }

        FanoutService fanout() { return new FanoutService(client, DispatcherTestSupport.noopMetrics(), cfg); }

        Mono<List<SubBatchResult>> call() {
            var batch = new BatchChunkAssembler(JSONObject.of("prompt_batch", JSONArray.of("a")),
                    BatchEndpointSpec.ROOT, SubBatchSpec.parse("size:1"));
            return fanout().dispatchAdaptive("/batch_infer", batch, BatchEndpointSpec.ROOT,
                    new HttpHeaders(), "", allocator, false);
        }

        void close() { pool.close(); }
    }
}
