package org.flexlb.balance.endpoint;

import org.flexlb.balance.delivery.DeliveryStrategy;
import org.flexlb.balance.scheduler.ScheduledRequest;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.master.WorkerStatusResponse;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.EngineRpcService;
import org.flexlb.service.grpc.EngineGrpcService;
import org.flexlb.service.monitor.BatchSchedulerReporter;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.sync.runner.GrpcWorkerStatusRunner;
import org.flexlb.sync.status.WorkerDirectory;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.AdditionalAnswers.delegatesTo;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.timeout;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.junit.jupiter.api.Assertions.assertNull;

import java.util.concurrent.Semaphore;

import java.util.concurrent.LinkedBlockingQueue;

import java.util.Map;

import org.flexlb.dao.master.TaskInfo;


import org.flexlb.enums.TaskPhase;

import org.flexlb.balance.scheduler.RequestSlot.DeliveryClaim;

import org.flexlb.balance.scheduler.PrefillQueueFlow;

import org.flexlb.balance.delivery.DeliveryResult;
import org.flexlb.testfixture.BatchSchedulingFixture;


/**
 * The configured limit, real worker publication lock and canonical request ledger together.
 */
class WorkerBatcherRequestCapacityTest {
    @ParameterizedTest
    @CsvSource({"1,1", "8,2"})
    void batchFallbackPreparesClientRouteAndCanBeCancelled(int tokens, int beams) {
        FlexlbConfig config = productionConfig();
        try (Fixture fixture = fixture(config)) {
            Request request = new Request();
            request.setRequestId("fallback");
            request.setSeqLen(10L);
            request.setMaxNewTokens(tokens);
            request.setNumBeams(beams);
            BalanceContext context = new BalanceContext(config);
            context.setRequest(request);
            context.setSchedulingMetadata(SchedulingMetadata.explicit(50, Long.MAX_VALUE));
            context.setGenerateInputPb(
                    org.flexlb.engine.grpc.EngineRpcService.GenerateInputPB.newBuilder()
                            .setGenerateConfig(
                                    org.flexlb.engine.grpc.EngineRpcService.GenerateConfigPB
                                            .newBuilder()
                                            .setCanUsePdSeparation(true)
                                            .setMaxNewTokens(tokens)
                                            .setNumBeams(beams))
                            .build()
                            .toByteString());
            ScheduledRequest item =
                    new ScheduledRequest(
                            context,
                            new CompletableFuture<Response>(),
                            null,
                            null,
                            null,
                            fixture.endpoint,
                            null,
                            null,
                            System.currentTimeMillis());
            assertTrue(EndpointTestSupport.offer(fixture.endpoint, item));
            var strategy =
                    new org.flexlb.balance.scheduler.BatchDeliveryStrategy(
                            () -> {
                                throw new AssertionError("fallback must not submit a batch");
                            },
                            () -> 99L,
                            fixture.runtime.requests(),
                            mock(org.flexlb.balance.delivery.DeliveryMetrics.class));
            try (var transaction =
                    strategy.prepare(
                            List.of(item),
                            new org.flexlb.balance.prediction.FormulaPredictor("10"),
                            java.util.OptionalLong.empty())) {
                assertEquals(List.of(item), transaction.items());
            }
            assertTrue(fixture.endpoint.removeQueued(item, "cancel fallback"));
            assertEquals(0L, fixture.endpoint.observedRequestCount());
        }
    }

    @Test
    void nonBatchQueueAndExecutionCapacityAreIndependent() {
        FlexlbConfig config = productionConfig();
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        config.getDispatcher().setMaxInflightPerPrefillWorker(1);
        try (Fixture fixture = fixture(config)) {
            var endpoint = fixture.endpoint;
            var first = item(config, endpoint, 1L);
            var second = item(config, endpoint, 2L);
            assertTrue(EndpointTestSupport.offer(endpoint, first));
            assertTrue(EndpointTestSupport.offer(endpoint, second));
            assertEquals(2, endpoint.captureQueueSnapshot().items().size());

            try (var delivery = endpoint.tryBeginRouteCommitAdmission().reservation()) {
                var firstAdmission = delivery.reserve(first, 1L);
                assertEquals(PrefillState.CapacityStatus.ACQUIRED, firstAdmission.status());
                try (var reservation = firstAdmission.reservation()) {
                    assertEquals(
                            PrefillState.CapacityStatus.CAPACITY_FULL,
                            delivery.reserve(second, 1L).status());
                }
                var secondAdmission = delivery.reserve(second, 1L);
                assertEquals(PrefillState.CapacityStatus.ACQUIRED, secondAdmission.status());
                secondAdmission.reservation().close();
            }
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    @Timeout(10)
    void staleRouteDeliveryWaitsForStatusRecoveryOrEndpointRetirement(boolean retires)
            throws InterruptedException {
        FlexlbConfig config = productionConfig();
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        config.getDispatcher().setMaxInflightPerPrefillWorker(1);
        try (Fixture fixture = fixture(config)) {
            var endpoint = fixture.endpoint;
            WorkerStatus status = endpoint.getStatus();
            long freshnessUs = TimeUnit.SECONDS.toMicros(60);
            status.configureStatusFreshness(freshnessUs);
            recordStatusApplied(status, System.nanoTime() / 1000);
            ScheduledRequest queued = item(config, endpoint, 1L);
            DeliveryStrategy live = EndpointTestSupport.liveRouteStrategy(fixture.runtime);
            CountDownLatch preparing = new CountDownLatch(1);
            CountDownLatch resume = new CountDownLatch(1);
            doAnswer(
                            invocation -> {
                                preparing.countDown();
                                assertTrue(resume.await(5, TimeUnit.SECONDS));
                                return live.prepare(
                                        invocation.getArgument(0),
                                        invocation.getArgument(1),
                                        invocation.getArgument(2));
                            })
                    .when(fixture.delivery)
                    .prepare(anyList(), any(), any());
            try {
                assertTrue(EndpointTestSupport.offer(endpoint, queued));
                assertTrue(preparing.await(5, TimeUnit.SECONDS));
                recordStatusApplied(status, System.nanoTime() / 1000 - freshnessUs - 1L);
                assertTrue(endpoint.canAcceptRequest(), "execution capacity alone is available");
            } finally {
                resume.countDown();
            }

            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
            while (endpoint.captureRouteProjectionInputs().queue().admissionBlock() == null
                    && System.nanoTime() < deadline) {
                Thread.sleep(1);
            }
            assertFalse(endpoint.routeAdmissionAvailability().isAvailable());
            assertNotNull(endpoint.captureRouteProjectionInputs().queue().admissionBlock());
            assertEquals(List.of(queued), endpoint.captureQueueSnapshot().items());

            if (retires) {
                endpoint.close();
                endpoint.awaitRetirement();
                assertTrue(endpoint.captureQueueSnapshot().items().isEmpty());
                assertEquals(List.of(queued), fixture.runtime.offerFailures());
            } else {
                pollCurrentStatus(endpoint);
                assertTrue(endpoint.hasFreshSchedulingStatus());
                verify(fixture.runtime.requests(), timeout(2000))
                        .publishRoute(any(), any(), anyLong());
                assertTrue(fixture.runtime.prefillRetirements().isEmpty());
            }
        }
    }

    @Test
    @Timeout(10)
    void configuredBatchGroupSizeIsIndependentOfConcurrentBatchLimit() throws Exception {
        FlexlbConfig config = productionConfig();
        var decision = config.getScheduler().getDecision();
        decision.setMaxRequests(2);
        decision.setMaxCollectionWaitMs(60_000L);
        config.getDispatcher().setMaxInflightPerPrefillWorker(1);
        try (Fixture fixture = fixture(config)) {
            CountDownLatch prepared = new CountDownLatch(1);
            AtomicInteger groupSize = new AtomicInteger();
            doAnswer(
                            invocation -> {
                                List<ScheduledRequest> items = invocation.getArgument(0);
                                groupSize.set(items.size());
                                prepared.countDown();
                                return fixture.parked.prepare(
                                        items,
                                        invocation.getArgument(1),
                                        invocation.getArgument(2));
                            })
                    .when(fixture.delivery)
                    .prepare(anyList(), any(), any());
            assertEquals(
                    2,
                    fixture.endpoint
                            .captureRouteProjectionInputs()
                            .queue()
                            .constraints()
                            .maxRequests());
            assertTrue(
                    EndpointTestSupport.offer(
                            fixture.endpoint, item(config, fixture.endpoint, 1L)));
            assertFalse(prepared.await(100L, TimeUnit.MILLISECONDS));
            assertTrue(
                    EndpointTestSupport.offer(
                            fixture.endpoint, item(config, fixture.endpoint, 2L)));
            assertTrue(prepared.await(5L, TimeUnit.SECONDS));
            assertEquals(
                    2, groupSize.get(), "concurrent batch limit must not change each group's size");
        }
    }

    @Test
    void defaultBatchLimitReopensAfterAReservationIsReleased() {
        int expectedLimit = 128;
        FlexlbConfig config = productionConfig();
        try (Fixture fixture = fixture(config)) {
            var items = new ArrayList<ScheduledRequest>();
            var reservations = new ArrayList<PrefillState.BatchReservation>();
            try {
                for (long id = 1L; id <= expectedLimit + 1; id++) {
                    ScheduledRequest queued = item(config, fixture.endpoint, id);
                    items.add(queued);
                    assertEquals(expectedLimit, queued.maxInflightBatchesPerPrefillWorker());
                    assertTrue(
                            EndpointTestSupport.offer(fixture.endpoint, queued),
                            "BATCH does not impose an additional request-count limit on the waiting queue");
                }
                for (int index = 0; index < expectedLimit; index++) {
                    var result =
                            fixture.endpoint.reserveBatch(
                                    items.get(index),
                                    100L + index,
                                    items.get(index).maxInflightBatchesPerPrefillWorker());
                    assertEquals(PrefillState.CapacityStatus.ACQUIRED, result.status());
                    reservations.add(result.reservation());
                }
                assertEquals(
                        PrefillState.CapacityStatus.CAPACITY_FULL,
                        fixture.endpoint.reserveBatch(items.getLast(), 100L + expectedLimit, expectedLimit).status());
                reservations.removeFirst().close();
                var replacement = fixture.endpoint.reserveBatch(items.getLast(), 100L + expectedLimit, expectedLimit);
                assertEquals(PrefillState.CapacityStatus.ACQUIRED, replacement.status());
                reservations.add(replacement.reservation());
            } finally {
                reservations.forEach(PrefillState.BatchReservation::close);
            }
        }
    }

    private static void recordStatusApplied(WorkerStatus status, long receivedUs) {
        status.lock.lock();
        try {
            status.recordStatusApplied(receivedUs);
        } finally {
            status.lock.unlock();
        }
    }

    private static FlexlbConfig productionConfig() {
        FlexlbConfig config = BatchSchedulingFixture.create();
        config.getRequestLifecycle().getRequest().setTimeoutMs(60_000L);
        config.getRequestLifecycle().getDecision().setLifetime(2.0);
        return config;
    }

    private static ScheduledRequest item(
            FlexlbConfig config, PrefillEndpoint endpoint, long requestId) {
        return item(config, endpoint, requestId, 50);
    }

    private static ScheduledRequest item(
            FlexlbConfig config, PrefillEndpoint endpoint, long requestId, int priority) {
        Request request = new Request();
        request.setRequestId(Long.toString(requestId));
        request.setSeqLen(100L);
        BalanceContext context = new BalanceContext(config);
        context.setRequest(request);
        context.setSchedulingMetadata(SchedulingMetadata.explicit(priority, Long.MAX_VALUE));
        return new ScheduledRequest(
                context,
                new CompletableFuture<Response>(),
                null,
                null,
                null,
                endpoint,
                null,
                null,
                System.currentTimeMillis());
    }

    private static void pollCurrentStatus(PrefillEndpoint endpoint) {
        WorkerStatus status = endpoint.getStatus();
        String address = status.getLogicalIpPort();
        RoleType role = status.getRole();
        EndpointRegistry registry = mock(EndpointRegistry.class);
        when(registry.get(role, address, status)).thenReturn(endpoint);
        WorkerDirectory directory = new WorkerDirectory(registry, Runnable::run);
        directory.currentOrDiscover(role, address, () -> status);
        var response =
                EngineRpcService.WorkerStatusPB.newBuilder()
                        .setRole(role.getCode())
                        .setRoleType(EngineRpcService.RoleTypePB.ROLE_TYPE_PREFILL)
                        .setStatusVersion(status.appliedStatusCursor().statusVersion())
                        .setAlive(true)
                        .build();
        EngineGrpcService grpc = mock(EngineGrpcService.class);
        when(grpc.getWorkerStatusAsync(anyString(), anyInt(), anyLong(), anyLong(), any()))
                .thenReturn(CompletableFuture.completedFuture(response));
        new GrpcWorkerStatusRunner(
                        "test-model",
                        address,
                        status.getSite(),
                        role,
                        null,
                        status,
                        status.tryBeginStatusPoll(),
                        directory,
                        mock(EngineHealthReporter.class),
                        grpc,
                        5_000L,
                        mock(CacheAwareService.class),
                        Runnable::run)
                .run();
    }

    private static Fixture fixture(FlexlbConfig config) {return fixture(config, EndpointTestSupport.requestRuntime()); }
    private static Fixture fixture(FlexlbConfig config, EndpointTestSupport.TestRequestRuntime runtime) {
        WorkerStatus status =
                WorkerStatus.createDiscovered(
                        RoleType.PREFILL, "test", "127.0.0.1", 8080, 9090, "test");
        WorkerStatusResponse response = new WorkerStatusResponse();
        response.setRole(RoleType.PREFILL);
        response.setAlive(true);
        response.setStatusVersion(1L);
        EndpointTestSupport.publishStatus(status, response);

        DeliveryStrategy parked = EndpointTestSupport.routeStrategy(runtime);
        DeliveryStrategy delivery = mock(DeliveryStrategy.class, delegatesTo(parked));
        PrefillEndpoint endpoint =
                new PrefillEndpoint(
                        status,
                        config,
                        delivery,
                        runtime.events(),
                        mock(BatchSchedulerReporter.class));
        endpoint.startGeneration();
        return new Fixture(endpoint, delivery, parked, runtime);
    }

    /**
     * Owns resources used to exercise worker batcher request-capacity limits.
     */
    private record Fixture(
            PrefillEndpoint endpoint,
            DeliveryStrategy delivery,
            DeliveryStrategy parked,
            EndpointTestSupport.TestRequestRuntime runtime)
            implements AutoCloseable {
        public void close() {
            endpoint.close();
            endpoint.awaitRetirement();
        }
    }

@Test
    void batchReservationCountsEachMemberAgainstWaitingHeadroom() {
        FlexlbConfig config = productionConfig();
        config.getDispatcher().setMaxWaitingSizePrefillWorker(2);
        try (Fixture fixture = fixture(config)) {
            PrefillEndpoint endpoint = fixture.endpoint;
            WorkerStatusResponse report = new WorkerStatusResponse();
            report.setWaitingQueryLen(3);
            EndpointTestSupport.applyStatus(endpoint, report).run();
            ScheduledRequest request = item(config, endpoint, 1);
            assertTrue(EndpointTestSupport.offer(endpoint, request));
            assertFalse(endpoint.batchAdmissionAvailability(2).isAvailable());
            assertEquals(PrefillState.CapacityStatus.CAPACITY_FULL, endpoint.reserveBatch(request, 1, 2).status());
            report.setWaitingQueryLen(0);
            report.setRunningQueryLen(30);
            EndpointTestSupport.applyHeartbeat(endpoint, report);
            assertTrue(endpoint.batchAdmissionAvailability(2).isAvailable());
            var result = endpoint.reserveBatch(request, 1, 2);
            assertEquals(PrefillState.CapacityStatus.ACQUIRED, result.status());
            try (var batch = result.reservation()) {
                assertTrue(batch.tryReserveAdditionalWaitingSlot());
                assertFalse(batch.tryReserveAdditionalWaitingSlot());
                assertFalse(endpoint.batchAdmissionAvailability(2).isAvailable());
            }
            assertTrue(endpoint.batchAdmissionAvailability(2).isAvailable());
        }
    }

@ParameterizedTest
    @CsvSource({"false", "true"})
    @Timeout(10)
    void workerAcknowledgementsReopenOnlyTheAvailableWaitingSlots(boolean sameVersion) throws Exception {
        FlexlbConfig config = productionConfig();
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        config.getDispatcher().setMaxInflightPerPrefillWorker(128);
        config.getDispatcher().setMaxWaitingSizePrefillWorker(2);
        config.getScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        Semaphore delivered = new Semaphore(0);
        var runtime = new EndpointTestSupport.TestRequestRuntime() {
            @Override
            void onCompleted(DeliveryClaim claim, DeliveryResult result) {
                delivered.release();
            }
        };
        try (Fixture fixture = fixture(config, runtime)) {
            PrefillEndpoint endpoint = fixture.endpoint;
            DeliveryStrategy live = EndpointTestSupport.liveRouteStrategy(runtime);
            doAnswer(call -> live.prepare(call.getArgument(0), call.getArgument(1), call.getArgument(2)))
                    .when(fixture.delivery).prepare(anyList(), any(), any());
            WorkerStatusResponse report = new WorkerStatusResponse();
            report.setRunningQueryLen(80);
            EndpointTestSupport.applyStatus(endpoint, report).run();
            for (int id = 1; id <= 5; id++) {
                assertTrue(EndpointTestSupport.offer(endpoint, item(config, endpoint, id)));
            }
            assertTrue(delivered.tryAcquire(2, 2, TimeUnit.SECONDS));
            assertFalse(endpoint.routeAdmissionAvailability().isAvailable());
            assertEquals(3, endpoint.queuedRequestCount());

            TaskInfo first = new TaskInfo();
            first.setRequestId("1");
            first.setPhase(TaskPhase.RECEIVED);
            report.setWaitingQueryLen(1);
            report.setRunningTaskInfo(Map.of("1", first));
            EndpointTestSupport.applyStatus(endpoint, report).run();
            EndpointTestSupport.applyHeartbeat(endpoint, report);
            assertFalse(endpoint.routeAdmissionAvailability().isAvailable(), "one waiting plus one unobserved");
            TaskInfo second = new TaskInfo();
            second.setRequestId("2");
            second.setPhase(TaskPhase.RUNNING);
            report.setRunningTaskInfo(Map.of("1", first, "2", second));
            EndpointTestSupport.applyHeartbeat(endpoint, report);
            assertTrue(delivered.tryAcquire(2, TimeUnit.SECONDS), "a waiting request already reported by ID counts only once");
            assertEquals(2, endpoint.queuedRequestCount());
            first.setPhase(TaskPhase.RUNNING);
            report.setWaitingQueryLen(0);
            report.setRunningQueryLen(81);
            if (sameVersion) {
                EndpointTestSupport.applyHeartbeat(endpoint, report);
            } else {
                EndpointTestSupport.applyStatus(endpoint, report).run();
            }
            assertTrue(delivered.tryAcquire(2, TimeUnit.SECONDS), "the running transition wakes delivery");
            assertEquals(1, endpoint.queuedRequestCount());
            EndpointTestSupport.applyHeartbeat(endpoint, report);
            assertFalse(endpoint.routeAdmissionAvailability().isAvailable(), "duplicate observation grants no extra slot");
        }
    }

@ParameterizedTest
    @CsvSource({"false", "true"})
    @Timeout(10)
    void waitingAndInflightIndependentlyParkAndResumeDelivery(boolean sameVersion) throws Exception {
        FlexlbConfig config = productionConfig();
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        config.getDispatcher().setMaxInflightPerPrefillWorker(3);
        config.getDispatcher().setMaxWaitingSizePrefillWorker(2);
        config.getScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        Semaphore delivered = new Semaphore(0);
        var runtime = new EndpointTestSupport.TestRequestRuntime() {
            @Override
            void onCompleted(DeliveryClaim claim, DeliveryResult result) {
                delivered.release();
            }
        };
        try (Fixture fixture = fixture(config, runtime)) {
            PrefillEndpoint endpoint = fixture.endpoint;
            CountDownLatch parked = new CountDownLatch(1);
            DeliveryStrategy live = EndpointTestSupport.liveRouteStrategy(runtime);
            doAnswer(invocation -> {
                var transaction = live.prepare(invocation.getArgument(0), invocation.getArgument(1), invocation.getArgument(2));
                if (transaction.blockedItem() != null) {
                    parked.countDown();
                }
                return transaction;
            }).when(fixture.delivery).prepare(anyList(), any(), any());
            WorkerStatusResponse report = new WorkerStatusResponse();
            report.setWaitingQueryLen(2);
            EndpointTestSupport.applyStatus(endpoint, report).run();
            ScheduledRequest first = item(config, endpoint, 1);
            assertTrue(EndpointTestSupport.offer(endpoint, first));
            assertTrue(EndpointTestSupport.offer(endpoint, item(config, endpoint, 2)));
            assertTrue(parked.await(2, TimeUnit.SECONDS));
            assertFalse(endpoint.routeAdmissionAvailability().isAvailable());
            assertEquals(2, endpoint.queuedRequestCount(), "the waiting limit still allows placement");
            assertEquals(0, delivered.availablePermits());
            var queued = endpoint.queueMetricsSnapshot();
            assertEquals(2, queued.waitingRequests());
            assertEquals(List.of(new PrefillQueueFlow.Entry(PrefillQueueFlow.Event.ENQUEUE, 2, 200)),
                    queued.flow().entries());

            // Two Engine-only streams still occupy inflight slots. One has started running, reopening one waiting slot.
            report.setRunningQueryLen(1);
            report.setWaitingQueryLen(1);
            if (sameVersion) {
                EndpointTestSupport.applyHeartbeat(endpoint, report);
            } else {
                EndpointTestSupport.applyStatus(endpoint, report).run();
            }
            assertTrue(delivered.tryAcquire(2, TimeUnit.SECONDS), "a status update alone must wake delivery");
            assertFalse(endpoint.routeAdmissionAvailability().isAvailable(), "inflight is now full");
            var afterDispatch = endpoint.queueMetricsSnapshot();
            assertEquals(1, afterDispatch.waitingRequests());
            assertEquals(List.of(new PrefillQueueFlow.Entry(PrefillQueueFlow.Event.DISPATCH_COMMITTED, 1, 100)),
                    afterDispatch.flow().entries());
            assertTrue(endpoint.releaseCommittedItem(first));
            assertTrue(delivered.tryAcquire(2, TimeUnit.SECONDS), "inflight release must wake the remaining request");
            assertEquals(0, endpoint.queuedRequestCount());
        }
    }

@ParameterizedTest
    @CsvSource({"true", "false"})
    @Timeout(10)
    void dispatchesOnlyTheThreeReleasedSlots(boolean single) throws Exception {
        FlexlbConfig config = productionConfig();
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        config.getDispatcher().setMaxInflightPerPrefillWorker(8);
        config.getDispatcher().setMaxWaitingSizePrefillWorker(4);
        if (single) { config.getScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single()); }
        var sent = new LinkedBlockingQueue<Long>();
        var runtime = new EndpointTestSupport.TestRequestRuntime() {
            @Override
            void onCompleted(DeliveryClaim claim, DeliveryResult result) {
                sent.add(System.nanoTime());
            }
        };
        try (Fixture fixture = fixture(config, runtime)) {
            WorkerStatusResponse status = new WorkerStatusResponse();
            status.setWaitingQueryLen(4);
            EndpointTestSupport.applyStatus(fixture.endpoint, status).run();
            CountDownLatch blocked = new CountDownLatch(1);
            DeliveryStrategy live = EndpointTestSupport.liveRouteStrategy(runtime);
            doAnswer(call -> {
                var tx = live.prepare(call.getArgument(0), call.getArgument(1), call.getArgument(2));
                if (tx.blockedItem() != null) { blocked.countDown(); }
                return tx;
            }).when(fixture.delivery).prepare(anyList(), any(), any());
            for (int id = 1; id <= 4; id++) {
                assertTrue(EndpointTestSupport.offer(fixture.endpoint, item(config, fixture.endpoint, id)));
            }
            assertTrue(blocked.await(2, TimeUnit.SECONDS));
            assertNull(sent.poll(240, TimeUnit.MILLISECONDS));
            status.setWaitingQueryLen(1);
            EndpointTestSupport.applyHeartbeat(fixture.endpoint, status);
            assertNotNull(sent.poll(2, TimeUnit.SECONDS));
            assertNotNull(sent.poll(2, TimeUnit.SECONDS));
            assertNotNull(sent.poll(2, TimeUnit.SECONDS));
            assertNull(sent.poll(100, TimeUnit.MILLISECONDS));
            assertEquals(1, fixture.endpoint.queuedRequestCount());
        }
    }

@Test
    @Timeout(10)
    void detailOnlyNonBatchStatusReopensJustOneHardWaitingSlot() throws Exception {
        FlexlbConfig config = productionConfig();
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        config.getDispatcher().setMaxInflightPerPrefillWorker(3);
        config.getDispatcher().setMaxWaitingSizePrefillWorker(2);
        config.getScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        Semaphore delivered = new Semaphore(0);
        var runtime = new EndpointTestSupport.TestRequestRuntime() {
            @Override
            void onCompleted(DeliveryClaim claim, DeliveryResult result) {
                delivered.release();
            }
        };
        try (Fixture fixture = fixture(config, runtime)) {
            PrefillEndpoint endpoint = fixture.endpoint;
            DeliveryStrategy live = EndpointTestSupport.liveRouteStrategy(runtime);
            doAnswer(call -> live.prepare(call.getArgument(0), call.getArgument(1), call.getArgument(2)))
                    .when(fixture.delivery).prepare(anyList(), any(), any());
            TaskInfo pending = new TaskInfo();
            pending.setRequestId("901");
            pending.setPhase(TaskPhase.PENDING);
            TaskInfo allocated = new TaskInfo();
            allocated.setRequestId("902");
            allocated.setPhase(TaskPhase.KV_ALLOCATED);
            WorkerStatusResponse report = new WorkerStatusResponse();
            report.setRunningTaskInfo(Map.of("901", pending, "902", allocated));
            EndpointTestSupport.applyStatus(endpoint, report).run();
            ScheduledRequest first = item(config, endpoint, 1L);
            assertTrue(EndpointTestSupport.offer(endpoint, first));
            assertTrue(EndpointTestSupport.offer(endpoint, item(config, endpoint, 2L)));
            assertFalse(endpoint.routeAdmissionAvailability().isAvailable());
            assertFalse(delivered.tryAcquire(100L, TimeUnit.MILLISECONDS));

            pending.setPhase(TaskPhase.RUNNING);
            EndpointTestSupport.applyHeartbeat(endpoint, report);
            assertTrue(delivered.tryAcquire(2, TimeUnit.SECONDS));
            assertFalse(delivered.tryAcquire(100L, TimeUnit.MILLISECONDS));
            assertEquals(1, endpoint.queuedRequestCount());
            assertFalse(endpoint.routeAdmissionAvailability().isAvailable());

            // An authoritative release also removes the first route's in-transit charge.
            assertTrue(endpoint.releaseCommittedItem(first));
            assertTrue(delivered.tryAcquire(2, TimeUnit.SECONDS));
            assertEquals(0, endpoint.queuedRequestCount());
        }
    }

@Test
    @Timeout(10)
    void smoothPrefillDispatchRespectsInclusiveBudgetForeignWaitingAndWakesImmediatelyOnRelease() throws Exception {
        FlexlbConfig config = productionConfig();
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        config.getDispatcher().setSmoothPrefillDispatch(true);
        config.getDispatcher().setMaxWaitingSizePrefillWorker(64);
        config.getDispatcher().setMaxInflightPerPrefillWorker(128);
        config.getWorkerRegistry().getHealth().setStatusPollIntervalMs(2_000);
        config.getScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        Semaphore delivered = new Semaphore(0);
        var runtime = new EndpointTestSupport.TestRequestRuntime() {
            @Override
            void onCompleted(DeliveryClaim claim, DeliveryResult result) {
                delivered.release();
            }
        };
        try (Fixture fixture = fixture(config, runtime)) {
            PrefillEndpoint endpoint = fixture.endpoint;
            DeliveryStrategy live = EndpointTestSupport.liveRouteStrategy(runtime);
            doAnswer(call -> live.prepare(call.getArgument(0), call.getArgument(1), call.getArgument(2)))
                    .when(fixture.delivery).prepare(anyList(), any(), any());

            // Budget=150, each local item has seqLen=100.
            // Item 1 (pending 0 < 150) -> admitted (pending=100);
            // Item 2 (pending 100 < 150, inclusive crossing!) -> admitted (pending=200 >= 150);
            // Item 3 (pending 200 >= 150) -> held in Master queue.
            WorkerStatusResponse status = new WorkerStatusResponse();
            status.setMaxBatchTokensSize(150L);
            EndpointTestSupport.applyStatus(endpoint, status).run();

            ScheduledRequest first = item(config, endpoint, 1L);
            ScheduledRequest second = item(config, endpoint, 2L);
            ScheduledRequest third = item(config, endpoint, 3L);
            assertTrue(EndpointTestSupport.offer(endpoint, first));
            assertTrue(EndpointTestSupport.offer(endpoint, second));
            assertTrue(EndpointTestSupport.offer(endpoint, third));

            assertTrue(delivered.tryAcquire(2, 2, TimeUnit.SECONDS));
            assertFalse(delivered.tryAcquire(120, TimeUnit.MILLISECONDS));
            assertEquals(1, endpoint.queuedRequestCount());

            // Releasing item 1 drops pending 200 -> 100 < 150 and must wake immediately
            // (well before the 2,000ms poll interval!).
            long beforeRelease = System.nanoTime();
            assertTrue(endpoint.releaseCommittedItem(first));
            assertTrue(delivered.tryAcquire(500, TimeUnit.MILLISECONDS),
                    "releaseCommittedItem must immediately wake smooth dispatch wait without polling");
            long wakeMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - beforeRelease);
            assertTrue(wakeMs < 500L, "wakeup should not stall on 2s poll interval: " + wakeMs);

            // Foreign waiting task (160 tokens >= 150) from another Master must also hold local item 4.
            assertTrue(endpoint.releaseCommittedItem(second));
            assertTrue(endpoint.releaseCommittedItem(third));
            TaskInfo foreignWaiting = new TaskInfo();
            foreignWaiting.setRequestId("999");
            foreignWaiting.setInputLength(160L);
            foreignWaiting.setPhase(TaskPhase.RECEIVED);
            status.setRunningTaskInfo(Map.of("999", foreignWaiting));
            EndpointTestSupport.applyHeartbeat(endpoint, status);
            ScheduledRequest fourth = item(config, endpoint, 4L);
            assertTrue(EndpointTestSupport.offer(endpoint, fourth));
            assertFalse(delivered.tryAcquire(120, TimeUnit.MILLISECONDS),
                    "foreign waiting tokens must count toward the 1-batch watermark");

            // Once the foreign task transitions to RUNNING (no running prediction yet -> ready), item 4 dispatches.
            foreignWaiting.setPhase(TaskPhase.RUNNING);
            EndpointTestSupport.applyHeartbeat(endpoint, status);
            assertTrue(delivered.tryAcquire(2, TimeUnit.SECONDS));
        }
    }
}
