package org.flexlb.balance.scheduler;
import org.flexlb.testfixture.BatchSchedulingFixture;
import org.flexlb.testfixture.WorkerStatusTestFixtures;

import ch.qos.logback.classic.Level;
import ch.qos.logback.classic.Logger;
import org.flexlb.balance.PlacementResult;
import org.flexlb.balance.delivery.CapacityBoundary;
import org.flexlb.balance.delivery.DeliveryResult;
import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.EndpointRegistry;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.endpoint.WorkerEndpoint;
import org.flexlb.balance.projection.RouteProjection;
import org.flexlb.balance.scheduler.ScheduledRequest.DecodeMode;
import org.flexlb.balance.strategy.CostBasedPrefillStrategy;
import org.flexlb.balance.strategy.DecodeSelector;
import org.flexlb.balance.strategy.EncoderStrategy;
import org.flexlb.balance.strategy.RandomStrategy;
import org.flexlb.cache.domain.CacheMatchResult;
import org.flexlb.cache.domain.CacheMatchSource;
import org.flexlb.cache.match.CacheAwareService;
import org.flexlb.config.ConfigService;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.ModelMetaConfig;
import org.flexlb.config.PreemptionConfig;
import org.flexlb.config.QueueOrderingConfig;
import org.flexlb.config.VictimStage;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.cache.HostCacheMatch;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.master.TaskInfo;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.master.WorkerStatusResponse;
import org.flexlb.dao.route.RoleType;
import org.flexlb.enums.TaskPhase;
import org.flexlb.metric.NoOpFlexMonitor;
import org.flexlb.service.VitCacheDirectory;
import org.flexlb.service.VitCacheSelector;
import org.flexlb.service.monitor.BatchSchedulerReporter;
import org.flexlb.service.monitor.EngineHealthReporter;
import org.flexlb.service.monitor.RequestSchedulerReporter;
import org.flexlb.sync.status.WorkerDirectory;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.slf4j.LoggerFactory;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CopyOnWriteArraySet;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;
import java.util.stream.LongStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.mockito.Mockito.withSettings;
import static org.junit.jupiter.api.Assertions.assertThrows;

import static org.junit.jupiter.api.Assertions.assertNull;

import static org.junit.jupiter.api.Assertions.assertNotNull;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;

import java.util.concurrent.TimeoutException;


/**
 * External contract for temporary P/D capacity pressure.
 */
class TransientCapacityQueueContractTest {
    private static final int INCIDENT_PENDING_REQUESTS = 10_000;
    private static final int INCIDENT_PREFILL_ENGINES = 750;
    private static final int INCIDENT_DECODE_ENGINES = 750;
    private static final int INCIDENT_DECODE_MAX_CONCURRENCY = 128;
    private static final int INCIDENT_WORKER_STATUS_UPDATES = 1_000;

    @Test
    void placementMetricsKeepNonNumericRequestId() {
        Request request = new Request();
        request.setRequestId("request-a");
        BalanceContext context = new BalanceContext(config());
        context.setRequest(request);
        PlacementMetrics metrics = new PlacementMetrics();

        metrics.placementStarted(context);

        assertSame(context, metrics.context("request-a"));
        assertEquals(List.of("request-a"), metrics.requestIdsFrom(0));
    }



    @Test
    @Timeout(20)
    void deferredDecodeRetryWaitsForSettlementFenceToExpire()
            throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setOrdering(QueueOrderingConfig.fifo());
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        verifyRetryWaitsForDecodeSettlementFence(config, 880_001L);
    }

    @Test
    @Timeout(20)
    void capacityCheckedDecodeRetryWaitsForSettlementFenceToExpire() throws Exception {
        FlexlbConfig config = config();
        PreemptionConfig preemption = new PreemptionConfig();
        preemption.setAllowedVictimStages(EnumSet.of(VictimStage.DECODE_RESERVED));
        ((QueueOrderingConfig) config.queueScheduler().getOrdering()).setPreemption(preemption);
        verifyRetryWaitsForDecodeSettlementFence(config, 880_002L);
    }

    @Test
    @Tag("performance-regression")
    @Timeout(90)
    void workerStatusHeartbeatsCannotReplayTenThousandPendingPlacements() throws Exception {
        FlexlbConfig config = config();
        config.getRouter()
                .getRoles()
                .getDecode()
                .getAvailability()
                .setMaxEngineRequests((long) INCIDENT_DECODE_MAX_CONCURRENCY);
        PreemptionConfig preemption = new PreemptionConfig();
        preemption.setAllowedVictimStages(EnumSet.of(VictimStage.DECODE_RESERVED));
        ((QueueOrderingConfig) config.queueScheduler().getOrdering()).setPreemption(preemption);

        try (QuietPlacementLogs ignored = new QuietPlacementLogs();
                Fixture fixture = new Fixture(RoleType.DECODE, config, true, noOpCacheAwareService())) {
            fixture.expandFleet(
                    INCIDENT_PREFILL_ENGINES,
                    INCIDENT_DECODE_ENGINES,
                    INCIDENT_DECODE_MAX_CONCURRENCY);
            assertEquals(
                    INCIDENT_PREFILL_ENGINES,
                    fixture.runtime
                            .endpointRegistry()
                            .endpointAddressSnapshot(RoleType.PREFILL)
                            .size());
            assertEquals(
                    INCIDENT_DECODE_ENGINES,
                    fixture.runtime
                            .endpointRegistry()
                            .endpointAddressSnapshot(RoleType.DECODE)
                            .size());
            fixture.metrics.resetPlacementWakeups();
            fixture.submission.holdCompletions();
            long firstRequestId = 100_000L;
            long absoluteDeadline = System.currentTimeMillis() + TimeUnit.MINUTES.toMillis(5);
            List<BalanceContext> contexts = new ArrayList<>(INCIDENT_PENDING_REQUESTS);
            List<CompletableFuture<Response>> futures = new ArrayList<>(INCIDENT_PENDING_REQUESTS);

            for (int index = 0; index < INCIDENT_PENDING_REQUESTS; index++) {
                BalanceContext context = fixture.context(firstRequestId + index, 50, 128_000L);
                context.setSchedulingMetadata(SchedulingMetadata.explicit(50, absoluteDeadline));
                contexts.add(context);
                futures.add(fixture.runtime.scheduler().submit(context));
            }

            assertTrue(
                    awaitPlacementAttempts(fixture.metrics, INCIDENT_PENDING_REQUESTS, 30_000L),
                    "every queued request must receive an independent route");
            assertTrue(awaitPlacementQuiescence(fixture.metrics, 100L, 5_000L));
            awaitCondition(
                    () ->
                            fixture.totalPrefillQueuedRequests() == INCIDENT_PENDING_REQUESTS
                                    && fixture.runtime.scheduler().getQueuedRequestCount()
                                            == INCIDENT_PENDING_REQUESTS,
                    10_000L);
            assertEquals(
                    INCIDENT_PENDING_REQUESTS, fixture.runtime.scheduler().getQueuedRequestCount());
            int initialPlacementAttempts = fixture.metrics.totalPlacementAttempts();
            assertTrue(initialPlacementAttempts > 0);
            assertEquals(
                    INCIDENT_PENDING_REQUESTS,
                    initialPlacementAttempts,
                    "each request receives one independent initial route");
            assertEquals(
                    INCIDENT_PENDING_REQUESTS,
                    fixture.totalPrefillQueuedRequests(),
                    "each ranked request waits on its selected Prefill");
            assertEquals(
                    0,
                    fixture.totalPrefillOwnedRequests(),
                    "P-success/D-failure must not retain Prefill ownership");
            assertEquals(
                    0,
                    fixture.totalDecodeReservations(),
                    "P-success/D-failure must not retain a Decode reservation");
            assertCanonicalWaitState(fixture, contexts, futures, absoluteDeadline);

            int attemptsBeforeStatus = fixture.metrics.totalPlacementAttempts();
            fixture.publishDecodeStatusStorm(
                    INCIDENT_WORKER_STATUS_UPDATES, INCIDENT_DECODE_MAX_CONCURRENCY);
            Thread.sleep(100L);

            int statusTriggeredPlacements =
                    fixture.metrics.totalPlacementAttempts() - attemptsBeforeStatus;
            assertEquals(
                    0,
                    statusTriggeredPlacements,
                    "WorkerStatus heartbeat replayed pending placement");
            assertEquals(
                    0L,
                    fixture.metrics.placementWakeups(),
                    "unchanged WorkerStatus must not publish a capacity edge");
            assertEquals(
                    INCIDENT_PENDING_REQUESTS, fixture.runtime.scheduler().getQueuedRequestCount());
            assertCanonicalWaitState(fixture, contexts, futures, absoluteDeadline);

            long capacityReleasedAt = System.nanoTime();
            fixture.runtime.applyStatus(
                    fixture.decodeStatus,
                    decodeRunningStatus(
                            fixture.decodeStatus.appliedStatusCursor().statusVersion() + 1L,
                            INCIDENT_DECODE_MAX_CONCURRENCY - 1));

            assertTrue(fixture.submission.awaitCommands(1, 5, TimeUnit.SECONDS));
            assertFalse(fixture.submission.awaitCommands(1, 200, TimeUnit.MILLISECONDS));
            assertTrue(awaitPlacementQuiescence(fixture.metrics, 100L, 5_000L));
            assertEquals(
                    1,
                    fixture.submission.requestIds().size(),
                    "one Decode slot must not be oversold across Prefill batchers");
            assertEquals(
                    attemptsBeforeStatus,
                    fixture.metrics.totalPlacementAttempts(),
                    "the one available Decode slot wakes Prefill decisions without replaying global placements");
            assertEquals(1, fixture.metrics.maxAttemptsForAnyRequest());
            assertEquals(
                    1L,
                    fixture.metrics.placementWakeups(),
                    "one real capacity release must publish one placement edge");
            assertCanonicalWaitState(fixture, contexts, futures, absoluteDeadline);

            fixture.metrics.print(
                    "worker-status-and-capacity-edge",
                    INCIDENT_PENDING_REQUESTS,
                    fixture.runtime.scheduler().getQueuedRequestCount(),
                    statusTriggeredPlacements,
                    capacityReleasedAt);
        }
    }

    @Test
    @Timeout(20)
    void prefillPressureRetainsAndLaterDispatchesTheOriginalRequest() throws Exception {
        try (Fixture fixture = new Fixture(RoleType.PREFILL)) {
            CompletableFuture<Response> waiting =
                    fixture.runtime.scheduler().submit(fixture.context(101L));

            assertFalse(waiting.isDone());
            assertEquals(1, fixture.runtime.scheduler().getQueuedRequestCount());
            assertEquals(List.of(), fixture.submission.requestIds());

            fixture.releaseCapacity();

            assertTrue(waiting.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(List.of("101"), fixture.submission.requestIds());
        }
    }

    @Test
    @Timeout(20)
    void nonBatchKeepsCacheAffinityWhenTheSelectedPrefillHasNoKvYet() throws Exception {
        FlexlbConfig config = config();
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(16L);
        var affinity = new org.flexlb.config.RoutingConfig.CacheAffinityConfig();
        affinity.setMaxExtraTtftMs(5_000L);
        affinity.setMinPrefixHitPercent(10.0);
        config.getRouter().getRoles().getPrefill().setCacheAffinity(affinity);
        try (Fixture fixture = new Fixture(null, config, true)) {
            fixture.expandFleet(2, 1, 0);
            var lowKv = statusResponse(RoleType.PREFILL, 2L, false);
            lowKv.setAvailableKvCacheTokens(1L);
            fixture.runtime.applyStatus(fixture.prefillStatus, lowKv);
            when(fixture.cache.findMatchingEngines(any()))
                    .thenReturn(
                            new CacheMatchResult(
                                    Map.of(
                                            fixture.prefillStatus.getLogicalIpPort(),
                                            HostCacheMatch.local(12)),
                                    CacheMatchSource.LOCAL_SYNC,
                                    0L,
                                    8L));

            var cacheKeys = LongStream.rangeClosed(1, 12).boxed().toList();
            var firstContext = fixture.context(171L);
            firstContext.getRequest().setBlockCacheKeys(cacheKeys);
            var first = fixture.runtime.scheduler().submit(firstContext);
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 1, 2_000L);
            var secondContext = fixture.context(172L);
            secondContext.getRequest().setBlockCacheKeys(cacheKeys);
            var second = fixture.runtime.scheduler().submit(secondContext);
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 2, 2_000L);
            assertFalse(first.isDone());
            assertFalse(second.isDone());
            assertEquals(0, fixture.prefillEndpoints.get(1).queuedRequestCount());

            fixture.runtime.applyStatus(
                    fixture.prefillStatus, statusResponse(RoleType.PREFILL, 3L, false));
            assertTrue(first.get(2, TimeUnit.SECONDS).isSuccess());
            assertTrue(second.get(2, TimeUnit.SECONDS).isSuccess());
        }
    }

    @Test
    @Timeout(20)
    void decodePressureRetainsAndLaterDispatchesTheOriginalRequest() throws Exception {
        try (Fixture fixture = new Fixture(RoleType.DECODE)) {
            CompletableFuture<Response> waiting =
                    fixture.runtime.scheduler().submit(fixture.context(201L));

            assertFalse(waiting.isDone());
            assertEquals(List.of(), fixture.submission.requestIds());

            fixture.releaseCapacity();

            assertTrue(waiting.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(List.of("201"), fixture.submission.requestIds());
        }
    }

    @Test
    @Timeout(20)
    void releasedDecodeCapacityPreservesFifo() throws Exception {
        try (Fixture fixture = new Fixture(RoleType.DECODE)) {
            fixture.submission.holdCompletions();
            fixture.runtime.scheduler().submit(fixture.context(271L, 50));
            fixture.runtime.scheduler().submit(fixture.context(272L, 50));

            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount()== 2 , 2_000L);
            fixture.releaseCapacity();

            assertTrue(fixture.submission.awaitCommands(1, 2, TimeUnit.SECONDS));
            assertEquals(List.of("271"), fixture.submission.requestIds());
            assertFalse(fixture.submission.awaitCommands(1, 200, TimeUnit.MILLISECONDS));
        }
    }

    @Test
    @Timeout(20)
    void duplicateCapacitySignalsCannotOversellOneDecodeSlot() throws Exception {
        try (Fixture fixture = new Fixture(RoleType.DECODE)) {
            fixture.submission.holdCompletions();
            fixture.runtime.scheduler().submit(fixture.context(281L, 50));
            fixture.runtime.scheduler().submit(fixture.context(282L, 50));

            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount()== 2 , 2_000L);
            fixture.releaseCapacity();
            fixture.runtime.applyStatus(
                    fixture.decodeStatus, statusResponse(RoleType.DECODE, 4L, false));

            assertTrue(fixture.submission.awaitCommands(1, 2, TimeUnit.SECONDS));
            assertFalse(fixture.submission.awaitCommands(1, 200, TimeUnit.MILLISECONDS));
            assertEquals(List.of("281"), fixture.submission.requestIds());
        }
    }

    @Test
    @Timeout(20)
    void batchCreditsLimitDispatchWhileAdditionalRequestsRemainOnTheWorkerQueue()
            throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setOrdering(QueueOrderingConfig.fifo());
        config.fixedWindowDecision().setMaxRequests(2);
        config.fixedWindowDecision().setMaxCollectionWaitMs(60_000L);
        config.getRouter().getRoles().getDecode().getAvailability()
                .setMaxEngineRequests(64L);
        assertEquals(DecodeMode.WAIT_AT_PLACEMENT, DecodeMode.from(config));

        try (Fixture fixture = new Fixture(null, config)) {
            fixture.submission.holdCompletions();
            List<CompletableFuture<Response>> waiting = new ArrayList<>(LongStream
                    .rangeClosed(401L, 406L)
                    .mapToObj(requestId -> fixture.runtime.scheduler().submit(
                            fixture.context(requestId, 50)))
                    .toList());

            assertTrue(fixture.submission.awaitCommands(2, 2, TimeUnit.SECONDS));
            awaitCondition(() -> fixture.prefillEndpoint.captureRouteProjectionInputs()
                    .queue().admissionBlock() != null, 2_000L);
            assertTrue(fixture.prefillEndpoint.captureRouteProjectionInputs()
                    .queue().admissionBlock() != null,
                    "the third group must observe both batch credits in use before more requests arrive");
            assertEquals(2, fixture.prefillEndpoint.getInflightBatchCount());
            waiting.addAll(LongStream.rangeClosed(407L, 464L)
                    .mapToObj(requestId -> fixture.runtime.scheduler().submit(
                            fixture.context(requestId, 50)))
                    .toList());

            assertTrue(waiting.stream().noneMatch(CompletableFuture::isDone));
            int capacityRequests = waiting.size();
            awaitCondition(() -> fixture.prefillEndpoint.observedRequestCount() == capacityRequests, 2_000L);
            assertEquals(4, fixture.decodeEndpoint.resourceSnapshot().reserved().size(),
                    () -> "only the two dispatched pairs may own Decode capacity. prefill="
                            + fixture.prefillEndpoint.observedRequestCount()
                            + ", queued=" + fixture.runtime.scheduler().getQueuedRequestCount()
                            + ", done=" + waiting.stream().filter(CompletableFuture::isDone).count()
                            + ", attempts=" + fixture.metrics.totalPlacementAttempts());
            assertFalse(fixture.submission.awaitCommands(1, 100, TimeUnit.MILLISECONDS));
            assertEquals(List.of(2, 2), fixture.submission.submittedItems.stream().map(List::size).toList(),
                    "each dispatched group respects decision.maxRequests");
            assertEquals(capacityRequests, fixture.prefillEndpoint.observedRequestCount());
            assertEquals(capacityRequests - 4, fixture.prefillEndpoint.queuedRequestCount(),
                    "two in-flight batches leave the other requests on the worker queue");
            assertEquals(0,
                    fixture.runtime.scheduler().getQueuedRequestCount()
                            - fixture.prefillEndpoint.queuedRequestCount(),
                    "worker waiting requests are retained without a synthetic batch-times-size queue cap");
        }
    }

    @Test
    @Timeout(20)
    void queuedDeliveryWakesWhenItsDecodeCapacityReturns() throws Exception {
        verifyCommittedDecodeCapacityWake(config(), 601L);
    }

    @Test
    @Timeout(20)
    void nonBatchDeliveryAlsoWakesWhenItsDecodeCapacityReturns() throws Exception {
        FlexlbConfig config = config();
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        verifyCommittedDecodeCapacityWake(config, 602L);
    }

    @Test
    @Timeout(20)
    void workerReportedUnknownPrefillRequestsConsumeConfiguredRequestLimit() throws Exception {
        FlexlbConfig config = config();
        DispatcherConfig dispatcher = BatchSchedulingFixture.unpacedNonBatch();
        dispatcher.setMaxInflightPerPrefillWorker(2);
        config.setDispatcher(dispatcher);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(32L);

        try (Fixture fixture = new Fixture(null, config)) {
            List<CompletableFuture<Response>> responses = new ArrayList<>();
            for (long requestId = 700L; requestId < 706L; requestId++) {
                responses.add(
                        fixture.runtime
                                .scheduler()
                                .submit(fixture.context(requestId, 50, 128_000L)));
            }

            awaitCompletedResponses(responses, 2, 2, TimeUnit.SECONDS);
            assertEquals(
                    2,
                    completedResponses(responses),
                    "the configured request limit must hold the remaining requests before delivery");

            List<Long> delivered =
                    LongStream.range(0, responses.size())
                            .filter(index -> responses.get((int) index).isDone())
                            .map(index -> 700L + index)
                            .boxed()
                            .toList();
            fixture.runtime.applyStatus(
                    fixture.prefillStatus,
                    prefillStatusWithFinishedAndUnknownRunning(2L, delivered, 2));

            Thread.sleep(100L);
            assertEquals(
                    2,
                    completedResponses(responses),
                    "worker-reported unknown work must consume the same hard "
                            + "request-count capacity as local route leases");

            fixture.runtime.applyStatus(
                    fixture.prefillStatus,
                    prefillStatusWithFinishedAndUnknownRunning(3L, List.of(), 1));
            awaitCompletedResponses(responses, 3, 2, TimeUnit.SECONDS);
            assertEquals(
                    3,
                    completedResponses(responses),
                    "an available request slot permits delivery even when preceding work has no time estimate");
            fixture.runtime.applyStatus(
                    fixture.prefillStatus,
                    prefillStatusWithFinishedAndUnknownRunning(4L, List.of(), 0));
            awaitCompletedResponses(responses, 4, 2, TimeUnit.SECONDS);
            assertEquals(
                    4,
                    completedResponses(responses),
                    "clearing unknown work wakes requests up to the configured request limit");
        }
    }

    @Test
    @Timeout(20)
    void sameVersionHeartbeatChargesEngineWorkAfterLocalTerminal() throws Exception {
        FlexlbConfig config = config();
        DispatcherConfig dispatcher = BatchSchedulingFixture.unpacedNonBatch();
        dispatcher.setMaxInflightPerPrefillWorker(2);
        config.setDispatcher(dispatcher);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(32L);

        try (Fixture fixture = new Fixture(null, config)) {
            List<CompletableFuture<Response>> admitted = new ArrayList<>();
            for (long requestId = 800L; requestId < 802L; requestId++) {
                admitted.add(
                        fixture.runtime
                                .scheduler()
                                .submit(fixture.context(requestId, 50, 128_000L)));
            }

            awaitCompletedResponses(admitted, 2, 2, TimeUnit.SECONDS);
            assertEquals(2, completedResponses(admitted));

            List<ScheduledRequest> delivered =
                    List.of(fixture.runtime.activeItem(800L), fixture.runtime.activeItem(801L));
            assertEquals(2, delivered.size());
            for (ScheduledRequest item : delivered) {
                assertTrue(item != null);
                assertTrue(fixture.prefillEndpoint.releaseCommittedItem(item));
            }

            fixture.runtime.applyStatus(
                    fixture.prefillStatus, prefillRunningStatus(1L, List.of(800L, 801L)));

            List<CompletableFuture<Response>> waiting = new ArrayList<>();
            for (long requestId = 802L; requestId < 806L; requestId++) {
                waiting.add(
                        fixture.runtime
                                .scheduler()
                                .submit(fixture.context(requestId, 50, 128_000L)));
            }

            Thread.sleep(250L);
            assertEquals(
                    0,
                    completedResponses(waiting),
                    "a same-version heartbeat must charge work that the "
                            + "Engine still owns after the Master locally "
                            + "terminalized its route");

            int attemptsBeforeHeartbeats = fixture.metrics.totalPlacementAttempts();
            for (int update = 0; update < INCIDENT_WORKER_STATUS_UPDATES; update++) {
                fixture.runtime.applyStatus(
                        fixture.prefillStatus, prefillRunningStatus(1L, List.of(800L, 801L)));
            }
            Thread.sleep(100L);
            assertEquals(
                    attemptsBeforeHeartbeats,
                    fixture.metrics.totalPlacementAttempts(),
                    "unchanged same-version heartbeats must not replay " + "placement");

            fixture.runtime.applyStatus(
                    fixture.prefillStatus, prefillRunningStatus(1L, List.of(800L)));
            awaitCompletedResponses(waiting, 1, 2, TimeUnit.SECONDS);
            assertEquals(
                    1,
                    completedResponses(waiting),
                    "unknown completion time does not override available request slots");
            fixture.runtime.applyStatus(fixture.prefillStatus, prefillRunningStatus(1L, List.of()));
            awaitCompletedResponses(waiting, 2, 2, TimeUnit.SECONDS);
            assertEquals(
                    2,
                    completedResponses(waiting),
                    "a same-version status clearing unknown work must wake the request-count prefix");
        }
    }

    private static void verifyRetryWaitsForDecodeSettlementFence(
            FlexlbConfig config, long requestId) throws Exception {
        try (Fixture fixture = new Fixture(null, config)) {
            DecodeEndpoint.ReservationHandle settled;
            try (WorkerEndpoint.GenerationPin pin = fixture.decodeEndpoint.tryPinGeneration()) {
                settled =
                        fixture.decodeEndpoint.reserve(
                                pin, Long.toString(requestId), 128L, 136L, 50);
            }
            assertTrue(
                    fixture.decodeEndpoint
                            .release(settled, DecodeEndpoint.ReleaseReason.COUNTERPART_FINISHED)
                            .released());
            assertEquals(0, fixture.totalDecodeReservations());

            fixture.runtime.applyStatus(
                    fixture.prefillStatus, statusResponse(RoleType.PREFILL, 2L, true));
            CompletableFuture<Response> retried =
                    fixture.runtime.scheduler().submit(fixture.context(requestId, 50, 128_000L));
            assertFalse(retried.isDone());

            fixture.runtime.applyStatus(
                    fixture.prefillStatus, statusResponse(RoleType.PREFILL, 3L, false));

            Thread.sleep(100L);
            assertFalse(
                    retried.isDone(), "a live Decode settlement fence is a wait, not a failure");
            Thread.sleep(2L);
            fixture.decodeEndpoint.evictExpiredRequests(0L, ignored -> false);

            assertTrue(retried.get(5, TimeUnit.SECONDS).isSuccess());
        }
    }

    private static WorkerStatusResponse statusResponse(
            RoleType role, long version, boolean saturated) {
        WorkerStatusResponse response = new WorkerStatusResponse();
        response.setRole(role);
        response.setAlive(true);
        response.setStatusVersion(version);
        response.setLatestFinishedVersion(0L);
        response.setAvailableKvCacheTokens(1_000_000L);
        response.setTotalKvCacheTokens(2_000_000L);
        response.setMaxSeqLen(1_000_000L);
        response.setMaxBatchTokensSize(1_000_000L);
        if (saturated) {
            TaskInfo task = new TaskInfo();
            task.setRequestId(Long.toString(Fixture.EXTERNAL_REQUEST_ID));
            task.setPhase(role == RoleType.PREFILL ? TaskPhase.PENDING : TaskPhase.RUNNING);
            task.setInputLength(128L);
            response.setRunningTaskInfo(Map.of(Long.toString(Fixture.EXTERNAL_REQUEST_ID), task));
            response.setRunningQueryLen(role == RoleType.DECODE ? 1L : 0L);
            response.setWaitingQueryLen(role == RoleType.PREFILL ? 1L : 0L);
        } else {
            response.setRunningTaskInfo(Map.of());
        }
        response.setFinishedTaskInfo(Map.of());
        return response;
    }

    private static void assertCanonicalWaitState(
            Fixture fixture,
            List<BalanceContext> contexts,
            List<CompletableFuture<Response>> futures,
            long absoluteDeadline) {
        for (int index = 0; index < contexts.size(); index++) {
            BalanceContext context = contexts.get(index);
            assertSame(
                    futures.get(index),
                    fixture.runtime.requestFuture(context.getRequestId()),
                    "waiting must retain the canonical future");
            // A bounded planner frontier may not have observed every suffix
            // yet. Any request that was observed must retain its original
            // context and absolute deadline across exact-capacity retries.
            BalanceContext observed = fixture.metrics.context(context.getRequestId());
            if (observed != null) {
                assertSame(context, observed, "placement retry replaced the BalanceContext");
                assertEquals(
                        absoluteDeadline,
                        context.schedulingMetadata().expiresAtMs(),
                        "placement retry changed the absolute deadline");
                assertEquals(
                        absoluteDeadline,
                        fixture.metrics.deadline(context.getRequestId()),
                        "placement observed a different absolute deadline");
            }
        }
    }

    private static boolean awaitPlacementAttempts(
            PlacementMetrics metrics, int expected, long timeoutMs) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs);
        while (metrics.totalPlacementAttempts() < expected && System.nanoTime() < deadline) {
            Thread.sleep(1L);
        }
        return metrics.totalPlacementAttempts() >= expected;
    }

    private static boolean awaitPlacementQuiescence(
            PlacementMetrics metrics, long stableForMs, long timeoutMs)
            throws InterruptedException {
        long timeoutAt = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs);
        int observed = metrics.totalPlacementAttempts();
        long unchangedSince = System.nanoTime();
        while (System.nanoTime() < timeoutAt) {
            Thread.sleep(1L);
            int current = metrics.totalPlacementAttempts();
            if (current != observed) {
                observed = current;
                unchangedSince = System.nanoTime();
            } else if (System.nanoTime() - unchangedSince
                    >= TimeUnit.MILLISECONDS.toNanos(stableForMs)) {
                return true;
            }
        }
        return false;
    }

    private static void awaitCompletedResponses(
            List<CompletableFuture<Response>> responses, int expected, long timeout, TimeUnit unit)
            throws InterruptedException {
        long deadline = System.nanoTime() + unit.toNanos(timeout);
        while (completedResponses(responses) < expected && System.nanoTime() < deadline) {
            Thread.sleep(5L);
        }
    }

    private static int completedResponses(List<CompletableFuture<Response>> responses) {
        return (int) responses.stream().filter(Future::isDone).count();
    }

    private static void verifyCommittedDecodeCapacityWake(
            FlexlbConfig config,
            long requestId) throws Exception {
        config.queueScheduler().setOrdering(QueueOrderingConfig.fifo());
        assertEquals(DecodeMode.WAIT_AT_PLACEMENT, DecodeMode.from(config));

        try (Fixture fixture = new Fixture(RoleType.DECODE, config)) {
            WorkerStatus spareStatus = initializedStatus(
                    RoleType.DECODE, "127.0.0.2", 18_082);
            DecodeEndpoint spareEndpoint = (DecodeEndpoint)
                    publishEndpoint(
                            fixture.runtime.endpointRegistry(),
                            RoleType.DECODE,
                            "127.0.0.2:18082",
                            spareStatus);
            fixture.runtime.applyStatus(
                    spareStatus,
                    statusResponse(RoleType.DECODE, 2L, true));

            CompletableFuture<Response> waiting =
                    fixture.runtime.scheduler().submit(
                            fixture.context(requestId, 50, 128_000L));
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 1, 2_000L);
            assertFalse(waiting.isDone());
            assertEquals(0, fixture.decodeEndpoint
                    .resourceSnapshot().reserved().size());
            assertEquals(0, spareEndpoint
                    .resourceSnapshot().reserved().size());

            fixture.runtime.applyStatus(
                    fixture.decodeStatus,
                    statusResponse(RoleType.DECODE, 3L, false));

            Response response = waiting.get(2, TimeUnit.SECONDS);
            assertTrue(response.isSuccess());
            assertEquals("127.0.0.1:18081", decodeAddress(response));
            assertEquals(1, fixture.decodeEndpoint.routingView().engineLoad());
        }
    }

    private static WorkerStatus initializedStatus(RoleType role, String ip, int port) {
        return WorkerStatus.createDiscovered(role, "capacity-contract", ip, port, port + 1, null);
    }

    private static WorkerEndpoint publishEndpoint(
            EndpointRegistry registry, RoleType role, String physicalAddress, WorkerStatus status) {
        assertEquals(physicalAddress, status.getPhysicalIpPort());
        WorkerStatusResponse response = statusResponse(role, 1L, false);
        status.lock.lock();
        try {
            WorkerStatus.PreparedStatus prepared =
                    status.prepareNewStatus(status.freezeStatusResponse(response));
            WorkerEndpoint endpoint =
                    registry.publishPreparedEndpoint(status.routingAddress(), status, prepared)
                            .endpoint();
            status.recordSuccessfulPoll(true);
            return endpoint;
        } finally {
            status.lock.unlock();
        }
    }

    private static final long POSITIVE_AWAIT_FLOOR_MS = 10_000L;

    private static void awaitCondition(java.util.function.BooleanSupplier condition, long timeoutMs)
            throws InterruptedException {
        awaitCondition(condition, timeoutMs, () -> "condition did not become true before the deadline");
    }

    private static void awaitCondition(java.util.function.BooleanSupplier condition, long timeoutMs,
            java.util.function.Supplier<String> failureMessage) throws InterruptedException {
        long effectiveTimeoutMs = Math.max(timeoutMs, POSITIVE_AWAIT_FLOOR_MS);
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(effectiveTimeoutMs);
        while (!condition.getAsBoolean()) {
            if (System.nanoTime() >= deadline) {
                fail(failureMessage);
            }
            Thread.sleep(5L);
        }
    }

    private static String decodeAddress(Response response) {
        return response.getServerStatus().stream()
                .filter(status -> status.getRole() == RoleType.DECODE)
                .map(status -> status.getServerIp() + ":" + status.getHttpPort())
                .findFirst()
                .orElseThrow();
    }

    private static FlexlbConfig config() {
        FlexlbConfig config = org.flexlb.mock.TestFlexlbConfigs.create();
        config.queueScheduler().setOrdering(QueueOrderingConfig.priority());
        config.fixedWindowDecision().setMaxRequests(1);
        config.fixedWindowDecision().setMaxCollectionWaitMs(1L);
        ((DispatcherConfig) config.getDispatcher()).setMaxInflightPerPrefillWorker(2);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxKvUsagePercent(100L);
        return config;
    }

    private static ModelMetaConfig modelMeta(boolean prefillFirst) {
        return modelMeta(prefillFirst, false);
    }

    private static ModelMetaConfig modelMeta(boolean prefillFirst, boolean withVit) {
        List<RoleType> roles = new ArrayList<>();
        if (prefillFirst) {
            roles.add(RoleType.PREFILL);
            roles.add(RoleType.DECODE);
        } else {
            roles.add(RoleType.DECODE);
            roles.add(RoleType.PREFILL);
        }
        if (withVit) {
            roles.add(RoleType.VIT);
        }
        List<RoleType> fixed = List.copyOf(roles);
        return new ModelMetaConfig() {
            @Override
            public List<RoleType> requiredRoles() {
                return fixed;
            }
        };
    }

    private static CacheAwareService noOpCacheAwareService() {
        return new CacheAwareService(null, null, null, null) {
            private final CacheMatchResult empty =
                    CacheMatchResult.empty(CacheMatchSource.LOCAL_SYNC);

            @Override
            public CacheMatchResult findMatchingEngines(
                    org.flexlb.cache.domain.CacheMatchQuery query) {
                return empty;
            }

            @Override
            public void trackRoutingPrediction(
                    String requestId,
                    RoleType role,
                    String group,
                    WorkerStatus workerStatus,
                    long seqLen,
                    long predictedHitTokens,
                    CacheMatchResult matchResult) {}
        };
    }

    private static EngineHealthReporter noOpEngineHealthReporter(WorkerDirectory workers) {
        NoOpFlexMonitor noOpMonitor = new NoOpFlexMonitor();
        org.flexlb.cache.telemetry.CacheMetricsReporter cacheMetricsReporter =
                new org.flexlb.cache.telemetry.CacheMetricsReporter();
        ReflectionTestUtils.setField(cacheMetricsReporter, "monitor", noOpMonitor);
        io.netty.channel.EventLoopGroup dummyGroup =
                mock(io.netty.channel.EventLoopGroup.class, withSettings().stubOnly());
        org.flexlb.engine.grpc.client.EngineGrpcClient dummyClient =
                mock(
                        org.flexlb.engine.grpc.client.EngineGrpcClient.class,
                        withSettings().stubOnly());
        when(dummyClient.getEventLoopGroup()).thenReturn(dummyGroup);
        return new EngineHealthReporter(
                noOpMonitor, cacheMetricsReporter, dummyClient, useNative -> dummyGroup, workers);
    }

    private static WorkerStatusResponse decodeRunningStatus(long version, int runningCount) {
        WorkerStatusResponse response = statusResponse(RoleType.DECODE, version, false);
        Map<String, TaskInfo> running = new LinkedHashMap<>();
        for (int index = 0; index < runningCount; index++) {
            long requestId = Fixture.EXTERNAL_REQUEST_ID + index;
            TaskInfo task = new TaskInfo();
            task.setRequestId(Long.toString(requestId));
            task.setPhase(TaskPhase.RUNNING);
            task.setInputLength(128L);
            running.put(Long.toString(requestId), task);
        }
        response.setRunningTaskInfo(running);
        response.setRunningQueryLen((long) runningCount);
        return response;
    }

    private static WorkerStatusResponse prefillRunningStatus(long version, List<Long> requestIds) {
        WorkerStatusResponse response = statusResponse(RoleType.PREFILL, version, false);
        Map<String, TaskInfo> running = new LinkedHashMap<>();
        for (long requestId : requestIds) {
            TaskInfo task = new TaskInfo();
            task.setRequestId(Long.toString(requestId));
            task.setPhase(TaskPhase.PENDING);
            task.setInputLength(128_000L);
            running.put(Long.toString(requestId), task);
        }
        response.setRunningTaskInfo(running);
        response.setWaitingQueryLen((long) requestIds.size());
        return response;
    }

    private static WorkerStatusResponse prefillStatusWithFinishedAndUnknownRunning(
            long version, List<Long> finishedRequestIds, int unknownRunningCount) {
        WorkerStatusResponse response = statusResponse(RoleType.PREFILL, version, false);
        Map<String, TaskInfo> finished = new LinkedHashMap<>();
        for (long requestId : finishedRequestIds) {
            TaskInfo task = new TaskInfo();
            task.setRequestId(Long.toString(requestId));
            task.setPhase(TaskPhase.RUNNING);
            task.setInputLength(128_000L);
            finished.put(Long.toString(requestId), task);
        }
        Map<String, TaskInfo> running = new LinkedHashMap<>();
        for (int index = 0; index < unknownRunningCount; index++) {
            long requestId = Fixture.EXTERNAL_REQUEST_ID + index;
            TaskInfo task = new TaskInfo();
            task.setRequestId(Long.toString(requestId));
            task.setPhase(TaskPhase.RUNNING);
            task.setInputLength(128_000L);
            running.put(Long.toString(requestId), task);
        }
        response.setFinishedTaskInfo(finished);
        response.setRunningTaskInfo(running);
        response.setRunningQueryLen((long) unknownRunningCount);
        return response;
    }

    /**
     * Builds a saturated worker fleet and exposes capacity changes and request state to queue
     * contract tests.
     */
    private static final class Fixture implements AutoCloseable {
        private static final long EXTERNAL_REQUEST_ID = 9_001L;

        private static final String PREFILL_ADDRESS = "127.0.0.1:18080";
        private static final String DECODE_ADDRESS = "127.0.0.1:18081";

        private final FlexlbConfig config;
        private final ConfigService configService;
        private final CacheAwareService cache;
        private final RecordingSubmissionPort submission = new RecordingSubmissionPort();
        private final PlacementMetrics metrics = new PlacementMetrics();
        private final RequestSchedulerTestRuntime runtime;
        private final WorkerStatus prefillStatus;
        private final WorkerStatus decodeStatus;
        private final PrefillEndpoint prefillEndpoint;
        private final DecodeEndpoint decodeEndpoint;
        private final List<PrefillEndpoint> prefillEndpoints = new ArrayList<>();
        private final List<DecodeEndpoint> decodeEndpoints = new ArrayList<>();
        private final List<WorkerStatus> decodeStatuses = new ArrayList<>();
        private final RoleType saturatedRole;

        private Fixture(RoleType saturatedRole) {
            this(saturatedRole, config());
        }

        private Fixture(RoleType saturatedRole, FlexlbConfig config) {
            this(saturatedRole, config, false);
        }

        private Fixture(RoleType saturatedRole, FlexlbConfig config, boolean prefillFirst) {
            this(saturatedRole, config, prefillFirst, mock(CacheAwareService.class));
            when(cache.findMatchingEngines(any()))
                    .thenReturn(CacheMatchResult.empty(CacheMatchSource.LOCAL_SYNC));
        }

        private Fixture(
                RoleType saturatedRole,
                FlexlbConfig config,
                boolean prefillFirst,
                CacheAwareService cache) {
            this(saturatedRole, config, prefillFirst, cache, false);
        }

        private Fixture(
                RoleType saturatedRole,
                FlexlbConfig config,
                boolean prefillFirst,
                CacheAwareService cache,
                boolean withVit) {
            this.saturatedRole = saturatedRole;
            this.config = config;
            this.cache = cache;
            this.configService =
                    new ConfigService(
                            "{\"schemaVersion\":3,\"requestLifecycle\":{\"request\":{\"timeoutMs\":60000}}}") {
                        @Override
                        public FlexlbConfig loadBalanceConfig() {
                            return config;
                        }
                    };
            runtime =
                    new RequestSchedulerTestRuntime(
                            configService,
                            submission::tryPrepareSubmission,
                            new BatchSchedulerReporter(new NoOpFlexMonitor()),
                            new RequestSchedulerReporter(new NoOpFlexMonitor()));

            prefillStatus = initializedStatus(RoleType.PREFILL, "127.0.0.1", 18_080);
            decodeStatus = initializedStatus(RoleType.DECODE, "127.0.0.1", 18_081);
            prefillEndpoint =
                    (PrefillEndpoint)
                            publishEndpoint(
                                    runtime.endpointRegistry(),
                                    RoleType.PREFILL,
                                    PREFILL_ADDRESS,
                                    prefillStatus);
            decodeEndpoint =
                    (DecodeEndpoint)
                            publishEndpoint(
                                    runtime.endpointRegistry(),
                                    RoleType.DECODE,
                                    DECODE_ADDRESS,
                                    decodeStatus);
            prefillEndpoints.add(prefillEndpoint);
            decodeEndpoints.add(decodeEndpoint);
            decodeStatuses.add(decodeStatus);

            if (saturatedRole == RoleType.PREFILL) {
                runtime.applyStatus(prefillStatus, statusResponse(RoleType.PREFILL, 2L, true));
            } else if (saturatedRole == RoleType.DECODE) {
                runtime.applyStatus(decodeStatus, statusResponse(RoleType.DECODE, 2L, true));
            }
            if (withVit) {
                WorkerStatus vitStatus = initializedStatus(RoleType.VIT, "127.0.0.1", 18_082);
                publishEndpoint(
                        runtime.endpointRegistry(), RoleType.VIT, "127.0.0.1:18082", vitStatus);
            }

            WorkerDirectory workers = new WorkerDirectory(runtime.endpointRegistry());
            CostBasedPrefillStrategy prefillSelector =
                    new CostBasedPrefillStrategy(workers, cache, noOpEngineHealthReporter(workers));
            DecodeSelector decodeSelector = new DecodeSelector(workers);
            runtime.placementAvailability()
                    .addListener(event -> metrics.recordPlacementWakeup(event.key()));
            DefaultRouter delegateRouter =
                    new DefaultRouter(
                            prefillSelector,
                            decodeSelector,
                            new RandomStrategy(workers),
                            mock(EncoderStrategy.class),
                            configService,
                            modelMeta(prefillFirst, withVit));
            if (withVit) {
                VitCacheDirectory vitDirectory =
                        new VitCacheDirectory(
                                workers,
                                mock(org.flexlb.engine.grpc.client.EngineGrpcClient.class),
                                mock(org.flexlb.consistency.LBStatusConsistencyService.class));
                VitCacheSelector vitSelector =
                        new VitCacheSelector(vitDirectory, workers, new NoOpFlexMonitor());
                ReflectionTestUtils.setField(delegateRouter, "vitCacheSelector", vitSelector);
            }
            runtime.bindRouter(new RecordingRouter(delegateRouter, metrics));
        }

        @Override
        public void close() {
            submission.unblockPreparation();
            runtime.close();
        }

        private void expandFleet(int prefillCount, int decodeCount, int decodeRunningCount) {
            if (prefillCount < 1 || decodeCount < 1) {
                throw new IllegalArgumentException(
                        "fleet sizes must include the primary endpoints");
            }
            runtime.applyStatus(
                    decodeStatus,
                    decodeRunningStatus(
                            decodeStatus.appliedStatusCursor().statusVersion() + 1L,
                            decodeRunningCount));
            for (int index = 1; index < prefillCount; index++) {
                String ip = fleetIp(1, index);
                int port = 20_080;
                WorkerStatus status = initializedStatus(RoleType.PREFILL, ip, port);
                PrefillEndpoint endpoint =
                        (PrefillEndpoint)
                                publishEndpoint(
                                        runtime.endpointRegistry(),
                                        RoleType.PREFILL,
                                        ip + ":" + port,
                                        status);
                prefillEndpoints.add(endpoint);
            }
            for (int index = 1; index < decodeCount; index++) {
                String ip = fleetIp(2, index);
                int port = 20_081;
                WorkerStatus status = initializedStatus(RoleType.DECODE, ip, port);
                DecodeEndpoint endpoint =
                        (DecodeEndpoint)
                                publishEndpoint(
                                        runtime.endpointRegistry(),
                                        RoleType.DECODE,
                                        ip + ":" + port,
                                        status);
                runtime.applyStatus(status, decodeRunningStatus(2L, decodeRunningCount));
                decodeStatuses.add(status);
                decodeEndpoints.add(endpoint);
            }
        }

        private static String fleetIp(int roleSubnet, int index) {
            return "127." + roleSubnet + "." + index / 250 + "." + (index % 250 + 1);
        }

        private void publishDecodeStatusStorm(int updateCount, int runningCount) throws Exception {
            if (updateCount < 0) {
                throw new IllegalArgumentException("update count cannot be negative");
            }
            int threads = Math.min(32, Math.max(1, decodeStatuses.size()));
            try (ExecutorService executor = Executors.newFixedThreadPool(threads)) {
                int published = 0;
                while (published < updateCount) {
                    int waveSize = Math.min(decodeStatuses.size(), updateCount - published);
                    List<Future<?>> wave = new ArrayList<>(waveSize);
                    for (int index = 0; index < waveSize; index++) {
                        WorkerStatus status = decodeStatuses.get(index);
                        long version = status.appliedStatusCursor().statusVersion() + 1L;
                        wave.add(
                                executor.submit(
                                        () ->
                                                runtime.applyStatus(
                                                        status,
                                                        decodeRunningStatus(
                                                                version, runningCount))));
                    }
                    for (Future<?> update : wave) {
                        update.get(10, TimeUnit.SECONDS);
                    }
                    published += waveSize;
                }
            }
        }

        private int totalPrefillQueuedRequests() {
            return prefillEndpoints.stream().mapToInt(PrefillEndpoint::queuedRequestCount).sum();
        }

        private int totalPrefillOwnedRequests() {
            return prefillEndpoints.stream()
                    .mapToInt(PrefillEndpoint::getLocallyOwnedRequestCount)
                    .sum();
        }

        private int totalDecodeReservations() {
            return decodeEndpoints.stream()
                    .mapToInt(endpoint -> endpoint.resourceSnapshot().reserved().size())
                    .sum();
        }

        private BalanceContext context(long requestId) {
            return context(requestId, 50);
        }

        private BalanceContext context(long requestId, int priority) {
            return context(requestId, priority, 128L);
        }

        private BalanceContext context(long requestId, int priority, long sequenceLength) {
            Request request = new Request();
            request.setRequestId(Long.toString(requestId));
            request.setSeqLen(sequenceLength);
            request.setMaxNewTokens(8);
            request.setPriority(priority);
            request.setModel("transient-capacity-contract");
            BalanceContext context = new BalanceContext(config);
            context.setRequest(request);
            return context;
        }

        private void releaseCapacity() {
            if (saturatedRole == RoleType.PREFILL) {
                runtime.applyStatus(prefillStatus, statusResponse(RoleType.PREFILL, 3L, false));
                return;
            }
            runtime.applyStatus(decodeStatus, statusResponse(RoleType.DECODE, 3L, false));
        }
    }

    /**
     * Records placement attempts before delegating to the actual router.
     */
    private static final class RecordingRouter extends DefaultRouter {
        private final DefaultRouter delegate;
        private final PlacementMetrics metrics;

        private RecordingRouter(DefaultRouter delegate, PlacementMetrics metrics) {
            super(
                    mock(CostBasedPrefillStrategy.class),
                    mock(DecodeSelector.class),
                    mock(RandomStrategy.class),
                    mock(EncoderStrategy.class),
                    mock(ConfigService.class),
                    modelMeta(false));
            this.delegate = delegate;
            this.metrics = metrics;
        }

        @Override
        public PlacementResult<RouteAdmission, PlacementKey> select(BalanceContext context) {
            long startedAt = metrics.placementStarted(context);
            try {
                return delegate.select(context);
            } finally {
                metrics.placementFinished(startedAt);
            }
        }

        @Override
        public PlacementResult<RouteAdmission, PlacementKey> select(
                BalanceContext context, String policyGroup) {
            long startedAt = metrics.placementStarted(context);
            try {
                return delegate.select(context, policyGroup);
            } finally {
                metrics.placementFinished(startedAt);
            }
        }

        @Override
        boolean hasBetterResidentPrefix(ScheduledRequest item, String group) {
            return delegate.hasBetterResidentPrefix(item, group);
        }

        @Override
        public Response routeVit(BalanceContext context) {
            return delegate.routeVit(context);
        }

        @Override
        public boolean selectedVitIsValid(BalanceContext context) {
            return delegate.selectedVitIsValid(context);
        }
    }

    /**
     * Collects placement attempts, wakeups and latency samples for capacity-release scenarios.
     */
    private static final class PlacementMetrics {
        private final AtomicInteger totalAttempts = new AtomicInteger();
        private final AtomicLong placementWakeups = new AtomicLong();
        private final Map<String, AtomicInteger> attemptsByRequest = new ConcurrentHashMap<>();
        private final Map<String, BalanceContext> contexts = new ConcurrentHashMap<>();
        private final Map<String, Long> deadlines = new ConcurrentHashMap<>();
        private final List<Long> placementLatenciesNanos = new CopyOnWriteArrayList<>();
        private final List<String> placementRequestIds = new CopyOnWriteArrayList<>();

        private long placementStarted(BalanceContext context) {
            String requestId = context.getRequestId();
            placementRequestIds.add(requestId);
            totalAttempts.incrementAndGet();
            attemptsByRequest
                    .computeIfAbsent(requestId, ignored -> new AtomicInteger())
                    .incrementAndGet();
            BalanceContext original = contexts.putIfAbsent(requestId, context);
            if (original != null && original != context) {
                throw new AssertionError("placement replaced context for request " + requestId);
            }
            SchedulingMetadata metadata = context.schedulingMetadata();
            if (metadata != null) {
                long deadline = metadata.expiresAtMs();
                Long originalDeadline = deadlines.putIfAbsent(requestId, deadline);
                if (originalDeadline != null && originalDeadline != deadline) {
                    throw new AssertionError("placement changed deadline for request " + requestId);
                }
            }
            return System.nanoTime();
        }

        private void placementFinished(long startedAt) {
            placementLatenciesNanos.add(System.nanoTime() - startedAt);
        }

        private void recordPlacementWakeup(PlacementKey key) {
            if (key.role() == RoleType.DECODE && "capacity-contract".equals(key.group())) {
                placementWakeups.incrementAndGet();
            }
        }

        private void resetPlacementWakeups() {
            placementWakeups.set(0L);
        }

        private BalanceContext context(String requestId) {
            return contexts.get(requestId);
        }

        private long deadline(String requestId) {
            return deadlines.getOrDefault(requestId, -1L);
        }

        private List<String> requestIdsFrom(int attemptIndex) {
            return List.copyOf(
                    placementRequestIds.subList(
                            Math.min(attemptIndex, placementRequestIds.size()),
                            placementRequestIds.size()));
        }

        private void print(
                String scenario,
                int requests,
                int pendingDepth,
                int statusTriggeredPlacements,
                long capacityReleasedAt) {
            long[] latencies =
                    placementLatenciesNanos.stream().mapToLong(Long::longValue).sorted().toArray();
            long p50 = percentile(latencies, 0.50);
            long p99 = percentile(latencies, 0.99);
            long recoveryLatency = Math.max(0L, System.nanoTime() - capacityReleasedAt);
            System.out.printf(
                    "FlexLB placement contract: scenario=%s requests=%d "
                            + "placement_attempts=%d attempts_per_request=%.4f "
                            + "max_attempts_per_request=%d placement_wakeups=%d "
                            + "pending_depth=%d "
                            + "placement_latency_p50_us=%d "
                            + "placement_latency_p99_us=%d "
                            + "capacity_recovery_latency_us=%d "
                            + "status_triggered_placements=%d%n",
                    scenario,
                    requests,
                    totalPlacementAttempts(),
                    (double) totalPlacementAttempts() / requests,
                    maxAttemptsForAnyRequest(),
                    placementWakeups(),
                    pendingDepth,
                    TimeUnit.NANOSECONDS.toMicros(p50),
                    TimeUnit.NANOSECONDS.toMicros(p99),
                    TimeUnit.NANOSECONDS.toMicros(recoveryLatency),
                    statusTriggeredPlacements);
        }

        private static long percentile(long[] sorted, double quantile) {
            if (sorted.length == 0) {
                return 0L;
            }
            int index = (int) Math.ceil(quantile * sorted.length) - 1;
            return sorted[Math.max(0, Math.min(index, sorted.length - 1))];
        }

        private int totalPlacementAttempts() {
            return totalAttempts.get();
        }

        private int maxAttemptsForAnyRequest() {
            return attemptsByRequest.values().stream().mapToInt(AtomicInteger::get).max().orElse(0);
        }

        private long placementWakeups() {
            return placementWakeups.get();
        }
    }

    /**
     * Temporarily suppresses placement logs and restores their previous levels on close.
     */
    private static final class QuietPlacementLogs implements AutoCloseable {
        private final Logger strategyLogger =
                (Logger) LoggerFactory.getLogger(CostBasedPrefillStrategy.class);
        private final Logger flexlbLogger = (Logger) LoggerFactory.getLogger("flexlbLogger");
        private final Logger syncLogger = (Logger) LoggerFactory.getLogger("syncLogger");
        private final Level previousStrategyLevel = strategyLogger.getLevel();
        private final Level previousFlexlbLevel = flexlbLogger.getLevel();
        private final Level previousSyncLevel = syncLogger.getLevel();

        private QuietPlacementLogs() {
            strategyLogger.setLevel(Level.ERROR);
            flexlbLogger.setLevel(Level.ERROR);
            syncLogger.setLevel(Level.ERROR);
        }

        @Override
        public void close() {
            strategyLogger.setLevel(previousStrategyLevel);
            flexlbLogger.setLevel(previousFlexlbLevel);
            syncLogger.setLevel(previousSyncLevel);
        }
    }

    /**
     * Captures submitted batches and lets tests pause preparation or completion independently.
     */
    private static final class RecordingSubmissionPort {
        private static final RouteProjection.AdmissionBlockSemantics PAUSED_PREPARATION_SEMANTICS =
                new RouteProjection.AdmissionBlockSemantics(
                        "TEST_PAUSED_PREPARATION",
                        RouteProjection.AfterProbeAdmission.INDEPENDENT,
                        "TEST_PAUSED_PREPARATION",
                        RoleType.PREFILL);

        private final Map<String, Long> batchIds = new java.util.concurrent.ConcurrentHashMap<>();
        private final List<List<ScheduledRequest>> submittedItems = new CopyOnWriteArrayList<>();
        private final Semaphore commandSignals = new Semaphore(0);
        private final Semaphore preparationSignals = new Semaphore(0);
        private final AtomicBoolean holdCompletions = new AtomicBoolean();
        private final AtomicBoolean blockPreparation = new AtomicBoolean();
        private final CopyOnWriteArraySet<Runnable> preparationListeners =
                new CopyOnWriteArraySet<>();
        private final CapacityBoundary.Availability preparationAvailability =
                new CapacityBoundary.Availability() {
                    @Override
                    public boolean isAvailable() {
                        return !blockPreparation.get();
                    }

                    @Override
                    public void addListener(Runnable listener) {
                        if (listener == null) {
                            return;
                        }
                        preparationListeners.add(listener);
                        if (isAvailable()) {
                            listener.run();
                        }
                    }

                    @Override
                    public void removeListener(Runnable listener) {
                        if (listener != null) {
                            preparationListeners.remove(listener);
                        }
                    }
                };

        private CapacityBoundary.Attempt<BatchDeliveryStrategy.PreparedSubmission>
                tryPrepareSubmission() {
            if (blockPreparation.get()) {
                preparationSignals.release();
                return CapacityBoundary.Attempt.rejected(
                        CapacityBoundary.unavailable(
                                preparationAvailability, PAUSED_PREPARATION_SEMANTICS));
            }
            return CapacityBoundary.Attempt.accepted(
                    new BatchDeliveryStrategy.PreparedSubmission() {
                        private boolean submitted;

                        @Override
                        public void submit(BatchDeliveryStrategy.Delivery delivery) {
                            if (submitted) {
                                throw new IllegalStateException("prepared submission reused");
                            }
                            submitted = true;
                            delivery.run(
                                    (exactItems,
                                            batchId,
                                            predictedMs,
                                            decisionReason,
                                            observer) -> {
                                        exactItems.forEach(item -> batchIds.put(item.requestId(), batchId));
                                        submittedItems.add(List.copyOf(exactItems));
                                        commandSignals.release();
                                        if (!holdCompletions.get()) {
                                            for (ScheduledRequest item : exactItems) {
                                                observer.accept(item, DeliveryResult.delivered());
                                            }
                                        }
                                    });
                        }

                        @Override
                        public void close() {}
                    });
        }

        private List<String> requestIds() {
            return submittedItems.stream()
                    .flatMap(List::stream)
                    .map(ScheduledRequest::requestId)
                    .toList();
        }

        private List<String> decodeAddresses() {
            return submittedItems.stream()
                    .flatMap(List::stream)
                    .map(ScheduledRequest.class::cast)
                    .map(item -> item.decode().getServerIp() + ":" + item.decode().getHttpPort())
                    .toList();
        }

        private void blockPreparation() {
            preparationSignals.drainPermits();
            blockPreparation.set(true);
        }

        private boolean awaitPreparation(long timeout, TimeUnit unit) throws InterruptedException {
            return preparationSignals.tryAcquire(timeout, unit);
        }

        private void unblockPreparation() {
            blockPreparation.set(false);
            for (Runnable listener : preparationListeners) {
                listener.run();
            }
        }

        private void holdCompletions() {
            holdCompletions.set(true);
        }

        private boolean awaitCommands(int count, long timeout, TimeUnit unit)
                throws InterruptedException {
            return commandSignals.tryAcquire(count, timeout, unit);
        }
    }

private static DecodeEndpoint publishDecode(Fixture fixture, String ip, long availableKv, boolean busy) {
        WorkerStatusResponse response = statusResponse(RoleType.DECODE, 1L, busy);
        response.setAvailableKvCacheTokens(availableKv);
        return (DecodeEndpoint) publishEndpoint(fixture.runtime.endpointRegistry(), ip + ":18081",
                initializedStatus(RoleType.DECODE, ip, 18081), response);
    }

private static WorkerEndpoint publishEndpoint(
            EndpointRegistry registry, String address, WorkerStatus status, WorkerStatusResponse response) {
        status.lock.lock();
        try {
            WorkerStatus.PreparedStatus prepared = WorkerStatusTestFixtures.prepare(status, WorkerStatusTestFixtures.observation(status, response));
            WorkerEndpoint endpoint = registry
                    .publishPreparedEndpoint(status.getLogicalIpPort(), status, prepared)
                    .endpoint();
            return endpoint;
        } finally {
            status.lock.unlock();
        }
    }

@ParameterizedTest
    @CsvSource({"BATCH,-1", "NON_BATCH,-1", "BATCH,1", "NON_BATCH,1"})
    @Timeout(30)
    void runningLimitWakesAtObservedReleaseWhileEngineOwnedLimitRemainsIndependent(
            DispatcherConfig.Type delivery, long engineLimit) throws Exception {
        FlexlbConfig config = config();
        config.getDispatcher().setType(delivery);
        config.queueScheduler().setOrdering(QueueOrderingConfig.fifo());
        var limits = config.getRouter().getRoles().getDecode().getAvailability();
        limits.setMaxEngineRequests(engineLimit);
        limits.setMaxRunningStreamSize(1L);
        try (Fixture fixture = new Fixture(null, config)) {
            var busy = decodeRunningStatus(2L, 1);
            TaskInfo allocated = new TaskInfo();
            long allocatedId = Fixture.EXTERNAL_REQUEST_ID + 1L;
            allocated.setRequestId(Long.toString(allocatedId));
            allocated.setPhase(TaskPhase.KV_ALLOCATED);
            busy.getRunningTaskInfo().put(Long.toString(allocatedId), allocated);
            fixture.runtime.applyStatus(fixture.decodeStatus, busy);

            var result = fixture.runtime.scheduler().submit(fixture.context(604L));
            awaitCondition(() -> fixture.prefillEndpoint.captureRouteProjectionInputs()
                    .queue().admissionBlock() != null, 2_000L);
            assertFalse(result.isDone());

            // One stream finished. The other still owns Decode KV and has not started running.
            var idle = decodeRunningStatus(3L, 0);
            idle.setRunningTaskInfo(Map.of(Long.toString(allocatedId), allocated));
            fixture.runtime.applyStatus(fixture.decodeStatus, idle);
            if (engineLimit > 0) {
                assertThrows(TimeoutException.class, () -> result.get(100, TimeUnit.MILLISECONDS));
                fixture.runtime.applyStatus(fixture.decodeStatus, decodeRunningStatus(4L, 0));
            }
            assertTrue(result.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(0, fixture.prefillEndpoint.queuedRequestCount());
            assertEquals(delivery == DispatcherConfig.Type.BATCH ? List.of("604") : List.of(),
                    fixture.submission.requestIds());
        }
    }

private static DecodeEndpoint.EngineDispatchPermit takeDecodeSlot(
            DecodeEndpoint endpoint, WorkerEndpoint.GenerationPin pin, long requestId,
            DecodeEndpoint.AdmissionCapacity capacity) {
        var reservation = endpoint.reserve(pin, String.valueOf(requestId), 128L, 136L, 50);
        assertNotNull(reservation);
        return endpoint.acquireDispatchPermit(reservation, capacity).permit();
    }

@ParameterizedTest
    @CsvSource({"unavailable,false", "insufficientKv,false", "onlyPromptFits,false",
            "exactKvFit,true", "noSlot,false", "shadowOnly,true"})
    @Timeout(30)
    void singleNonBatchSelectsLowestRunningEligibleDecode(String firstWorkerState, boolean chooseFirst) throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        config.setDispatcher(BatchSchedulingFixture.unpacedNonBatch());
        var decode = config.getRouter().getRoles().getDecode();
        decode.getAvailability().setMaxEngineRequests(3L);
        decode.getCostEstimator().setExpression("running_size");
        try (Fixture fixture = new Fixture(null, config, true)) {
            fixture.expandFleet(1, 2, 1);
            var first = fixture.decodeEndpoint;
            var idleStatus = decodeRunningStatus(3L, 0);
            // Prompt = 128, output budget = 8. Exercise the hard and expected KV checks separately.
            switch (firstWorkerState) {
                case "insufficientKv" -> idleStatus.setAvailableKvCacheTokens(127L);
                case "onlyPromptFits" -> idleStatus.setAvailableKvCacheTokens(128L);
                case "exactKvFit" -> idleStatus.setAvailableKvCacheTokens(136L);
            }
            fixture.runtime.applyStatus(fixture.decodeStatus, idleStatus);
            if (firstWorkerState.equals("unavailable")) {
                fixture.decodeStatus.lock.lock();
                try {
                    fixture.decodeStatus.beginRetirementAfterEndpointGateClosed();
                } finally {
                    fixture.decodeStatus.lock.unlock();
                }
            }
            // Actual running load on the second worker is one in every case.
            // The idle worker can have queued placements or issued permits despite zero running.
            try (var pin = first.tryPinGeneration()) {
                List<DecodeEndpoint.EngineDispatchPermit> permits = new ArrayList<>();
                List<DecodeEndpoint.ReservationHandle> shadows = new ArrayList<>();
                try {
                    for (int i = 0; i < 3; i++) {
                        if (firstWorkerState.equals("noSlot")) {
                            var permit = takeDecodeSlot(first, pin, 7000L + i,
                                    new DecodeEndpoint.AdmissionCapacity(3L, 100L));
                            assertNotNull(permit);
                            permits.add(permit);
                        } else if (firstWorkerState.equals("shadowOnly")) {
                            var shadow = first.reserve(pin, String.valueOf(7000L + i), 128L, 136L, 50);
                            assertNotNull(shadow);
                            shadows.add(shadow);
                        }
                    }
                    var request = fixture.runtime.scheduler().submit(fixture.context(503L));
                    Response result = assertDoesNotThrow(() -> request.get(2, TimeUnit.SECONDS),
                            "a healthy Decode with sufficient capacity is available: " + firstWorkerState);
                    assertTrue(result.isSuccess(), result.getErrorMessage());
                    String expected = chooseFirst ? fixture.decodeStatus.getIpPort() : fixture.decodeEndpoints.get(1).getStatus().getIpPort();
                    assertEquals(expected, decodeAddress(result), firstWorkerState);
                } finally {
                    permits.forEach(DecodeEndpoint.EngineDispatchPermit::release);
                    shadows.forEach(handle -> first.release(handle, DecodeEndpoint.ReleaseReason.LOCAL_ROLLBACK));
                }
            }
        }
    }

@ParameterizedTest
    @CsvSource({"true", "false"})
    @Timeout(30)
    void losingTheLastDecodeSlotCanUseAnotherDecodeBeforeTheWinnerReleases(
            boolean spareIsReadyOnRetry) throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        try (Fixture fixture = new Fixture(null, config, true)) {
            var spare = initializedStatus(RoleType.DECODE, "127.0.0.2", 18082);
            var spareEndpoint = (DecodeEndpoint) publishEndpoint(fixture.runtime.endpointRegistry(),
                    RoleType.DECODE, spare.getIpPort(), spare);
            fixture.runtime.applyStatus(spare, statusResponse(RoleType.DECODE, 2L, true));

            // D0 is the only eligible candidate. Pause before final submission admission,
            // then let an independent caller claim its last real slot.
            fixture.submission.blockPreparation();
            long requestId = 501L;
            var response = fixture.runtime.scheduler().submit(fixture.context(requestId, 50, 128_000L));
            assertTrue(fixture.submission.awaitPreparation(2, TimeUnit.SECONDS));
            var capacity = new DecodeEndpoint.AdmissionCapacity(1L, 100L);
            try (var pin = fixture.decodeEndpoint.tryPinGeneration()) {
                var competitor = takeDecodeSlot(fixture.decodeEndpoint, pin, 502L, capacity);
                assertNotNull(competitor, "D0's last slot must actually belong to the competing request");
                try {
                    if (spareIsReadyOnRetry) {
                        fixture.runtime.applyStatus(spare, statusResponse(RoleType.DECODE, 3L, false));
                    }
                    fixture.submission.unblockPreparation();

                    if (!spareIsReadyOnRetry) {
                        assertFalse(fixture.submission.awaitCommands(1, 200, TimeUnit.MILLISECONDS));
                        assertFalse(response.isDone(), "temporary Decode exhaustion must leave A pending");
                        assertEquals(0, fixture.prefillEndpoint.getInflightBatchCount(),
                                "A cannot hold Prefill execution capacity while every Decode is full");
                        assertEquals(0, spareEndpoint.resourceSnapshot().activeDispatchPermits());
                        fixture.runtime.applyStatus(spare, statusResponse(RoleType.DECODE, 3L, false));
                    }
                    assertTrue(fixture.submission.awaitCommands(1, 2, TimeUnit.SECONDS),
                            "the spare Decode must handle A without any release or heartbeat from D0");
                    Response delivered = response.get(2, TimeUnit.SECONDS);
                    assertTrue(delivered.isSuccess(), delivered.getErrorMessage());
                    assertEquals(Fixture.PREFILL_ADDRESS, prefillAddress(delivered));
                    assertEquals(spare.getIpPort(), decodeAddress(delivered));
                    assertEquals(List.of(String.valueOf(requestId)), fixture.submission.requestIds());
                    assertEquals(List.of(spare.getIpPort()), fixture.submission.decodeAddresses());
                    assertEquals(1L, fixture.decodeEndpoint.routingView().dispatchUsage().occupiedRequests());
                    assertNull(fixture.decodeEndpoint.reservationHandle(String.valueOf(requestId)),
                            "the losing candidate must retain no reservation for A");
                } finally {
                    competitor.release();
                }
            }
        }
    }

@ParameterizedTest(name = "{0}: earlier priority {1}, cancel later {2}, next dispatch {3}")
    @CsvSource({"NON_BATCH,50,false,702", "NON_BATCH,70,false,701", "NON_BATCH,50,true,701",
            "BATCH,50,false,702", "BATCH,70,false,701", "BATCH,50,true,701"})
    @Timeout(30)
    void decodeWakeDispatchesTheHighestRankedLiveWaiterOnTheSamePrefill(
            DispatcherConfig.Type delivery, int earlierPriority, boolean cancelLater, long expectedFirst)
            throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        config.priorityOrdering().setPreemption(null);
        config.getDispatcher().setType(delivery);
        config.getDispatcher().setPrefillCostOrder(true);
        try (Fixture fixture = new Fixture(null, config)) {
            var scheduler = fixture.runtime.scheduler();
            var noPrefillKv = statusResponse(RoleType.PREFILL, 2L, false);
            noPrefillKv.setAvailableKvCacheTokens(0L);
            fixture.runtime.applyStatus(fixture.prefillStatus, noPrefillKv);

            var earlier = fixture.context(701L, earlierPriority, 400L);
            var later = fixture.context(702L, 50, 400L);
            earlier.getRequest().setBlockCacheKeys(List.of(1L, 2L, 3L, 4L));
            later.getRequest().setBlockCacheKeys(List.of(5L, 6L, 7L, 8L));
            earlier.getRequest().setCacheKeyBlockSize(100L);
            later.getRequest().setCacheKeyBlockSize(100L);
            when(fixture.cache.findMatchingEngines(any())).thenAnswer(call ->  {
                List<Long> keys = call.<org.flexlb.cache.domain.CacheMatchQuery>getArgument(0).blockCacheKeys();
                return localMatches(Map.of(Fixture.PREFILL_ADDRESS, earlier.getRequest().getBlockCacheKeys().equals(keys) ? 1 : 3));
            });
            var first = scheduler.submit(earlier);
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 1, 2_000L);
            var second = scheduler.submit(later);
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 2, 2_000L);

            // P can now serve either request, but D's only slot is occupied by an external stream.
            fixture.runtime.applyStatus(fixture.decodeStatus, statusResponse(RoleType.DECODE, 2L, true));
            fixture.runtime.applyStatus(fixture.prefillStatus, statusResponse(RoleType.PREFILL, 3L, false));
            awaitCondition(() -> fixture.prefillEndpoint.captureRouteProjectionInputs()
                    .queue().admissionBlock() != null, 2_000L);
            assertFalse(first.isDone());
            assertFalse(second.isDone());
            assertTrue(fixture.submission.requestIds().isEmpty());

            if (cancelLater) {
                scheduler.cancelRequest("702", 0L, CancelReason.CLIENT_CANCELLED);
                assertFalse(second.get(2, TimeUnit.SECONDS).isSuccess());
            }
            fixture.runtime.applyStatus(fixture.decodeStatus, statusResponse(RoleType.DECODE, 3L, false));
            var nextDispatch = cancelLater ? first : CompletableFuture.anyOf(first, second);
            nextDispatch.get(2, TimeUnit.SECONDS);
            var winner = expectedFirst == 701L ? first : second;
            var other = expectedFirst == 701L ? second : first;
            assertTrue(winner.isDone(),
                    "the one released Decode slot must go to the highest priority, then highest reuse fraction");
            assertTrue(winner.join().isSuccess());
            assertEquals(cancelLater, other.isDone());
            assertEquals(1L, fixture.decodeEndpoint.routingView().engineCapacityUsed());
            if (delivery == DispatcherConfig.Type.BATCH) {
                assertEquals(List.of(String.valueOf(expectedFirst)), fixture.submission.requestIds());
            }
        }
    }

@ParameterizedTest
    @CsvSource({"BATCH", "NON_BATCH"})
    @Timeout(20)
    void preemptiveQueueChecksDecodeWhenPrefillCanDispatch(DispatcherConfig.Type delivery) throws Exception {
        FlexlbConfig config = config();
        config.getDispatcher().setType(delivery);
        PreemptionConfig preemption = new PreemptionConfig();
        preemption.setAllowedVictimStages(EnumSet.of(VictimStage.DECODE_RESERVED));
        config.queueScheduler().getOrdering().setPreemption(preemption);
        try (Fixture fixture = new Fixture(RoleType.DECODE, config)) {
            CompletableFuture<Response> waiting = fixture.runtime.scheduler().submit(
                    fixture.context(302L, 50, 128_000L));
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 1, 2_000L);
            assertTrue(fixture.metrics.totalPlacementAttempts() > 0);
            assertFalse(waiting.isDone());
            assertEquals(1, fixture.prefillEndpoint.queuedRequestCount());
            assertEquals(0, fixture.decodeEndpoint.resourceSnapshot().queuedCount());
            assertEquals(List.of(), fixture.submission.requestIds());
            fixture.releaseCapacity();
            Response response = waiting.get(2, TimeUnit.SECONDS);
            assertTrue(response.isSuccess());
            assertEquals("127.0.0.1:18081", decodeAddress(response));
            assertEquals(1, fixture.decodeEndpoint.routingView().engineCapacityUsed());
            assertEquals(delivery == DispatcherConfig.Type.BATCH ? List.of("302") : List.of(),
                    fixture.submission.requestIds());
        }
    }

@ParameterizedTest
    @CsvSource({"FIFO,BATCH", "FIFO,NON_BATCH", "PRIORITY,BATCH", "PRIORITY,NON_BATCH"})
    @Timeout(20)
    void nonPreemptiveQueueChecksDecodeWhenPrefillCanDispatch(String ordering, DispatcherConfig.Type delivery)
            throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setOrdering("FIFO".equals(ordering)
                ? QueueOrderingConfig.fifo() : QueueOrderingConfig.priority());
        config.queueScheduler().getOrdering().setPreemption(null);
        config.getDispatcher().setType(delivery);
        assertEquals(DecodeMode.WAIT_AT_PLACEMENT, DecodeMode.from(config));

        try (Fixture fixture = new Fixture(RoleType.DECODE, config)) {
            CompletableFuture<Response> waiting = fixture.runtime.scheduler().submit(
                    fixture.context(301L, 50, 128_000L));
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 1, 2_000L);
            assertFalse(waiting.isDone());
            assertEquals(1, fixture.prefillEndpoint.queuedRequestCount());
            assertEquals(0, fixture.decodeEndpoint.resourceSnapshot().queuedCount(),
                    "a blocked placement must not create an unfunded reservation");
            assertEquals(List.of(), fixture.submission.requestIds());

            fixture.releaseCapacity();
            Response response = waiting.get(2, TimeUnit.SECONDS);
            assertTrue(response.isSuccess());
            assertEquals("127.0.0.1:18081", decodeAddress(response));
            assertEquals(1, fixture.decodeEndpoint.routingView().engineCapacityUsed());
            assertEquals(delivery == DispatcherConfig.Type.BATCH ? List.of("301") : List.of(),
                    fixture.submission.requestIds());
        }
    }

@Test
    @Timeout(20)
    void decodeWaitersUsePriorityOrderingBeforeArrivalOrder()
            throws Exception {
        try (Fixture fixture = new Fixture(RoleType.DECODE)) {
            fixture.config.fixedWindowDecision().setMaxRequests(2);
            fixture.config.fixedWindowDecision().setMaxCollectionWaitMs(50L);
            fixture.submission.holdCompletions();
            fixture.runtime.scheduler().submit(fixture.context(261L, 50));
            fixture.runtime.scheduler().submit(fixture.context(262L, 80));

            awaitCondition(() -> fixture.runtime.scheduler()
                    .getQueuedRequestCount() >= 2, 2_000L);
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 2, 2_000L);
            fixture.releaseCapacity();

            assertTrue(fixture.submission.awaitCommands(
                    1, 2, TimeUnit.SECONDS));
            assertEquals(List.of("262"), fixture.submission.requestIds());
            assertFalse(fixture.submission.awaitCommands(
                    1, 200, TimeUnit.MILLISECONDS));
        }
    }

@Test
    @Timeout(20)
    void decodeWaitersPreserveFifoAtTheSamePriority() throws Exception {
        try (Fixture fixture = new Fixture(RoleType.DECODE)) {
            fixture.config.fixedWindowDecision().setMaxRequests(2);
            fixture.config.fixedWindowDecision().setMaxCollectionWaitMs(50L);
            fixture.submission.holdCompletions();
            var firstPlanning = new CompletableFuture<Void>();
            var finishFirstPlan = new CompletableFuture<Void>();
            var olderContext = fixture.context(251L, 50);
            olderContext.getRequest().setCacheKeyBlockSize(128L);
            olderContext.getRequest().setBlockCacheKeys(List.of(251L));
            when(fixture.cache.findMatchingEngines(any())).thenAnswer(call ->  {
                if (List.of(251L).equals(call.<org.flexlb.cache.domain.CacheMatchQuery>getArgument(0).blockCacheKeys())) {
                    firstPlanning.complete(null);
                    finishFirstPlan.get(2, TimeUnit.SECONDS);
                }
                return localMatches(Map.of());
            });
            var older = fixture.runtime.scheduler().submit(olderContext);
            firstPlanning.get(2, TimeUnit.SECONDS);
            var later = fixture.runtime.scheduler().submit(fixture.context(252L, 50));
            try {
                awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 1, 2_000L);
                assertFalse(older.isDone());
            } finally {
                finishFirstPlan.complete(null);
            }
            assertFalse(older.isDone());
            assertFalse(later.isDone());
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 2, 2_000L);
            fixture.releaseCapacity();

            assertTrue(fixture.submission.awaitCommands(
                    1, 2, TimeUnit.SECONDS));
            assertEquals(List.of("251"), fixture.submission.requestIds());
            assertFalse(fixture.submission.awaitCommands(
                    1, 200, TimeUnit.MILLISECONDS));
        }
    }

@Test
    @Timeout(20)
    void bothPrioritiesWaitForCollectionWithoutTakingDecodeCapacity() throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setOrdering(QueueOrderingConfig.priority());
        PreemptionConfig preemption = new PreemptionConfig();
        preemption.setAllowedVictimStages(EnumSet.of(VictimStage.DECODE_RESERVED));
        config.queueScheduler().getOrdering().setPreemption(preemption);
        config.getDispatcher().setType(DispatcherConfig.Type.BATCH);
        config.fixedWindowDecision().setMaxRequests(64);
        config.fixedWindowDecision().setMaxCollectionWaitMs(60_000L);
        config.getRouter().getRoles().getDecode().getAvailability().setMaxEngineRequests(1L);
        try (Fixture fixture = new Fixture(null, config)) {
            var low = fixture.runtime.scheduler().submit(fixture.context(990_001L, 20));
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 1, 2_000L);
            assertNull(fixture.decodeEndpoint.reservationHandle("990001"));
            var high = fixture.runtime.scheduler().submit(fixture.context(990_002L, 80));
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 2, 2_000L);
            assertNull(fixture.decodeEndpoint.reservationHandle("990002"));
            assertNull(fixture.decodeEndpoint.reservationHandle("990001"));
            assertFalse(low.isDone());
            assertFalse(high.isDone());
            assertEquals(0, fixture.decodeEndpoint.routingView().totalLoad());
            assertEquals(0, fixture.decodeEndpoint.routingView().engineCapacityUsed());
            fixture.runtime.scheduler().cancelRequest("990002", 0L, CancelReason.CLIENT_CANCELLED);
            assertFalse(high.get(2, TimeUnit.SECONDS).isSuccess());
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 1, 2_000L);
            assertFalse(low.isDone());
            assertNull(fixture.decodeEndpoint.reservationHandle("990001"));
            assertEquals(List.of(), fixture.submission.requestIds(), "neither queued route was sent to the engine");
            fixture.runtime.scheduler().cancelRequest("990001", 0L, CancelReason.CLIENT_CANCELLED);
            assertFalse(low.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(0, fixture.decodeEndpoint.routingView().totalLoad());
            assertEquals(0, fixture.prefillEndpoint.queuedRequestCount());
        }
    }

@ParameterizedTest
    @CsvSource({"50,false", "80,false", "80,true"})
    @Timeout(30)
    void fifoCancellationAndDecodeWakePreserveAllLivePositions(int middlePriority, boolean cancelMiddle) throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setOrdering(QueueOrderingConfig.fifo());
        try (Fixture fixture = new Fixture(RoleType.DECODE, config)) {
            var noPrefillKv = statusResponse(RoleType.PREFILL, 2L, false);
            noPrefillKv.setAvailableKvCacheTokens(0L);
            fixture.runtime.applyStatus(fixture.prefillStatus, noPrefillKv);
            var a = fixture.runtime.scheduler().submit(fixture.context(997_001L, 50));
            var b = fixture.runtime.scheduler().submit(fixture.context(997_002L, middlePriority));
            var c = fixture.runtime.scheduler().submit(fixture.context(997_003L, 60));
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 3, 2_000L);
            if (cancelMiddle) {
                fixture.runtime.scheduler().cancelRequest("997002", 0L, CancelReason.CLIENT_CANCELLED);
                assertFalse(b.get(2, TimeUnit.SECONDS).isSuccess());
            }
            fixture.runtime.applyStatus(fixture.prefillStatus, statusResponse(RoleType.PREFILL, 3L, false));
            awaitCondition(() -> fixture.prefillEndpoint.captureRouteProjectionInputs().queue().admissionBlock() != null,
                    2_000L);
            publishDecode(fixture, "127.0.0.2", 1_000L, false);
            assertTrue(a.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(List.of("997001"), fixture.submission.requestIds());
            fixture.releaseCapacity();
            if (!cancelMiddle) {
                assertTrue(b.get(2, TimeUnit.SECONDS).isSuccess());
                assertFalse(c.isDone());
                // A and B occupy both Prefill batch slots. A third Decode cannot start C yet.
                publishDecode(fixture, "127.0.0.3", 1_000L, false);
                assertFalse(fixture.submission.awaitCommands(3, 100, TimeUnit.MILLISECONDS));
                var finished = prefillStatusWithFinishedAndUnknownRunning(4L, List.of(997_001L), 0);
                finished.getFinishedTaskInfo().get("997001").setBatchId(fixture.submission.batchIds.get("997001"));
                fixture.runtime.applyStatus(fixture.prefillStatus, finished);
            }
            assertTrue(c.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(cancelMiddle ? List.of("997001", "997003") : List.of("997001", "997002", "997003"),
                    fixture.submission.requestIds());
        }
    }

@Test
    @Timeout(30)
    void simultaneousDecodeRecoveryPreservesPrefillHeadOrder() throws Exception {
        try (Fixture fixture = new Fixture(null, config())) {
            fixture.submission.blockPreparation();
            var a = fixture.runtime.scheduler().submit(fixture.context(998_001L, 50));
            assertTrue(fixture.submission.awaitPreparation(2, TimeUnit.SECONDS));
            fixture.runtime.applyStatus(fixture.decodeStatus, statusResponse(RoleType.DECODE, 2L, true));
            fixture.submission.unblockPreparation();
            awaitCondition(() -> fixture.prefillEndpoint.captureRouteProjectionInputs()
                    .queue().admissionBlock() != null, 2_000L);
            fixture.submission.blockPreparation();
            var d2 = publishDecode(fixture, "127.0.0.2", 1_000L, false);
            var b = fixture.runtime.scheduler().submit(fixture.context(998_002L, 50));
            assertTrue(fixture.submission.awaitPreparation(2, TimeUnit.SECONDS));
            fixture.runtime.applyStatus(fixture.decodeStatus, statusResponse(RoleType.DECODE, 3L, false));
            fixture.submission.unblockPreparation();
            assertTrue(a.get(2, TimeUnit.SECONDS).isSuccess());
            assertTrue(b.get(2, TimeUnit.SECONDS).isSuccess());
            assertEquals(List.of("998001", "998002"), fixture.submission.requestIds());
            assertEquals(1, d2.routingView().totalLoad());
            assertEquals(0, fixture.prefillEndpoint.queuedRequestCount());
            assertEquals(0, d2.resourceSnapshot().activeDispatchPermits());
        }
    }

@ParameterizedTest
    @CsvSource({"false,recover", "true,recover", "false,cancel_waiter", "true,cancel_waiter",
            "false,stop", "true,stop"})
    @Timeout(30)
    void waitingForPrefillKvRemainsIndependentOfDecodeUpdates(boolean single, String recovery) throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setOrdering(QueueOrderingConfig.fifo());
        if (single) {
            config.queueScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        }
        try (Fixture fixture = new Fixture(null, config)) {
            // Establish the worker backlog with a real Prefill KV wait, outside the request-slot lock.
            var lowKv = statusResponse(RoleType.PREFILL, 2L, false);
            lowKv.setAvailableKvCacheTokens(0L);
            fixture.runtime.applyStatus(fixture.prefillStatus, lowKv);
            var a = fixture.runtime.scheduler().submit(fixture.context(993_101L, 50, 50L));
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 1, 2_000L);
            fixture.runtime.applyStatus(fixture.decodeStatus, statusResponse(RoleType.DECODE, 2L, true));
            var d2 = (DecodeEndpoint) publishEndpoint(fixture.runtime.endpointRegistry(), RoleType.DECODE,
                    "127.0.0.2:18081", initializedStatus(RoleType.DECODE, "127.0.0.2", 18081));
            var b = fixture.runtime.scheduler().submit(fixture.context(993_102L, 50, 500L));
            awaitCondition(() -> fixture.prefillEndpoint.queuedRequestCount() == 2, 2_000L);
            var partialKv = statusResponse(RoleType.PREFILL, 3L, false);
            partialKv.setAvailableKvCacheTokens(100L);
            fixture.runtime.applyStatus(fixture.prefillStatus, partialKv);
            Response first = a.get(10, TimeUnit.SECONDS);
            awaitCondition(() -> "Prefill KV capacity exhausted".equals(
                    fixture.prefillEndpoint.queueWaitDiagnostics().get("cause")), 2_000L);
            var before = fixture.prefillEndpoint.captureRouteProjectionInputs();
            assertEquals(null, before.queue().admissionBlock(), "a KV wait is not a delivery admission block");
            for (int version = 3; version <= 12; version++) {
                fixture.runtime.applyStatus(fixture.decodeStatus,
                        statusResponse(RoleType.DECODE, version, true));
            }
            org.junit.jupiter.api.Assertions.assertSame(before,
                    fixture.prefillEndpoint.captureRouteProjectionInputs(),
                    "unchanged Decode heartbeats must not invalidate Prefill work prediction");
            assertTrue(first.isSuccess());
            assertEquals("127.0.0.2:18081", decodeAddress(first));
            assertFalse(b.isDone());
            assertEquals(List.of("993101"), fixture.submission.requestIds());

            if (recovery.equals("stop")) {
                fixture.runtime.close();
                assertFalse(b.get(10, TimeUnit.SECONDS).isSuccess());
                assertEquals(0, fixture.prefillEndpoint.queuedRequestCount());
                assertEquals(0, fixture.decodeEndpoint.resourceSnapshot().reserved().size());
                assertNull(d2.reservationHandle("993102"));
                return;
            }
            if (recovery.equals("cancel_waiter")) {
                fixture.runtime.scheduler().cancelRequest("993102", 0L, CancelReason.CLIENT_CANCELLED);
                assertFalse(b.get(10, TimeUnit.SECONDS).isSuccess());
                assertNull(d2.reservationHandle("993102"));
            }
            fixture.runtime.applyStatus(fixture.decodeStatus,
                    statusResponse(RoleType.DECODE, 13L, false));
            assertEquals("127.0.0.2:18081", decodeAddress(first));
            assertEquals(List.of("993101"), fixture.submission.requestIds());
            if (recovery.equals("recover")) {
                assertFalse(b.isDone());
                fixture.runtime.applyStatus(fixture.prefillStatus,
                        statusResponse(RoleType.PREFILL, 4L, false));
                assertTrue(b.get(10, TimeUnit.SECONDS).isSuccess());
                assertEquals(List.of("993101", "993102"), fixture.submission.requestIds());
            }
            assertEquals(0, fixture.prefillEndpoint.queuedRequestCount());
        }
    }

    @ParameterizedTest
    @CsvSource({
        "false,false,40,80", "false,true,40,80", "true,false,40,80", "true,true,40,80",
        "false,true,80,40", "false,true,50,50"
    })
    @Timeout(30)
    void fifoRetainsMiddleRequestWhenOnlySuccessorFitsTheNewDecode(
            boolean middleDecodeFull, boolean single, int middlePriority, int successorPriority) throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setOrdering(QueueOrderingConfig.fifo());
        if (single) {
            config.queueScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        }
        try (Fixture fixture = new Fixture(RoleType.DECODE, config)) {
            var a = fixture.runtime.scheduler().submit(fixture.context(999_001L, 50, 512L));
            // B and C must encounter an already blocked head when planning their routes.
            awaitDecodeBlockedQueue(fixture, "999001");
            var b = fixture.runtime.scheduler().submit(fixture.context(999_002L, middlePriority, 512L));
            awaitDecodeBlockedQueue(fixture, "999001", "999002");
            var c = fixture.runtime.scheduler().submit(fixture.context(999_003L, successorPriority, 128L));
            awaitDecodeBlockedQueue(fixture, "999001", "999002", "999003");
            var d2 = publishDecode(fixture, "127.0.0.2", 256L, middleDecodeFull);
            assertFalse(fixture.submission.awaitCommands(1, 100, TimeUnit.MILLISECONDS));
            fixture.runtime.scheduler().cancelRequest("999001", 0L, CancelReason.CLIENT_CANCELLED);
            assertFalse(a.get(10, TimeUnit.SECONDS).isSuccess());
            awaitDecodeBlockedQueue(fixture, "999002", "999003");
            assertTrue(fixture.submission.requestIds().isEmpty(), "C was dispatched before B was cancelled");
            fixture.runtime.scheduler().cancelRequest("999002", 0L, CancelReason.CLIENT_CANCELLED);
            assertFalse(b.get(10, TimeUnit.SECONDS).isSuccess());
            if (middleDecodeFull) {
                awaitDecodeBlockedQueue(fixture, "999003");
                assertFalse(c.isDone());
                var recovered = statusResponse(RoleType.DECODE, 2L, false);
                recovered.setAvailableKvCacheTokens(256L);
                fixture.runtime.applyStatus(d2.getStatus(), recovered);
            }
            Response response = c.get(10, TimeUnit.SECONDS);
            assertTrue(response.isSuccess());
            assertEquals("127.0.0.2:18081", decodeAddress(response));
            assertEquals(List.of("999003"), fixture.submission.requestIds());
            assertEquals(0, fixture.prefillEndpoint.queuedRequestCount());
        }
    }

    private static void awaitDecodeBlockedQueue(Fixture fixture, String... requestIds) throws InterruptedException {
        var expected = List.of(requestIds);
        awaitCondition(() -> {
            var queue = fixture.prefillEndpoint.captureRouteProjectionInputs().queue();
            var head = queue.admissionBlock();
            return head != null && head.requestId().equals(expected.getFirst())
                    && head.semantics().blockerRole() == RoleType.DECODE
                    && queue.activeItems().stream().map(item -> item.requestId()).toList().equals(expected);
        }, 2_000L, () -> {
            var queue = fixture.prefillEndpoint.captureRouteProjectionInputs().queue();
            return "Expected Decode-blocked FIFO " + expected + ", observed "
                    + queue.activeItems().stream().map(item -> item.requestId()).toList()
                    + ", block=" + queue.admissionBlock() + ", submitted=" + fixture.submission.requestIds();
        });
    }

@ParameterizedTest
    @CsvSource({"false,false,50,false", "false,true,50,false", "true,false,50,false",
            "true,true,50,false", "false,false,80,false", "true,true,80,false",
            "false,false,40,false", "true,true,40,false", "false,false,50,true", "true,true,50,true"})
    @Timeout(30)
    void newDecodeOnlyRunsTheRankedHeadWhenItFits(
            boolean priorityOrdering, boolean single, int priority, boolean decodeRecovers) throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setOrdering(priorityOrdering
                ? QueueOrderingConfig.priority() : QueueOrderingConfig.fifo());
        if (single) {
            config.queueScheduler().setDecision(org.flexlb.config.DecisionPolicyConfig.single());
        }
        try (Fixture fixture = new Fixture(RoleType.DECODE, config)) {
            var a = fixture.runtime.scheduler().submit(fixture.context(996_001L, 50, 512L));
            awaitCondition(() -> fixture.prefillEndpoint.captureRouteProjectionInputs()
                    .queue().admissionBlock() != null, 2_000L);
            var d2 = publishDecode(fixture, "127.0.0.2", 256L, decodeRecovers);
            var b = fixture.runtime.scheduler().submit(fixture.context(996_002L, priority));
            if (decodeRecovers) {
                var recovered = statusResponse(RoleType.DECODE, 2L, false);
                recovered.setAvailableKvCacheTokens(256L);
                fixture.runtime.applyStatus(d2.getStatus(), recovered);
            }
            if (priorityOrdering && priority > 50) {
                Response response = b.get(2, TimeUnit.SECONDS);
                assertTrue(response.isSuccess());
                assertEquals("127.0.0.2:18081", decodeAddress(response));
                assertFalse(a.isDone());
                fixture.releaseCapacity();
                assertTrue(a.get(2, TimeUnit.SECONDS).isSuccess());
                assertEquals(List.of("996002", "996001"), fixture.submission.requestIds());
            } else {
                assertFalse(fixture.submission.awaitCommands(1, 100, TimeUnit.MILLISECONDS),
                        "the spare Decode fits B but may not reorder the Prefill queue");
                assertEquals(0, d2.routingView().engineCapacityUsed());
                if (priority < 50) {
                    fixture.runtime.scheduler().cancelRequest("996001", 0L, CancelReason.CLIENT_CANCELLED);
                    assertFalse(a.get(2, TimeUnit.SECONDS).isSuccess());
                } else {
                    fixture.releaseCapacity();
                    assertTrue(a.get(2, TimeUnit.SECONDS).isSuccess());
                }
                Response response = b.get(2, TimeUnit.SECONDS);
                assertTrue(response.isSuccess());
                assertEquals("127.0.0.2:18081", decodeAddress(response));
                assertEquals(priority < 50 ? List.of("996002") : List.of("996001", "996002"),
                        fixture.submission.requestIds());
            }
            assertEquals(0, fixture.prefillEndpoint.queuedRequestCount());
        }
    }

    @Test
    @Timeout(15)
    void upstreamExpectedMaxTtlRejectsAlreadyExpiredAndExpiresQueuedEarly() throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setQueueTimeoutMs(60_000L);
        try (Fixture fixture = new Fixture(RoleType.DECODE, config)) {
            // Saturate Decode so queued requests wait in the scheduler.
            var occupant = fixture.runtime.scheduler().submit(fixture.context(997_001L, 50, 512L));
            awaitDecodeBlockedQueue(fixture, "997001");

            // 1. Already expired before admission (readyTime + expectedMaxTtl <= now).
            BalanceContext expiredContext = fixture.context(997_002L, 50, 512L);
            expiredContext.getRequest().setExpectedMaxTtlMs(1_000L);
            expiredContext
                    .getRequest()
                    .setRequestReadyTimeMs(System.currentTimeMillis() - 2_000L);
            expiredContext.setSchedulingMetadata(
                    SchedulingMetadata.of(
                            50,
                            null,
                            config.queueScheduler()
                                    .resolveExpiresAtMs(
                                            expiredContext.getStartTime(),
                                            expiredContext.getRequest().getExpectedMaxTtlMs(),
                                            expiredContext.getRequest().getRequestReadyTimeMs()),
                            50));
            Response expiredResponse =
                    fixture.runtime.scheduler().submit(expiredContext).get(2, TimeUnit.SECONDS);
            assertFalse(expiredResponse.isSuccess());
            assertEquals(
                    org.flexlb.dao.loadbalance.StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(),
                    expiredResponse.getCode());
            assertEquals(
                    org.flexlb.dao.loadbalance.AdmissionRejectReason.RESOURCE_EXHAUSTED,
                    expiredResponse.getAdmissionRejectReason());

            // 2. Short remaining TTL expires while queued well before 60s queueTimeoutMs.
            BalanceContext shortTtlContext = fixture.context(997_003L, 50, 512L);
            shortTtlContext.getRequest().setExpectedMaxTtlMs(600L);
            shortTtlContext
                    .getRequest()
                    .setRequestReadyTimeMs(System.currentTimeMillis() - 450L);
            shortTtlContext.setSchedulingMetadata(
                    SchedulingMetadata.of(
                            50,
                            null,
                            config.queueScheduler()
                                    .resolveExpiresAtMs(
                                            shortTtlContext.getStartTime(),
                                            shortTtlContext.getRequest().getExpectedMaxTtlMs(),
                                            shortTtlContext.getRequest().getRequestReadyTimeMs()),
                            50));
            Response queuedExpiredResponse =
                    fixture.runtime.scheduler().submit(shortTtlContext).get(2, TimeUnit.SECONDS);
            assertFalse(queuedExpiredResponse.isSuccess());
            assertEquals(
                    org.flexlb.dao.loadbalance.StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(),
                    queuedExpiredResponse.getCode());
            assertEquals(
                    org.flexlb.dao.loadbalance.AdmissionRejectReason.RESOURCE_EXHAUSTED,
                    queuedExpiredResponse.getAdmissionRejectReason());

            fixture.runtime.scheduler().cancelRequest("997001", 0L, CancelReason.CLIENT_CANCELLED);
            assertFalse(occupant.get(2, TimeUnit.SECONDS).isSuccess());
        }
    }

    @Test
    @Timeout(15)
    void twoRoundVitAndPdSchedulingHonorsUpstreamExpectedMaxTtl() throws Exception {
        FlexlbConfig config = config();
        config.queueScheduler().setQueueTimeoutMs(60_000L);
        try (Fixture fixture =
                new Fixture(RoleType.DECODE, config, false, noOpCacheAwareService(), true)) {
            // 1. Generous TTL: Round 1 ViT and Round 2 PD both succeed when Decode is free.
            fixture.releaseCapacity();
            long generousNowMs = System.currentTimeMillis();
            BalanceContext round1Normal = fixture.context(997_101L, 50, 512L);
            round1Normal.getRequest().setVitRouteOnly(true);
            round1Normal.getRequest().setCacheAffinityKeys(List.of());
            round1Normal.getRequest().setExpectedMaxTtlMs(30_000L);
            round1Normal.getRequest().setRequestReadyTimeMs(generousNowMs);
            round1Normal.setSchedulingMetadata(
                    SchedulingMetadata.of(
                            50,
                            null,
                            config.queueScheduler()
                                    .resolveExpiresAtMs(
                                            round1Normal.getStartTime(), 30_000L, generousNowMs),
                            50));
            Response round1Ok =
                    fixture.runtime.scheduler().submit(round1Normal).get(2, TimeUnit.SECONDS);
            assertTrue(round1Ok.isSuccess());
            assertEquals(1, round1Ok.getServerStatus().size());
            assertEquals(RoleType.VIT, round1Ok.getServerStatus().getFirst().getRole());

            BalanceContext round2Normal = fixture.context(997_101L, 50, 512L);
            round2Normal.getRequest().setSelectedVit(round1Ok.getServerStatus().getFirst());
            round2Normal.getRequest().setExpectedMaxTtlMs(30_000L);
            round2Normal.getRequest().setRequestReadyTimeMs(generousNowMs);
            round2Normal.setSchedulingMetadata(
                    SchedulingMetadata.of(
                            50,
                            null,
                            config.queueScheduler()
                                    .resolveExpiresAtMs(
                                            round2Normal.getStartTime(), 30_000L, generousNowMs),
                            50));
            Response round2Ok =
                    fixture.runtime.scheduler().submit(round2Normal).get(2, TimeUnit.SECONDS);
            assertTrue(round2Ok.isSuccess());
            assertTrue(
                    round2Ok.getServerStatus().stream()
                            .anyMatch(status -> status.getRole() == RoleType.VIT));
            assertTrue(
                    round2Ok.getServerStatus().stream()
                            .anyMatch(status -> status.getRole() == RoleType.PREFILL));
            assertTrue(
                    round2Ok.getServerStatus().stream()
                            .anyMatch(status -> status.getRole() == RoleType.DECODE));

            // 2. Extreme expired TTL: Round 1 ViT terminates immediately before Round 2.
            long expiredReadyMs = System.currentTimeMillis() - 5_000L;
            BalanceContext round1Expired = fixture.context(997_102L, 50, 512L);
            round1Expired.getRequest().setVitRouteOnly(true);
            round1Expired.getRequest().setCacheAffinityKeys(List.of());
            round1Expired.getRequest().setExpectedMaxTtlMs(1L);
            round1Expired.getRequest().setRequestReadyTimeMs(expiredReadyMs);
            round1Expired.setSchedulingMetadata(
                    SchedulingMetadata.of(
                            50,
                            null,
                            config.queueScheduler()
                                    .resolveExpiresAtMs(
                                            round1Expired.getStartTime(), 1L, expiredReadyMs),
                            50));
            Response expiredResponse =
                    fixture.runtime.scheduler().submit(round1Expired).get(2, TimeUnit.SECONDS);
            assertFalse(expiredResponse.isSuccess());
            assertEquals(
                    org.flexlb.dao.loadbalance.StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(),
                    expiredResponse.getCode());
            assertEquals(
                    org.flexlb.dao.loadbalance.AdmissionRejectReason.RESOURCE_EXHAUSTED,
                    expiredResponse.getAdmissionRejectReason());
            assertEquals(RoleType.VIT, expiredResponse.getExhaustedRole());

            // 3. Saturate Decode: Round 1 ViT passes, Round 2 PD enters queue and expires early.
            fixture.runtime.applyStatus(
                    fixture.decodeStatus, statusResponse(RoleType.DECODE, 4L, true));
            var occupant = fixture.runtime.scheduler().submit(fixture.context(997_103L, 50, 512L));
            awaitDecodeBlockedQueue(fixture, "997103");

            long shortReadyMs = System.currentTimeMillis() - 450L;
            BalanceContext round1Short = fixture.context(997_104L, 50, 512L);
            round1Short.getRequest().setVitRouteOnly(true);
            round1Short.getRequest().setCacheAffinityKeys(List.of());
            round1Short.getRequest().setExpectedMaxTtlMs(600L);
            round1Short.getRequest().setRequestReadyTimeMs(shortReadyMs);
            round1Short.setSchedulingMetadata(
                    SchedulingMetadata.of(
                            50,
                            null,
                            config.queueScheduler()
                                    .resolveExpiresAtMs(
                                            round1Short.getStartTime(), 600L, shortReadyMs),
                            50));
            Response round1ShortOk =
                    fixture.runtime.scheduler().submit(round1Short).get(2, TimeUnit.SECONDS);
            assertTrue(round1ShortOk.isSuccess());

            BalanceContext round2Short = fixture.context(997_104L, 50, 512L);
            round2Short.getRequest().setSelectedVit(round1ShortOk.getServerStatus().getFirst());
            round2Short.getRequest().setExpectedMaxTtlMs(600L);
            round2Short.getRequest().setRequestReadyTimeMs(shortReadyMs);
            round2Short.setSchedulingMetadata(
                    SchedulingMetadata.of(
                            50,
                            null,
                            config.queueScheduler()
                                    .resolveExpiresAtMs(
                                            round2Short.getStartTime(), 600L, shortReadyMs),
                            50));
            Response round2Expired =
                    fixture.runtime.scheduler().submit(round2Short).get(2, TimeUnit.SECONDS);
            assertFalse(round2Expired.isSuccess());
            assertEquals(
                    org.flexlb.dao.loadbalance.StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(),
                    round2Expired.getCode());
            assertEquals(
                    org.flexlb.dao.loadbalance.AdmissionRejectReason.RESOURCE_EXHAUSTED,
                    round2Expired.getAdmissionRejectReason());

            fixture.runtime.scheduler().cancelRequest("997103", 0L, CancelReason.CLIENT_CANCELLED);
            assertFalse(occupant.get(2, TimeUnit.SECONDS).isSuccess());
        }
    }

    private static org.flexlb.cache.domain.CacheMatchResult localMatches(java.util.Map<String, Integer> matches) {
        var logical = new java.util.HashMap<String, org.flexlb.dao.cache.HostCacheMatch>();
        matches.forEach((key, count) -> logical.put(key.contains("@") ? key : key + "@0", org.flexlb.dao.cache.HostCacheMatch.local(count)));
        return new org.flexlb.cache.domain.CacheMatchResult(logical, org.flexlb.cache.domain.CacheMatchSource.LOCAL_SYNC, 0, 0);
    }

private static String prefillAddress(Response response) {
        return response.getServerStatus().stream()
                .filter(status -> status.getRole().supportsPrefill())
                .map(status -> status.getServerIp() + ":" + status.getHttpPort())
                .findFirst().orElseThrow();
    }
}
