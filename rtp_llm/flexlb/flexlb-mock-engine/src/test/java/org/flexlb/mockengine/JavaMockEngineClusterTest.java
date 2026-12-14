package org.flexlb.mockengine;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.flexlb.engine.grpc.EngineRpcService;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.function.Predicate;

import static org.flexlb.mockengine.MockEngineTestSupport.batch;
import static org.flexlb.mockengine.MockEngineTestSupport.enqueue;
import static org.flexlb.mockengine.MockEngineTestSupport.input;
import static org.flexlb.mockengine.MockEngineTestSupport.slot;
import static org.flexlb.mockengine.MockEngineTestSupport.workerStatus;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

class JavaMockEngineClusterTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    @TempDir
    Path tempDir;

    private final ScheduledExecutorService scheduler = Executors.newScheduledThreadPool(2);

    @AfterEach
    void tearDown() throws InterruptedException {
        scheduler.shutdownNow();
        scheduler.awaitTermination(2, TimeUnit.SECONDS);
    }

    @Test
    void prefillFormulaUsesAllTasksInBatch() throws Exception {
        MockPerformanceModel model = model(
                "10 + 5*batchSize + 0.01*sum(computeTokens)", 1.0);
        MockLruBlockCache cache = new MockLruBlockCache(100);
        MockPerformanceModel.RequestShape first = model.shape(input(1, 100), cache);
        MockPerformanceModel.RequestShape second = model.shape(input(2, 100), cache);

        long singleMs = model.prefillMs(List.of(first));
        long batchMs = model.prefillMs(List.of(first, second));

        assertTrue(batchMs > singleMs,
                "batch duration must be computed from the complete task set");
    }

    @Test
    void ackIsImmediateWhileQueuedBatchTransitionsFromWaitingToRunningToFinished() throws Exception {
        JavaMockEngineCluster.FastRpcService service = service(model("180", 1.0));

        EngineRpcService.EnqueueBatchResponsePB firstAck = enqueue(
                service, batch(11, slot(0, input(1, 100), input(2, 200))));
        EngineRpcService.EnqueueBatchResponsePB secondAck = enqueue(
                service, batch(12, slot(0, input(3, 300), input(4, 400), input(5, 500))));

        assertEquals(2, firstAck.getSuccessesCount());
        assertEquals(3, secondAck.getSuccessesCount());

        EngineRpcService.WorkerStatusPB initial = awaitStatus(service,
                status -> status.getRunningTaskInfoCount() == 5
                        && status.getRunningQueryLen() == 2
                        && status.getWaitingQueryLen() == 3,
                1_000);
        assertEquals(0, initial.getFinishedTaskListCount());
        assertEquals(3, initial.getRunningTaskInfoList().stream()
                .filter(task -> task.getPhase() == EngineRpcService.TaskPhase.TASK_PHASE_RECEIVED)
                .count());
        assertTrue(initial.getRunningTaskInfoList().stream()
                .filter(task -> task.getBatchId() == 12)
                .allMatch(task -> task.getPhase() == EngineRpcService.TaskPhase.TASK_PHASE_RECEIVED));

        EngineRpcService.WorkerStatusPB secondRunning = awaitStatus(service,
                status -> status.getRunningTaskInfoCount() == 3
                        && status.getRunningQueryLen() == 3
                        && status.getWaitingQueryLen() == 0
                        && status.getFinishedTaskListCount() == 2,
                2_000);
        assertTrue(secondRunning.getRunningTaskInfoList().stream()
                .allMatch(task -> task.getBatchId() == 12));

        EngineRpcService.WorkerStatusPB finished = awaitStatus(service,
                status -> status.getRunningTaskInfoCount() == 0
                        && status.getFinishedTaskListCount() == 5,
                2_000);
        assertTrue(finished.getFinishedTaskListList().stream()
                .allMatch(task -> task.getExecutionTimeMs() == 180));
    }

    @Test
    void dpSlotsAreIndependentBatchesWithPerSlotExecutionTime() throws Exception {
        JavaMockEngineCluster.FastRpcService service = service(model("100*batchSize", 1.0));

        enqueue(service, batch(21,
                slot(0, input(1, 100)),
                slot(1, input(2, 100))));

        EngineRpcService.WorkerStatusPB finished = awaitStatus(service,
                status -> status.getFinishedTaskListCount() == 2,
                2_000);
        assertTrue(finished.getFinishedTaskListList().stream()
                .allMatch(task -> task.getExecutionTimeMs() == 100));
        assertEquals(List.of(0L, 1L), finished.getFinishedTaskListList().stream()
                .map(EngineRpcService.TaskInfoPB::getDpRank)
                .sorted()
                .toList());
    }

    private JavaMockEngineCluster.FastRpcService service(MockPerformanceModel model) {
        Map<Integer, JavaMockEngineCluster.FastRpcService> services = new ConcurrentHashMap<>();
        JavaMockEngineCluster.FastRpcService service = new JavaMockEngineCluster.FastRpcService(
                "prefill",
                EngineRpcService.RoleTypePB.ROLE_TYPE_PREFILL,
                61_000,
                services,
                scheduler,
                model,
                100,
                new JavaMockEngineCluster.ClusterStats());
        services.put(61_000, service);
        return service;
    }

    private MockPerformanceModel model(String formula, double sleepScale) throws Exception {
        return MockEngineTestSupport.performanceModel(tempDir, formula, sleepScale);
    }

    private static EngineRpcService.WorkerStatusPB awaitStatus(
            JavaMockEngineCluster.FastRpcService service,
            Predicate<EngineRpcService.WorkerStatusPB> predicate,
            long timeoutMs) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs);
        EngineRpcService.WorkerStatusPB last = null;
        while (System.nanoTime() < deadline) {
            last = workerStatus(service, 0);
            if (predicate.test(last)) {
                return last;
            }
            Thread.sleep(5);
        }
        fail("status condition not reached, last status=" + last);
        return last;
    }

    @Test
    void decodeMockEngineAcceptsCancelRpcInsteadOfReturningUnimplemented() throws Exception {
        MockPerformanceModel model = loadSimpleClusterModel();
        try (MockEngineTestCluster cluster = MockEngineTestCluster.create(model, 0, 1, 1)) {
            JavaMockEngineCluster.FastRpcService decode = cluster.decode(0);
            java.util.concurrent.atomic.AtomicReference<EngineRpcService.CancelResponsePB>
                    response = new java.util.concurrent.atomic.AtomicReference<>();
            java.util.concurrent.atomic.AtomicReference<Throwable> error =
                    new java.util.concurrent.atomic.AtomicReference<>();

            decode.cancel(
                    EngineRpcService.CancelRequestPB.newBuilder().setRequestId(42L).build(),
                    new io.grpc.stub.StreamObserver<EngineRpcService.CancelResponsePB>() {
                        @Override
                        public void onNext(EngineRpcService.CancelResponsePB value) {
                            response.set(value);
                        }

                        @Override
                        public void onError(Throwable t) {
                            error.set(t);
                        }

                        @Override
                        public void onCompleted() {}
                    });

            if (error.get() instanceof io.grpc.StatusRuntimeException statusErr) {
                org.junit.jupiter.api.Assertions.assertNotEquals(
                        io.grpc.Status.Code.UNIMPLEMENTED,
                        statusErr.getStatus().getCode(),
                        "Decode mock engine must accept Cancel RPC per model_rpc_service.proto instead of returning UNIMPLEMENTED");
            }
            org.junit.jupiter.api.Assertions.assertNull(
                    error.get(), "Decode Cancel RPC should return a CancelResponsePB");
        }
    }

    @Test
    void mockEnginePublishesBlockSizeInWorkerStatusAndPackedCacheKeyList() throws Exception {
        MockPerformanceModel model = loadSimpleClusterModel();
        try (MockEngineTestCluster cluster = MockEngineTestCluster.create(model, 0, 1, 1)) {
            JavaMockEngineCluster.FastRpcService prefill = cluster.prefill(0);

            java.util.concurrent.atomic.AtomicReference<EngineRpcService.WorkerStatusPB>
                    workerStatus = new java.util.concurrent.atomic.AtomicReference<>();
            prefill.getWorkerStatus(
                    EngineRpcService.StatusVersionPB.newBuilder()
                            .setLatestFinishedVersion(-1L)
                            .build(),
                    new io.grpc.stub.StreamObserver<EngineRpcService.WorkerStatusPB>() {
                        @Override
                        public void onNext(EngineRpcService.WorkerStatusPB value) {
                            workerStatus.set(value);
                        }

                        @Override
                        public void onError(Throwable t) {
                            throw new AssertionError(t);
                        }

                        @Override
                        public void onCompleted() {}
                    });
            assertTrue(
                    workerStatus.get().getBlockSize() > 0L,
                    "Mock engine WorkerStatusPB must populate block_size");

            java.lang.reflect.Field cacheField =
                    JavaMockEngineCluster.FastRpcService.class.getDeclaredField("cache");
            cacheField.setAccessible(true);
            MockLruBlockCache cache = (MockLruBlockCache) cacheField.get(prefill);
            MockLruBlockCache.BlockLease lease = cache.acquire(2, List.of(1001L, 1002L));
            cache.admit(lease, List.of(1001L, 1002L));
            cache.release(lease);

            java.util.concurrent.atomic.AtomicReference<EngineRpcService.CacheStatusPB> cacheStatus =
                    new java.util.concurrent.atomic.AtomicReference<>();
            prefill.getCacheStatus(
                    EngineRpcService.CacheVersionPB.newBuilder()
                            .setLatestCacheVersion(-1L)
                            .setNeedCacheKeys(true)
                            .build(),
                    new io.grpc.stub.StreamObserver<EngineRpcService.CacheStatusPB>() {
                        @Override
                        public void onNext(EngineRpcService.CacheStatusPB value) {
                            cacheStatus.set(value);
                        }

                        @Override
                        public void onError(Throwable t) {
                            throw new AssertionError(t);
                        }

                        @Override
                        public void onCompleted() {}
                    });
            assertTrue(
                    cacheStatus.get().getCacheKeyListCount() > 0,
                    "Mock engine CacheStatusPB must emit packed cache_key_list instead of only legacy cache_keys map");
        }
    }

    private MockPerformanceModel loadSimpleClusterModel() throws Exception {
        Path performance = tempDir.resolve("performance-" + System.nanoTime() + ".json");
        Path master = tempDir.resolve("master-" + System.nanoTime() + ".json");
        MAPPER.writeValue(
                performance.toFile(),
                Map.of(
                        "block_size",
                        1024,
                        "sleep_scale",
                        0.1,
                        "jitter_pct",
                        0.0,
                        "prefill",
                        Map.of("scale", 1.0),
                        "decode",
                        Map.of(
                                "scale",
                                1.0,
                                "tokens_per_step",
                                1.0,
                                "step_ms_by_batch",
                                List.of(List.of(1, 1.0)))));
        MockMasterConfig.writeWithPrefillExpression(master, "10 + computeTokens * 0.01");
        return MockPerformanceModel.load(performance.toString(), master.toString());
    }

}
