package org.flexlb.service.monitor;

import io.netty.channel.EventLoopGroup;
import org.flexlb.cache.telemetry.CacheMetricsReporter;
import org.flexlb.config.CacheMatchConfiguration;
import org.flexlb.dao.route.RoleType;
import org.flexlb.engine.grpc.client.EngineGrpcClient;
import org.flexlb.enums.FlexMetricType;
import org.flexlb.enums.FlexPriorityType;
import org.flexlb.metric.FlexMetricTags;
import org.flexlb.metric.FlexMonitor;
import org.flexlb.sync.status.WorkerDirectory;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import reactor.netty.resources.LoopResources;

import static org.flexlb.constant.MetricConstant.CACHE_AVAILABLE_KV_CACHE_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_MATCH_SELECTED_SOURCE_QPS;
import static org.flexlb.constant.MetricConstant.CACHE_TOTAL_KV_CACHE_TOKENS;
import static org.flexlb.constant.MetricConstant.CACHE_USED_KV_CACHE_RATIO;
import static org.flexlb.constant.MetricConstant.CACHE_USED_KV_CACHE_TOKENS;
import static org.flexlb.constant.MetricConstant.PREFILL_HOTSPOT_DECISION;
import static org.flexlb.constant.MetricConstant.PREFILL_SELECTED_ESTIMATED_TTFT_MS;
import static org.flexlb.constant.MetricConstant.PREFILL_SELECTED_EXECUTION_TIME_MS;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import org.flexlb.dao.master.WorkerStatus;
import org.mockito.Mockito;


/**
 * Checks selected Prefill estimate metrics and delivery-mode tags.
 */
@ExtendWith(MockitoExtension.class)
class EngineHealthReporterSelectionMetricTest {

    @Mock private FlexMonitor monitor;
    @Mock private CacheMetricsReporter cacheMetricsReporter;
    @Mock private CacheMatchConfiguration cacheMatchConfiguration;
    @Mock private EngineGrpcClient engineGrpcClient;
    @Mock private LoopResources loopResources;
    @Mock private EventLoopGroup serverWorker;
    @Mock private EventLoopGroup serverSelector;
    @Mock private EventLoopGroup grpcEventLoop;
    @Mock private WorkerDirectory workerDirectory;

    private EngineHealthReporter reporter;

    @BeforeEach
    void setUp() {
        when(loopResources.onServer(true)).thenReturn(serverWorker);
        when(loopResources.onServerSelect(true)).thenReturn(serverSelector);
        when(engineGrpcClient.getEventLoopGroup()).thenReturn(grpcEventLoop);
        reporter =
                new EngineHealthReporter(
                        monitor,
                        cacheMetricsReporter,
                        engineGrpcClient,
                        loopResources,
                        workerDirectory);
    }

    @Test
    void registersSelectedPrefillEstimateMetricsAsGauges() {
        reporter.init();

        verify(monitor)
                .register(
                        PREFILL_SELECTED_ESTIMATED_TTFT_MS,
                        FlexMetricType.GAUGE,
                        FlexPriorityType.PRECISE);
        verify(monitor)
                .register(
                        PREFILL_SELECTED_EXECUTION_TIME_MS,
                        FlexMetricType.GAUGE,
                        FlexPriorityType.PRECISE);
    }

    @Test
    void reportsSelectedPrefillEstimatesWithDeliveryMode() {
        reporter.reportPrefillSelectedEstimates(
                RoleType.PREFILL, "10.0.0.1:8080@0", "NON_BATCH", 1_250L, 400L);

        FlexMetricTags tags =
                FlexMetricTags.of(
                        "engineIp", "10.0.0.1:8080@0",
                        "role", "PREFILL",
                        "delivery_mode", "NON_BATCH");
        verify(monitor).report(PREFILL_SELECTED_ESTIMATED_TTFT_MS, tags, 1_250.0);
        verify(monitor).report(PREFILL_SELECTED_EXECUTION_TIME_MS, tags, 400.0);
    }

    @Test
    void decodeStatusReportsFreshKvCapacityWithoutCacheMetadata() {
        WorkerStatus worker = Mockito.mock(WorkerStatus.class);
        WorkerStatus.EngineObservation observation =
                Mockito.mock(WorkerStatus.EngineObservation.class);
        when(worker.committedEngineObservation()).thenReturn(observation);
        when(worker.pollHealth()).thenReturn(Mockito.mock(WorkerStatus.PollHealth.class));
        when(worker.getIp()).thenReturn("10.0.0.1");
        when(worker.getMetricIpPort()).thenReturn("10.0.0.1:8080");
        when(worker.getRole()).thenReturn(RoleType.DECODE);
        when(observation.role()).thenReturn(RoleType.DECODE);
        when(observation.totalKvCacheTokens()).thenReturn(100L);
        when(observation.availableKvCacheTokens()).thenReturn(40L, 20L);

        reporter.reportStatusCheckerSuccess(worker, null, 1, 0);
        reporter.reportStatusCheckerSuccess(worker, null, 2, 1);

        FlexMetricTags engine = FlexMetricTags.of("engineIp", "10.0.0.1", "role", "DECODE");
        verify(monitor).report(CACHE_AVAILABLE_KV_CACHE_TOKENS, engine, 40.0);
        verify(monitor).report(CACHE_AVAILABLE_KV_CACHE_TOKENS, engine, 20.0);
        verify(monitor).report(CACHE_USED_KV_CACHE_TOKENS, engine, 60.0);
        verify(monitor).report(CACHE_USED_KV_CACHE_TOKENS, engine, 80.0);
        verify(monitor, Mockito.times(2)).report(CACHE_TOTAL_KV_CACHE_TOKENS, engine, 100.0);
        verify(monitor).report(CACHE_USED_KV_CACHE_RATIO, engine, 60.0);
        verify(monitor).report(CACHE_USED_KV_CACHE_RATIO, engine, 80.0);
    }

    @Test
    void registersAndCountsSelectedCacheSources() {
        reporter.init();
        verify(monitor).register(CACHE_MATCH_SELECTED_SOURCE_QPS, FlexMetricType.QPS);
        reporter.reportSelectedCacheSource(RoleType.PREFILL, "LOCAL_SYNC");
        verify(monitor).report(CACHE_MATCH_SELECTED_SOURCE_QPS,
                FlexMetricTags.of("role", "PREFILL", "source", "LOCAL_SYNC"), 1.0);
    }

    @Test
    void registersAndReportsPrefillHotspotDecisionsForTheSourceWorker() {
        reporter.init();
        verify(monitor)
                .register(PREFILL_HOTSPOT_DECISION, FlexMetricType.QPS, FlexPriorityType.PRECISE);

        reporter.reportPrefillHotspotDecision("10.0.0.1", "FAILED", "BUDGET_EXHAUSTED");

        verify(monitor)
                .report(
                        PREFILL_HOTSPOT_DECISION,
                        FlexMetricTags.of(
                                "engineIp", "10.0.0.1",
                                "status", "FAILED",
                                "reason", "BUDGET_EXHAUSTED"),
                        1.0);
    }
}
