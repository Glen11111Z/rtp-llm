package org.flexlb.service;

import org.flexlb.balance.scheduler.DefaultRouter;
import org.flexlb.balance.scheduler.RequestScheduler;
import org.flexlb.balance.scheduler.SchedulingTestConfig;
import org.flexlb.config.SchedulerConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.SchedulingMetadata;
import org.flexlb.dao.loadbalance.AdmissionRejectReason;
import org.flexlb.dao.loadbalance.Request;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.route.RoleType;
import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.concurrent.CompletableFuture;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

/**
 * Checks routing mode input requirements and preservation of the scheduler future.
 */
class RouteServiceTest {
    private final RequestScheduler scheduler = mock(RequestScheduler.class);
    private final TheoryCacheHitReporter reporter = mock(TheoryCacheHitReporter.class);
    private final RouteService service = new RouteService(scheduler, reporter);

    @Test
    void vitOnlyBypassesBatchPayloadValidationAndCacheReporting() {
        BalanceContext context = context(true);
        Response response = new Response();
        response.setSuccess(true);
        DefaultRouter router = mock(DefaultRouter.class);
        ReflectionTestUtils.setField(service, "router", router);
        when(router.routeVit(context)).thenReturn(response);

        assertSame(response, service.route(context).join());
        verify(router).routeVit(context);
        verifyNoInteractions(scheduler, reporter);
    }

    @Test
    void pdStillRequiresBatchPayload() {
        Response response = service.route(context(false)).join();
        assertEquals(StrategyErrorType.GENERATE_INPUT_REQUIRED.getErrorCode(), response.getCode());
        verifyNoInteractions(scheduler, reporter);
    }

    @Test
    void nonBatchPreservesSchedulerFutureAndReportsSuccessfulPd() {
        BalanceContext context = context(false);
        SchedulingTestConfig.useNonBatchDispatcher(context.getConfig());
        CompletableFuture<Response> future = new CompletableFuture<>();
        when(scheduler.submit(context)).thenReturn(future);

        assertSame(future, service.route(context));
        Response response = new Response();
        response.setSuccess(true);
        future.complete(response);

        assertSame(response, context.getResponse());
        verify(reporter).report(context);
    }

    @Test
    void vitOnlyRejectsImmediatelyWhenQueueDeadlineAlreadyExpired() {
        BalanceContext context = context(true);
        SchedulingTestConfig.useNonBatchDispatcher(context.getConfig());
        context.setSchedulingMetadata(
                SchedulingMetadata.of(50, null, System.currentTimeMillis() - 100L, 50));
        DefaultRouter router = mock(DefaultRouter.class);
        ReflectionTestUtils.setField(service, "router", router);

        Response response = service.route(context).join();

        assertFalse(response.isSuccess());
        assertEquals(StrategyErrorType.RESOURCE_EXHAUSTED.getErrorCode(), response.getCode());
        assertEquals(AdmissionRejectReason.RESOURCE_EXHAUSTED, response.getAdmissionRejectReason());
        assertEquals(RoleType.VIT, response.getExhaustedRole());
        verifyNoInteractions(router, scheduler, reporter);
    }

    @Test
    void vitOnlyInDirectModeRoutesEvenWithPastReadyTime() {
        BalanceContext context = context(true);
        context.getConfig().setScheduler(SchedulerConfig.direct());
        context.getRequest().setExpectedMaxTtlMs(1L);
        context.getRequest().setRequestReadyTimeMs(System.currentTimeMillis() - 5_000L);
        context.setSchedulingMetadata(SchedulingMetadata.of(50, null, Long.MAX_VALUE, 50));
        Response expected = new Response();
        expected.setSuccess(true);
        DefaultRouter router = mock(DefaultRouter.class);
        ReflectionTestUtils.setField(service, "router", router);
        when(router.routeVit(context)).thenReturn(expected);

        assertSame(expected, service.route(context).join());
        verify(router).routeVit(context);
        verifyNoInteractions(scheduler, reporter);
    }

    private static BalanceContext context(boolean vitOnly) {
        BalanceContext context = new BalanceContext(SchedulingTestConfig.batchConfig());
        Request request = new Request();
        request.setRequestId("918");
        request.setVitRouteOnly(vitOnly);
        context.setRequest(request);
        return context;
    }
}
