package org.flexlb.dispatcher;

import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.SocketPolicy;
import org.flexlb.balance.strategy.BackendCandidateProvider;
import org.flexlb.consistency.LBStatusConsistencyService;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.core.io.buffer.DataBufferUtils;
import org.springframework.http.HttpMethod;
import org.springframework.http.client.reactive.ReactorClientHttpConnector;
import org.springframework.mock.http.server.reactive.MockServerHttpRequest;
import org.springframework.mock.web.server.MockServerWebExchange;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.server.HandlerStrategies;
import org.springframework.web.reactive.function.server.RouterFunctions;
import org.springframework.web.reactive.function.server.ServerRequest;
import reactor.core.publisher.Mono;
import reactor.core.publisher.Sinks;
import reactor.netty.http.client.HttpClient;
import reactor.netty.resources.ConnectionProvider;

import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verifyNoInteractions;

/** Real HTTP tests of Chat assignment through complete downstream response consumption. */
@Timeout(15)
class ChatLeastActiveTest {
    @Test
    void roundRobinChatRetainsTheOriginalPathWithoutAdaptiveAccounting() {
        PassthroughClient proxy = proxy(List.of(url(fe)));
        cfg.setTargetSelection(DispatchConfig.TargetSelection.ROUND_ROBIN);
        fe.enqueue(new MockResponse().setBody("original"));
        MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest.post(CHAT).body("{}"));
        AtomicReference<Long> active = new AtomicReference<>();
        exchange.getResponse().setWriteHandler(body -> body.doOnNext(buffer -> {
            active.set(DispatcherTestSupport.activeTotal(tracker));
            DataBufferUtils.release(buffer);
        }).then());
        handle(proxy, exchange).block(Duration.ofSeconds(5));
        assertEquals(0L, active.get());
        verifyNoInteractions(backends);
    }

    @Test
    void delayedSseBodyOutlivesHeadersTimeout() {
        cfg.setBatchTimeoutMs(400);
        PassthroughClient proxy = proxy(List.of(url(fe)));
        fe.enqueue(new MockResponse().setHeader("Content-Type", "text/event-stream")
                .setBody("data: final\n\n").setBodyDelay(700, TimeUnit.MILLISECONDS));
        MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest.post(CHAT).body("{\"stream\":true}"));
        handle(proxy, exchange).block(Duration.ofSeconds(5));
        assertEquals(200, exchange.getResponse().getRawStatusCode());
        assertEquals("data: final\n\n", exchange.getResponse().getBodyAsString().block());
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }

    @Test
    void upstreamBodyDisconnectReleasesLeaseAfterPartialOutput() {
        PassthroughClient proxy = proxy(List.of(url(fe)));
        fe.enqueue(new MockResponse().setHeader("Content-Type", "text/event-stream")
                .setBody("data: fragment\n\n".repeat(8192)).setSocketPolicy(SocketPolicy.DISCONNECT_DURING_RESPONSE_BODY));
        MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest.post(CHAT).body("{\"stream\":true}"));
        AtomicInteger active = new AtomicInteger();
        AtomicReference<Throwable> failure = new AtomicReference<>();
        exchange.getResponse().setWriteHandler(body -> body.doOnNext(buffer -> {
            active.set((int) DispatcherTestSupport.activeTotal(tracker));
            DataBufferUtils.release(buffer);
        }).then());
        handle(proxy, exchange).onErrorResume(error -> {
            failure.set(error);
            return Mono.empty();
        }).block(Duration.ofSeconds(5));
        assertNotNull(failure.get());
        assertEquals(1, active.get());
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }

    private static final String CHAT = "/dispatcher/v1/chat/completions";
    private final MockWebServer fe = new MockWebServer();
    private final ConnectionProvider connections = ConnectionProvider.builder("chat-least-active").build();
    private final DispatchConfig cfg = new DispatchConfig();
    private final DispatchLoadTracker tracker = new DispatchLoadTracker();
    private final BackendCandidateProvider backends = mock(BackendCandidateProvider.class);
    private FePool pool;
    private DispatchTargetAllocator allocator;

    private PassthroughClient proxy(List<String> hosts) {
        cfg.setFeAllocation(DispatchConfig.FeAllocation.LOCAL);
        cfg.setTargetSelection(DispatchConfig.TargetSelection.LEAST_ACTIVE);
        cfg.setDiscoveryFailureGraceMs(0);
        pool = DispatcherTestSupport.fePool(hosts, cfg);
        allocator = new DispatchTargetAllocator(pool, backends, tracker, cfg, mock(LBStatusConsistencyService.class));
        PassthroughClient proxy = new PassthroughClient(WebClient.builder().clientConnector(
                new ReactorClientHttpConnector(HttpClient.create(connections))).build(), pool,
                DispatcherTestSupport.noopMetrics(), cfg);
        proxy.setTargetAllocator(allocator);
        return proxy;
    }

    private String url(MockWebServer server) { return server.url("/").toString().replaceAll("/$", ""); }

    private Mono<Void> handle(PassthroughClient proxy, MockServerWebExchange exchange) {
        return RouterFunctions.toHttpHandler(RouterFunctions.route().POST("/dispatcher/**", proxy::forward).build())
                .handle(exchange.getRequest(), exchange.getResponse());
    }

    @AfterEach
    void close() throws Exception {
        if (pool != null) { pool.close(); }
        connections.disposeLater().block(Duration.ofSeconds(5));
        fe.shutdown();
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void holdsAssignmentUntilEntireBodyIsConsumedWithoutRewritingMessages(boolean stream) throws Exception {
        String body = "{\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}],\"stream\":" + stream + "}";
        String response = stream ? "data: {\"delta\":\"好\"}\n\ndata: [DONE]\n\n" : "{\"choices\":[{\"message\":{\"content\":\"好\"}}]}";
        fe.enqueue(new MockResponse().setHeader("Content-Type", stream ? "text/event-stream" : "application/json")
                .setBody(response));
        PassthroughClient proxy = proxy(List.of(url(fe)));
        MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest.method(HttpMethod.POST, URI.create(CHAT + "?x=a%2Fb"))
                .header("Authorization", "Bearer caller").header(DispatcherHeaders.TRUSTED_ROUTING_HEADER, "forged")
                .body(body));
        Sinks.Empty<Void> finishWriting = Sinks.empty();
        CountDownLatch bodyRead = new CountDownLatch(1);
        StringBuilder received = new StringBuilder();
        AtomicInteger activeWhileWriting = new AtomicInteger();
        exchange.getResponse().setWriteHandler(buffers -> buffers.doOnNext(buffer -> {
            received.append(buffer.toString(StandardCharsets.UTF_8));
            activeWhileWriting.set((int) DispatcherTestSupport.activeTotal(tracker));
            DataBufferUtils.release(buffer);
        }).then(Mono.defer(() -> { bodyRead.countDown(); return finishWriting.asMono(); })));
        var pending = handle(proxy, exchange).toFuture();
        try {
            assertTrue(bodyRead.await(5, TimeUnit.SECONDS));
            assertEquals(1, activeWhileWriting.get());
            assertEquals(1, DispatcherTestSupport.activeTotal(tracker));
            assertEquals(response, received.toString());
            var forwarded = fe.takeRequest(2, TimeUnit.SECONDS);
            assertNotNull(forwarded);
            assertEquals(body, forwarded.getBody().readUtf8());
            assertEquals("/v1/chat/completions?x=a%2Fb", forwarded.getPath());
            assertEquals("Bearer caller", forwarded.getHeader("Authorization"));
            org.junit.jupiter.api.Assertions.assertNull(forwarded.getHeader(DispatcherHeaders.TRUSTED_ROUTING_HEADER));
            finishWriting.tryEmitEmpty();
            pending.get(5, TimeUnit.SECONDS);
            assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
            verifyNoInteractions(backends); // Even when preAssignBe=true, Chat never obtains a BE lease.
        } finally { pending.cancel(true); }
    }

    @Test
    void skipsBusyFeAndSharesCountsWithRawAssignments() throws Exception {
        try (MockWebServer other = new MockWebServer()) {
            PassthroughClient proxy = proxy(List.of(url(fe), url(other)));
            try (var busy = allocator.acquire(false)) {
                MockWebServer idle = busy.feUrl().equals(url(fe)) ? other : fe;
                idle.enqueue(new MockResponse().setBody("ok"));
                MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest.post(CHAT).body("{}"));
                handle(proxy, exchange).block(Duration.ofSeconds(5));
                assertEquals("ok", exchange.getResponse().getBodyAsString().block());
                assertEquals(1, idle.getRequestCount());
                assertEquals(1, DispatcherTestSupport.activeTotal(tracker));
            }
            assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
        }
    }

    @Test
    void cancellationAfterFirstSseChunkReleasesLease() throws Exception {
        PassthroughClient proxy = proxy(List.of(url(fe)));
        fe.enqueue(new MockResponse().setHeader("Content-Type", "text/event-stream")
                .setBody("data: first\n\ndata: " + "later".repeat(64) + "\n\n").throttleBody(32, 1, TimeUnit.SECONDS));
        MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest.post(CHAT).body("{\"stream\":true}"));
        CountDownLatch firstChunk = new CountDownLatch(1);
        exchange.getResponse().setWriteHandler(body -> body.doOnNext(buffer -> {
            DataBufferUtils.release(buffer);
            firstChunk.countDown();
        }).then());
        var pending = handle(proxy, exchange).subscribe();
        try {
            assertTrue(firstChunk.await(5, TimeUnit.SECONDS));
            assertEquals(1, DispatcherTestSupport.activeTotal(tracker));
        } finally { pending.dispose(); }
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }

    @ParameterizedTest
    @ValueSource(ints = {400, 500})
    void httpErrorsKeepStatusAndReleaseLease(int status) {
        fe.enqueue(new MockResponse().setResponseCode(status).setBody("failure"));
        PassthroughClient proxy = proxy(List.of(url(fe)));
        MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest.post(CHAT).body("{}"));
        handle(proxy, exchange).block(Duration.ofSeconds(5));
        assertEquals(status, exchange.getResponse().getRawStatusCode());
        assertEquals("failure", exchange.getResponse().getBodyAsString().block());
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }

    @Test
    void headersTimeoutAndEmptyPoolReleaseOrAvoidAssignment() {
        cfg.setBatchTimeoutMs(100);
        PassthroughClient proxy = proxy(List.of(url(fe)));
        fe.enqueue(new MockResponse().setSocketPolicy(SocketPolicy.NO_RESPONSE));
        MockServerWebExchange timedOut = MockServerWebExchange.from(MockServerHttpRequest.post(CHAT).body("{}"));
        handle(proxy, timedOut).block(Duration.ofSeconds(5));
        assertEquals(502, timedOut.getResponse().getRawStatusCode());
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
        pool.update(List.of());
        MockServerWebExchange empty = MockServerWebExchange.from(MockServerHttpRequest.post(CHAT).body("{}"));
        handle(proxy, empty).block(Duration.ofSeconds(5));
        assertEquals(503, empty.getResponse().getRawStatusCode());
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }

    @Test
    void responseNotWrittenAndNonChatPassthroughDoNotAcquireAdaptiveLease() throws Exception {
        PassthroughClient proxy = proxy(List.of(url(fe)));
        MockServerWebExchange unwritten = MockServerWebExchange.from(MockServerHttpRequest.post(CHAT).body("{}"));
        proxy.forward(ServerRequest.create(unwritten, HandlerStrategies.withDefaults().messageReaders())).block();
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
        assertEquals(0, fe.getRequestCount());
        fe.enqueue(new MockResponse().setBody("embedding"));
        MockServerWebExchange embedding = MockServerWebExchange.from(MockServerHttpRequest.post("/dispatcher/v1/embeddings").body("{}"));
        AtomicReference<Long> active = new AtomicReference<>();
        embedding.getResponse().setWriteHandler(body -> body.doOnNext(buffer -> {
            active.set(DispatcherTestSupport.activeTotal(tracker));
            DataBufferUtils.release(buffer);
        }).then());
        handle(proxy, embedding).block(Duration.ofSeconds(5));
        assertEquals(0L, active.get());
    }
}
