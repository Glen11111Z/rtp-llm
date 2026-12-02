package org.flexlb.dispatcher;

import org.flexlb.util.Logger;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.core.io.buffer.DataBuffer;
import org.springframework.http.HttpMethod;
import org.springframework.http.client.reactive.ClientHttpRequest;
import org.springframework.stereotype.Component;
import org.springframework.web.reactive.function.BodyInserter;
import org.springframework.web.reactive.function.BodyInserters;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.server.ServerRequest;
import org.springframework.web.reactive.function.server.ServerResponse;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

import java.net.URI;
import java.time.Duration;
import java.util.concurrent.atomic.AtomicBoolean;

@Component
@ConditionalOnProperty(prefix = "dispatch", name = "fe-pool-service-id")
public class PassthroughClient {
    private static final Duration STREAM_IDLE_TIMEOUT = Duration.ofMinutes(10);
    private final WebClient webClient;
    private final FePool fePool;
    private final DispatcherMetricsReporter metricsReporter;
    private final DispatchConfig cfg;
    private DispatchTargetAllocator targetAllocator;

    @Autowired
    void setTargetAllocator(DispatchTargetAllocator targetAllocator) {
        this.targetAllocator = targetAllocator;
    }

    public PassthroughClient(@Qualifier("dispatcherPassthroughWebClient") WebClient webClient,
                             FePool fePool, DispatcherMetricsReporter metricsReporter, DispatchConfig cfg) {
        this.webClient = webClient.mutate()
                .filter((request, next) -> next.exchange(request)
                        .timeout(Duration.ofMillis(cfg.getBatchTimeoutMs())))
                .build();
        this.fePool = fePool;
        this.metricsReporter = metricsReporter;
        this.cfg = cfg;
    }

    public Mono<ServerResponse> forward(ServerRequest request) {
        return forward(request, BodyInserters.fromDataBuffers(request.bodyToFlux(DataBuffer.class)));
    }

    public Mono<ServerResponse> forward(ServerRequest request, byte[] body) {
        return forward(request, BodyInserters.fromValue(body));
    }

    // Acquire and consume the FE response in the same write subscription. exchangeToMono
    // handles release; an unwritten ServerResponse owns no connection or upstream buffers.
    private Mono<ServerResponse> forward(ServerRequest request,
                                         BodyInserter<?, ? super ClientHttpRequest> body) {
        String path = request.uri().getRawPath().substring("/dispatcher".length());
        String fePath = path.isEmpty() ? "/" : path;
        String query = request.uri().getRawQuery();
        long start = System.currentTimeMillis();
        AtomicBoolean reported = new AtomicBoolean();
        boolean adaptiveChat = cfg.getTargetSelection() == DispatchConfig.TargetSelection.LEAST_ACTIVE
                && request.method() == HttpMethod.POST && "/v1/chat/completions".equals(fePath);
        return ServerResponse.ok().build((exchange, context) -> {
            // Keep the lease around the write subscription, not the response headers or
            // ServerResponse construction. This includes downstream backpressure and SSE cancellation.
            Mono<Void> forwarding = adaptiveChat
                    ? Mono.using(() -> targetAllocator.acquire(false), assignment -> forwardTo(
                            assignment.feUrl(), fePath, query, request, body, exchange, reported, start),
                            DispatchAssignment::close, true)
                    : Mono.fromSupplier(fePool::next).flatMap(host -> forwardTo(
                            host, fePath, query, request, body, exchange, reported, start));
            return forwarding.onErrorResume(error -> {
                if (exchange.getResponse().isCommitted()) {
                    return Mono.error(error);
                }
                int status = error instanceof DispatchTargetUnavailableException ? 503 : 502;
                Logger.warn("passthrough forward failed: path={}, err={}", fePath, error.toString());
                if (!reported.get()) {
                    report(fePath, status, start);
                }
                exchange.getResponse().getHeaders().clear();
                return DispatcherResponses.error(status, "passthrough_failed", "upstream request failed")
                        .flatMap(response -> response.writeTo(exchange, context));
            });
        });
    }

    /** One unchanged HTTP exchange; the Chat branch only changes FE placement and ownership. */
    private Mono<Void> forwardTo(String host, String fePath, String query, ServerRequest request,
                                  BodyInserter<?, ? super ClientHttpRequest> body, ServerWebExchange exchange,
                                  AtomicBoolean reported, long start) {
        return webClient.method(request.method())
                .uri(URI.create(host + fePath + (query == null ? "" : "?" + query)))
                .headers(h -> DispatcherHeaders.copyEndToEnd(
                        request.headers().asHttpHeaders(), h, DispatcherHeaders.TO_FE_SKIP))
                .body(body).exchangeToMono(response -> {
                    exchange.getResponse().setRawStatusCode(response.rawStatusCode());
                    DispatcherHeaders.copyEndToEnd(response.headers().asHttpHeaders(),
                            exchange.getResponse().getHeaders(), DispatcherHeaders.HOP_BY_HOP);
                    reported.set(true);
                    report(fePath, response.rawStatusCode(), start);
                    return exchange.getResponse().writeWith(response.bodyToFlux(DataBuffer.class)
                            .timeout(STREAM_IDLE_TIMEOUT));
                });
    }

    private void report(String path, int status, long start) {
        try {
            metricsReporter.reportRequest("passthrough", BatchEndpointSpec.BY_PATH.containsKey(path) ? path : "other",
                    status, System.currentTimeMillis() - start);
        } catch (RuntimeException error) {
            Logger.warn("passthrough metric failed: {}", error.toString());
        }
    }
}
