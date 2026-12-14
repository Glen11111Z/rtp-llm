package org.flexlb.balance.scheduler;

import org.flexlb.balance.endpoint.DecodeEndpoint;
import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.prediction.DecodeCostFormula;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.dao.BalanceContext;
import org.flexlb.dao.loadbalance.Response;
import org.flexlb.dao.loadbalance.ServerStatus;
import org.flexlb.util.Prioritized;

import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicLong;
import org.flexlb.dao.route.RoleType;

import org.flexlb.config.VictimStage;

import org.flexlb.balance.strategy.PrefillTokenWorkload;

import org.flexlb.balance.strategy.DecodeSelector;

import org.flexlb.balance.delivery.RouteDispatchTiming;

import org.flexlb.balance.delivery.CapacityBoundary;


/**
 * A single inference request queued for a priority scheduling decision.
 *
 * <p>Extracted from {@link RequestScheduler} to reduce coupling
 * with {@link WorkerBatcher}. A decision group may be delivered through a
 * batch RPC or returned as individual route decisions.
 *
 * <p>Carries direct {@link PrefillEndpoint} / {@link DecodeEndpoint} references
 * so downstream operations (commit, rollback, ack) avoid repeated
 * {@code EndpointRegistry} lookups by ip+port.
 *
 */
public final class ScheduledRequest implements Prioritized {
    private static final AtomicLong ENQUEUE_SEQUENCE = new AtomicLong();

    private final BalanceContext ctx;
    private final CompletableFuture<Response> future;
    private final Response routeResponse;
    private final ServerStatus prefill;
    private final PrefillEndpoint prefillEp;
    private volatile DecodeBinding decodeBinding;

    private final long enqueuedAtMs;
    private final long enqueueSequence;
    private final long expiresAtMs;
    private final long hitCache;
    private final int maxInflightBatchesPerPrefillWorker;

    /**
     * Delivery-time ownership for NON_BATCH and BATCH client-route fallback. It has exactly one downstream owner:
     * this ACTIVE item until RouteDeliveryStrategy takes it, then the route
     * transaction. ACTIVE terminal paths take and close the same capability.
     */
    public ScheduledRequest(
            BalanceContext ctx,
            CompletableFuture<Response> future,
            Response routeResponse,
            ServerStatus prefill,
            ServerStatus decode,
            PrefillEndpoint prefillEp,
            DecodeEndpoint decodeEp,
            DecodeEndpoint.ReservationHandle decodeReservation,
            long enqueuedAtMs) {
        this(
                ctx,
                future,
                routeResponse,
                prefill,
                decode,
                prefillEp,
                decodeEp,
                decodeReservation,
                enqueuedAtMs,
                DecodeBinding.capture(ctx));
    }

    public ScheduledRequest(
            BalanceContext ctx,
            CompletableFuture<Response> future,
            Response routeResponse,
            ServerStatus prefill,
            ServerStatus decode,
            PrefillEndpoint prefillEp,
            DecodeEndpoint decodeEp,
            DecodeEndpoint.ReservationHandle decodeReservation,
            long enqueuedAtMs,
            DecodeBinding frozenDecode) {
        this(ctx, future, routeResponse, prefill, decode, prefillEp, decodeEp, decodeReservation, enqueuedAtMs, frozenDecode, null);
    }

    /** O(1) wire-size bound; grouping must not parse or copy GenerateInput payloads. */
    public long batchPayloadSizeUpperBound() {
        var input = ctx().getGenerateInputPb();
        // A queued PD request can be grouped before its Decode address is known.
        // Reserve space for a full-length DNS host (also covers IP literals).
        long decodeAddressBytes = decodeBinding().isDeferred()
                ? 64L + 255L : roleAddressSizeUpperBound(decode());
        // Input/external-input/DP-slot envelopes, priority and config length growth.
        // Charge a separate DP envelope per item, which also bounds mixed-DP batches.
        return (input == null ? 0L : input.size()) + 64L
                + roleAddressSizeUpperBound(prefill())
                + decodeAddressBytes;
    }

    // -- accessors --

    public BalanceContext ctx() {
        return ctx;
    }

    public ServerStatus prefill() {
        return prefill;
    }

    public ServerStatus decode() {
        return decodeBinding.status();
    }

    public CompletableFuture<Response> future() {
        return future;
    }

    public Response routeResponse() {
        return routeResponse;
    }

    public PrefillEndpoint prefillEp() {
        return prefillEp;
    }

    public DecodeEndpoint decodeEp() {
        return decodeBinding.endpoint();
    }

    public DecodeEndpoint.ReservationHandle decodeReservation() {
        return decodeBinding.reservation();
    }

    public DecodeBinding decodeBinding() {
        return decodeBinding;
    }

    public long enqueuedAtMs() {
        return enqueuedAtMs;
    }

    public long expiresAtMs() {
        return expiresAtMs;
    }

    public boolean requestExpired(long nowMs) {
        return expiresAtMs <= 0L || nowMs >= expiresAtMs;
    }

    public int maxInflightBatchesPerPrefillWorker() {
        return maxInflightBatchesPerPrefillWorker;
    }

    /**
     * Normalized request priority. Satisfies {@link Prioritized#priority()}
     * for the per-worker ordered active index.
     */
    @Override
    public int priority() {
        return decodeBinding.priority();
    }

    /**
     * Unique monotonic enqueue sequence used by FIFO and as the same-priority
     * tie-break in {@link org.flexlb.util.PriorityOrdering#STRICT}. A re-offer
     * keeps the original item and therefore the original queue position.
     */
    @Override
    public long enqueueSeq() {
        return enqueueSequence;
    }

    // -- derived accessors --

    public String requestId() {
        return decodeBinding.requestId();
    }

    /** Total sequence length of this request. */
    public long seqLen() {
        return decodeBinding.inputKvTokens();
    }

    /** Cache-hit tokens on the assigned prefill endpoint. */
    public long hitCache() {
        return hitCache;
    }

    private static long roleAddressSizeUpperBound(ServerStatus status) {
        if (status == null) {
            return 0L;
        }
        // Tags, lengths, enum, role name and two int32 ports fit in 64 bytes.
        // UTF-8 requires at most three bytes per Java UTF-16 code unit.
        String ip = status.getServerIp();
        return 64L + (ip == null ? 0L : 3L * ip.length());
    }

    /** Extract cache-hit length from a {@link ServerStatus} debug info. */
    private static long hitCacheOf(ServerStatus ss) {
        return ss != null && ss.getDebugInfo() != null ? ss.getDebugInfo().getHitCacheLen() : 0;
    }

    /**
     * Identifies the Decode ownership mode captured by a scheduled request.
     */
    public enum DecodeMode {
        IMMEDIATE,
        WAIT_AT_PLACEMENT,
        PREEMPT_AT_PLACEMENT;

        public static DecodeMode from(FlexlbConfig config) {
            if (config.isDirect()) {
                return IMMEDIATE;
            }
            return config.queueScheduler().getOrdering().preemptionPolicy().isPresent()
                    ? PREEMPT_AT_PLACEMENT
                    : WAIT_AT_PLACEMENT;
        }
    }

    /**
     * Request values frozen before selection.
     * inputKvTokens is max(0, seqLen). inputAndMaxOutputKvTokens is
     * inputKvTokens + max(0, maxNewTokens), saturated at Long.MAX_VALUE.
     * Neither value is an estimate of the actual generated output length.
     */
    public record DecodeBinding(
            ServerStatus status,
            DecodeEndpoint endpoint,
            DecodeEndpoint.ReservationHandle reservation,
            String requestId,
            int priority,
            long inputKvTokens,
            long inputAndMaxOutputKvTokens,
            DecodeEndpoint.AdmissionCapacity capacity,
            DecodeMode mode,
            DecodeCostFormula costFormula,
            DecodeSelector decodeSelector,
            String decodeGroup ) {
        public DecodeBinding {
            Objects.requireNonNull(capacity, "capacity");
            Objects.requireNonNull(mode, "mode");
            Objects.requireNonNull(costFormula, "costFormula");
            if (reservation != null && !Objects.equals(reservation.requestId(), requestId)) {
                throw new IllegalArgumentException("Decode reservation belongs to another request");
            }
        }

        public static DecodeBinding capture(BalanceContext context) {
            var request = Objects.requireNonNull(context.getRequest(), "request");
            var config = Objects.requireNonNull(context.getConfig(), "request config");
            var decode = config.getRouter().getRoles().getDecode();
            var availability = decode.getAvailability();
            long promptTokens = Math.max(0L, request.getSeqLen());
            long maxOutputTokens = Math.max(0L, request.getMaxNewTokens());
            long inputAndMaxOutputTokens =
                    promptTokens > Long.MAX_VALUE - maxOutputTokens
                            ? Long.MAX_VALUE
                            : promptTokens + maxOutputTokens;
            return new DecodeBinding(
                    null,
                    null,
                    null,
                    request.getRequestId(),
                    context.getPriority(),
                    promptTokens,
                    inputAndMaxOutputTokens,
                    new DecodeEndpoint.AdmissionCapacity(
                            availability.getMaxEngineRequests() == null
                                    ? 0L
                                    : availability.getMaxEngineRequests(),
                            availability.getMaxKvUsagePercent(), availability.getMaxRunningStreamSize() ),
                    DecodeMode.from(config),
                    decode.getCostEstimator().compiledFormula());
        }

        DecodeBinding bind(
                ServerStatus selectedStatus,
                DecodeEndpoint selectedEndpoint,
                DecodeEndpoint.ReservationHandle selectedReservation) {
            return new DecodeBinding(
                    selectedStatus,
                    selectedEndpoint,
                    selectedReservation,
                    requestId,
                    priority,
                    inputKvTokens,
                    inputAndMaxOutputKvTokens,
                    capacity,
                    mode,
                    costFormula, decodeSelector, decodeGroup);
        }

        /** Absence is a topology choice; a partial binding is still an error. */
        boolean isAbsent() {
            return decodeSelector == null && status == null && endpoint == null && reservation == null;
        }
    
boolean isDeferred() {
            return decodeSelector != null && endpoint == null;
        }

DecodeBinding defer(DecodeSelector selector, String group) {
            return new DecodeBinding(null, null, null, requestId, priority, inputKvTokens,
                    inputAndMaxOutputKvTokens, capacity, mode, costFormula,
                    Objects.requireNonNull(selector, "Decode selector"), group);
        }

public DecodeBinding(ServerStatus status, DecodeEndpoint endpoint,
                             DecodeEndpoint.ReservationHandle reservation,
                             String requestId, int priority, long hardKvTokens, long expectedKvTokens,
                             DecodeEndpoint.AdmissionCapacity capacity, DecodeMode mode,
                             DecodeCostFormula costFormula) {
            this(status, endpoint, reservation, requestId, priority, hardKvTokens,
                    expectedKvTokens, capacity, mode, costFormula, null, null);
        }
}

void recordCapacityWait(RoleType role) { capacityWaitRole = role; }

RoleType capacityWaitRole() { return capacityWaitRole; }

public PrefillTokenWorkload.Reservation prefillTokenReservation() { return prefillTokenReservation; }

public RouteDispatchTiming dispatchTiming() { return dispatchTiming; }

ScheduledRequest(BalanceContext ctx,
                     CompletableFuture<Response> future,
                     Response routeResponse,
                     ServerStatus prefill,
                     ServerStatus decode,
                     PrefillEndpoint prefillEp,
                     DecodeEndpoint decodeEp,
                     DecodeEndpoint.ReservationHandle decodeReservation,
                     long enqueuedAtMs,
                     DecodeBinding frozenDecode,
                     PrefillTokenWorkload.Reservation prefillTokenReservation) {
        this.ctx = Objects.requireNonNull(ctx, "ctx");
        this.future = future;
        this.routeResponse = routeResponse;
        this.prefill = prefill;
        this.prefillEp = prefillEp;
        this.decodeBinding = frozenDecode.bind(decode, decodeEp, decodeReservation);
        assignQueueSequence(ctx);
        if (ctx.getFirstWorkerEnqueueTime() == 0L) {
            ctx.setFirstWorkerEnqueueTime(enqueuedAtMs);
        }
        this.enqueuedAtMs = ctx.getFirstWorkerEnqueueTime();
        this.enqueueSequence = ctx.getWorkerEnqueueSequence();
        this.expiresAtMs = ctx.getRequestExpiresAtMs();
        this.hitCache = hitCacheOf(prefill);
        FlexlbConfig schedulingConfig =
                Objects.requireNonNull(ctx.getConfig(), "request scheduling config");
        this.maxInflightBatchesPerPrefillWorker =
                schedulingConfig.getDispatcher().getType() == DispatcherConfig.Type.NON_BATCH
                        ? 0
                        : schedulingConfig.getDispatcher().getMaxInflightPerPrefillWorker();
        this.prefillTokenReservation = prefillTokenReservation;
        this.dispatchTiming = schedulingConfig.isSingleDecision()
                && schedulingConfig.getDispatcher().getType() == DispatcherConfig.Type.NON_BATCH ? new RouteDispatchTiming() : null;
    }

static void assignQueueSequence(BalanceContext ctx) {
        if (ctx.getWorkerEnqueueSequence() == 0L) {
            ctx.setWorkerEnqueueSequence(ENQUEUE_SEQUENCE.incrementAndGet());
        }
    }

void finishDecodePreemption(DecodePreemptionWait wait) {
        pendingDecodePreemption = null;
        wait.finish();
    }

DecodePreemptionWait beginDecodePreemption() {
        DecodePreemptionWait wait = new DecodePreemptionWait();
        pendingDecodePreemption = wait;
        return wait;
    }

DecodePreemptionWait pendingDecodePreemption() { return pendingDecodePreemption; }

boolean allowsDecodeEnginePreemption() {
        return decodeBinding().mode() == DecodeMode.PREEMPT_AT_PLACEMENT
                && ctx.getConfig().queueScheduler().getOrdering().preemptionPolicy().map(policy -> policy.allows(VictimStage.DECODE_ENGINE_OWNED)).orElse(false);
    }

static final class DecodePreemptionWait implements CapacityBoundary.Availability {
        private volatile boolean finished;
        private volatile Runnable listener;
        @Override public boolean isAvailable() { return finished; }
        @Override public void addListener(Runnable listener) { this.listener = listener; }
        @Override public void removeListener(Runnable listener) { this.listener = null; }
        private void finish() {
            finished = true;
            Runnable subscribed = listener;
            if (subscribed != null) { subscribed.run(); }
        }
    }

private volatile DecodePreemptionWait pendingDecodePreemption;

private final PrefillTokenWorkload.Reservation prefillTokenReservation;

private final RouteDispatchTiming dispatchTiming;

private volatile RoleType capacityWaitRole;

Response deliveryResponse(boolean enqueuedByMaster) {
        Response result = Response.buildSuccessResponse(routeResponse, enqueuedByMaster);
        var binding = decodeBinding;
        if (binding.decodeSelector() != null) {
            addSelectedDecode(result, Objects.requireNonNull(binding.status(), "Decode must be bound before delivery"));
        }
        return result;
    }

private static void addSelectedDecode(Response result, ServerStatus status) {
        var roles = result.getServerStatus();
        // Keep the public selection order (a preselected VIT may precede the PD pair).
        int index = 0;
        while (index < roles.size() && !roles.get(index).getRole().supportsPrefill()) { index++; }
        if (index < roles.size() && roles.get(index).getRole() == RoleType.PDFUSION) { index++; }
        roles.add(index, ServerStatus.copyOf(status));
    }

void commitDecodeBinding(ScheduledRequest.DecodeBinding selected) {
        decodeBinding = selected;
    }

public boolean decodeReadyForDispatch() {
        return decodeBinding.isAbsent() || decodeBinding.endpoint() == null
                || decodeBinding.endpoint().shouldRetryDispatch(requestId(), decodeBinding.capacity());
    }
}
