package org.flexlb.balance.projection;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.OptionalLong;

/**
 * Immutable view of Prefill work which has crossed an endpoint lifecycle boundary.
 *
 * <p>Known request and batch work, plus detailed foreign engine tasks ({@link #foreignRequests()}),
 * are kept separate from detail-less {@link #unknownRequestCount()}. A committed batch whose repack
 * prediction is unavailable retains its request identities and carries an empty
 * {@link BatchWork#remainingWorkMs()}. Neither form of unknown work may be converted into fabricated
 * milliseconds by a load projection.
 */
public final class WorkSnapshot {
    private static final long[] EMPTY_LONGS = new long[0];
    private static final String[] EMPTY_STRINGS = new String[0];

    private final long capturedAtMs;

    private final List<RequestWork> requests;
    private final List<BatchWork> batches;
    private final List<ForeignWork> foreignRequests;

    private final long unknownRequestCount;
    private final long knownNonRunningWorkMs;

    private final long[] runningWorkMs;
    private final String[] requestIds;

    private final boolean unknownWork;
    private final boolean unmodeledBatchWork;

    private volatile PricedForeignWork pricedForeignWork;

    public WorkSnapshot(
            long capturedAtMs,
            List<RequestWork> requests,
            List<BatchWork> batches,
            long unknownRequestCount) {
        this(capturedAtMs, requests, batches, unknownRequestCount, List.of());
    }

    public WorkSnapshot(
            long capturedAtMs,
            List<RequestWork> requests,
            List<BatchWork> batches,
            long unknownRequestCount,
            List<ForeignWork> foreignRequests) {
        this.capturedAtMs = capturedAtMs;
        this.requests = List.copyOf(requests);
        this.batches = List.copyOf(batches);
        this.foreignRequests = List.copyOf(foreignRequests);
        if (unknownRequestCount < 0L) {
            throw new IllegalArgumentException("unknownRequestCount must be non-negative");
        }
        this.unknownRequestCount = unknownRequestCount;

        int runningCount = 0;
        int requestIdCount = this.requests.size();
        long nonRunningMs = 0L;
        boolean hasUnmodeledBatch = false;
        for (RequestWork request : this.requests) {
            if (request.phase() == Phase.ENGINE_RUNNING) {
                runningCount++;
            } else {
                nonRunningMs = saturatedAdd(nonRunningMs, request.remainingWorkMs());
            }
        }
        for (BatchWork batch : this.batches) {
            requestIdCount = Math.addExact(requestIdCount, batch.requestIds().size());
            if (batch.remainingWorkMs().isEmpty()) {
                hasUnmodeledBatch = true;
            } else if (batch.phase() == Phase.ENGINE_RUNNING) {
                runningCount++;
            } else {
                nonRunningMs = saturatedAdd(nonRunningMs, batch.remainingWorkMs().getAsLong());
            }
        }

        this.knownNonRunningWorkMs = nonRunningMs;
        this.runningWorkMs = runningCount == 0 ? EMPTY_LONGS : new long[runningCount];
        this.requestIds = requestIdCount == 0 ? EMPTY_STRINGS : new String[requestIdCount];
        this.unmodeledBatchWork = hasUnmodeledBatch;
        this.unknownWork = unknownRequestCount > 0L || hasUnmodeledBatch;
        int runningIndex = 0;
        int requestIdIndex = 0;
        for (RequestWork request : this.requests) {
            requestIds[requestIdIndex++] = request.requestId();
            if (request.phase() == Phase.ENGINE_RUNNING) {
                runningWorkMs[runningIndex++] = request.remainingWorkMs();
            }
        }
        for (BatchWork batch : this.batches) {
            for (String requestId : batch.requestIds()) {
                requestIds[requestIdIndex++] = requestId;
            }
            if (batch.phase() == Phase.ENGINE_RUNNING && batch.remainingWorkMs().isPresent()) {
                runningWorkMs[runningIndex++] = batch.remainingWorkMs().getAsLong();
            }
        }
        Arrays.sort(requestIds);
    }

    public long capturedAtMs() {
        return capturedAtMs;
    }

    public List<RequestWork> requests() {
        return requests;
    }

    public List<BatchWork> batches() {
        return batches;
    }

    public List<ForeignWork> foreignRequests() {
        return foreignRequests;
    }

    public long unknownRequestCount() {
        return unknownRequestCount;
    }

    public boolean containsRequest(String requestId) {
        return Arrays.binarySearch(requestIds, requestId) >= 0;
    }

    /**
     * Complete committed duration, absent when any work unit lacks a duration.
     */
    public OptionalLong totalRemainingWorkMs() {
        return hasUnknownWork() ? OptionalLong.empty() : OptionalLong.of(knownRemainingWorkMs());
    }

    public boolean hasUnknownWork() {
        return unknownWork;
    }

    public boolean hasUnmodeledBatchWork() {
        return unmodeledBatchWork;
    }

    /**
     * Sum of work units whose duration is known. Callers that require a complete
     * endpoint total must use {@link #totalRemainingWorkMs()}.
     */
    public long knownRemainingWorkMs() {
        long total = knownNonRunningWorkMs;
        for (long runningMs : runningWorkMs) {
            total = saturatedAdd(total, runningMs);
        }
        return total;
    }

    /** Complete preceding work at a later clock; only observed running work consumes time. */
    public OptionalLong totalRemainingWorkMsAt(long observedAtMs) {
        return hasUnknownWork()
                ? OptionalLong.empty()
                : OptionalLong.of(knownRemainingWorkMsAt(observedAtMs));
    }

    /** Known work rebased to a later planning clock without copying the snapshot. */
    public long knownRemainingWorkMsAt(long planningAtMs) {
        long elapsedMs = planningAtMs <= capturedAtMs ? 0L : planningAtMs - capturedAtMs;
        long total = knownNonRunningWorkMs;
        for (long runningMs : runningWorkMs) {
            long remaining = elapsedMs >= runningMs ? 0L : runningMs - elapsedMs;
            total = saturatedAdd(total, remaining);
        }
        return total;
    }

    /**
     * Detailed foreign engine work rebased to a later planning clock, reusing cached model pricing
     * on the immutable snapshot while {@code modelIdentity} stays identical.
     */
    public long foreignRemainingWorkMsAt(
            long planningAtMs, Object modelIdentity, ForeignDurationPricer pricer) {
        if (foreignRequests.isEmpty()) {
            return 0L;
        }
        Objects.requireNonNull(pricer, "pricer");
        PricedForeignWork priced = pricedForeignWork;
        if (priced == null || priced.modelIdentity() != modelIdentity) {
            priced = priceForeignWork(modelIdentity, pricer);
            pricedForeignWork = priced;
        }
        long total = priced.nonRunningMs();
        long[] runningAtCapture = priced.runningRemainingAtCaptureMs();
        if (runningAtCapture.length == 0) {
            return total;
        }
        long snapshotElapsedMs = planningAtMs <= capturedAtMs ? 0L : planningAtMs - capturedAtMs;
        for (long remainingAtCaptureMs : runningAtCapture) {
            long remaining =
                    snapshotElapsedMs >= remainingAtCaptureMs
                            ? 0L
                            : remainingAtCaptureMs - snapshotElapsedMs;
            total = saturatedAdd(total, remaining);
        }
        return total;
    }

    @Override
    public boolean equals(Object other) {
        if (this == other) {
            return true;
        }
        if (!(other instanceof WorkSnapshot that)) {
            return false;
        }
        return capturedAtMs == that.capturedAtMs
                && unknownRequestCount == that.unknownRequestCount
                && requests.equals(that.requests)
                && batches.equals(that.batches)
                && foreignRequests.equals(that.foreignRequests);
    }

    @Override
    public int hashCode() {
        return Objects.hash(capturedAtMs, requests, batches, foreignRequests, unknownRequestCount);
    }

    @Override
    public String toString() {
        return "WorkSnapshot[capturedAtMs="
                + capturedAtMs
                + ", requests="
                + requests
                + ", batches="
                + batches
                + ", foreignRequests="
                + foreignRequests
                + ", unknownRequestCount="
                + unknownRequestCount
                + ']';
    }

    private PricedForeignWork priceForeignWork(Object modelIdentity, ForeignDurationPricer pricer) {
        int size = foreignRequests.size();
        int runningCount = 0;
        for (int i = 0; i < size; i++) {
            if (foreignRequests.get(i).phase() == Phase.ENGINE_RUNNING) {
                runningCount++;
            }
        }
        long[] runningRemainingAtCaptureMs =
                runningCount == 0 ? EMPTY_LONGS : new long[runningCount];
        long nonRunningMs = 0L;
        int runningIndex = 0;
        for (int i = 0; i < size; i++) {
            ForeignWork foreign = foreignRequests.get(i);
            long predictedMs = pricer.estimateMs(foreign.seqLen(), foreign.hitCache());
            if (foreign.phase() == Phase.ENGINE_RUNNING) {
                long elapsed = foreign.runningElapsedMs();
                runningRemainingAtCaptureMs[runningIndex++] =
                        elapsed >= predictedMs ? 0L : predictedMs - elapsed;
            } else {
                nonRunningMs = saturatedAdd(nonRunningMs, predictedMs);
            }
        }
        return new PricedForeignWork(modelIdentity, nonRunningMs, runningRemainingAtCaptureMs);
    }

    private static long saturatedAdd(long left, long right) {
        return left > Long.MAX_VALUE - right ? Long.MAX_VALUE : left + right;
    }

    /**
     * Lifecycle phase visible to a projection. Only ENGINE_RUNNING consumes time.
     */
    public enum Phase {
        COMMITTED,
        ENGINE_QUEUED,
        ENGINE_RUNNING
    }

    /**
     * One individually delivered request, identified by request id.
     */
    public record RequestWork(String requestId, Phase phase, long remainingWorkMs) {

        public RequestWork {
            if (remainingWorkMs < 0L) {
                throw new IllegalArgumentException("remaining request work must be non-negative");
            }
        }
    }

    /**
     * One EnqueueBatch work unit, identified by batch id and its live members.
     */
    public record BatchWork(
            long batchId, List<String> requestIds, Phase phase, OptionalLong remainingWorkMs) {

        public BatchWork {
            requestIds = List.copyOf(requestIds);
            if (remainingWorkMs.isPresent() && remainingWorkMs.getAsLong() < 0L) {
                throw new IllegalArgumentException("remaining batch work must be non-negative");
            }
        }

        /** Convenience constructor for a batch with a known work estimate. */
        public BatchWork(long batchId, List<String> requestIds, Phase phase, long remainingWorkMs) {
            this(batchId, requestIds, phase, OptionalLong.of(remainingWorkMs));
        }
    }

    /**
     * One foreign request reported by the Engine with token lengths for TTFT projection.
     */
    public record ForeignWork(
            String requestId, Phase phase, long seqLen, long hitCache, long runningElapsedMs) {
        public ForeignWork {
            Objects.requireNonNull(requestId, "requestId");
            Objects.requireNonNull(phase, "phase");
            if (seqLen <= 0L) {
                throw new IllegalArgumentException("foreign seqLen must be positive");
            }
            if (hitCache < 0L || hitCache > seqLen) {
                throw new IllegalArgumentException("foreign hitCache must be in [0, seqLen]");
            }
            if (runningElapsedMs < 0L) {
                throw new IllegalArgumentException("foreign runningElapsedMs must be non-negative");
            }
        }
    }

    /**
     * Prices one detailed foreign request's total execution duration from its token counts.
     */
    @FunctionalInterface
    public interface ForeignDurationPricer {
        long estimateMs(long seqLen, long hitCache);
    }

    private record PricedForeignWork(
            Object modelIdentity, long nonRunningMs, long[] runningRemainingAtCaptureMs) {}
}
