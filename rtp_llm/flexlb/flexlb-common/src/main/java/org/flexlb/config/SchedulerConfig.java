package org.flexlb.config;

import lombok.Getter;
import lombok.Setter;

/**
 * Scheduler mode, diagnostics and QUEUE-owned settings.
 */
@Getter
@Setter
public final class SchedulerConfig {
    private Type type = Type.QUEUE;

    /** Allocator sampling configuration for both scheduler modes. */
    private NettyMemoryReporterConfig nettyMemoryReporter = new NettyMemoryReporterConfig();

    /** Maximum time a request may remain owned by the QUEUE scheduler. */
    private long queueTimeoutMs = 60_000L;

    /** Maximum queue entries examined per candidate requested by the planner. */
    private double scanBudgetMultiplier = 2.0;

    private QueueOrderingConfig ordering = new QueueOrderingConfig();

    /** How queued requests form decision groups. */
    private DecisionPolicyConfig decision = new DecisionPolicyConfig();

    private PrefillQueueSheddingConfig prefillQueueShedding = new PrefillQueueSheddingConfig();

    /** Returns the policy used for both the eviction monitor and the queue deadline. */
    public PrefillQueueSheddingConfig activePrefillQueueShedding() {
        return prefillQueueShedding != null && prefillQueueShedding.isEnable() ? prefillQueueShedding : null;
    }

    public static SchedulerConfig direct() {
        SchedulerConfig config = new SchedulerConfig();
        config.type = Type.DIRECT;
        config.prefillQueueShedding = null;
        return config;
    }

    public long resolveExpiresAtMs(long admissionTimeMs) {
        return resolveExpiresAtMs(admissionTimeMs, 0L, 0L);
    }

    /**
     * Resolves the absolute QUEUE scheduling expiration in Unix epoch milliseconds.
     *
     * <p>When a positive upstream {@code expectedMaxTtlMs} is supplied, elapsed time since
     * {@code requestReadyTimeMs} is subtracted so upstream gateway/network dwell reduces the
     * remaining budget, clamped against negative clock skew and capped by the configured timeout.
     */
    public long resolveExpiresAtMs(
            long admissionTimeMs, long expectedMaxTtlMs, long requestReadyTimeMs) {
        // Shedding never extends the queue deadline: its hard wait cap also
        // tightens the absolute scheduling deadline for queued requests.
        long timeoutMs =
                activePrefillQueueShedding() == null
                        ? queueTimeoutMs
                        : Math.min(queueTimeoutMs, prefillQueueShedding.getMaxWaitMs());
        long configExpiresAtMs = addSaturating(admissionTimeMs, timeoutMs);
        if (expectedMaxTtlMs <= 0L) {
            return configExpiresAtMs;
        }
        long elapsedBeforeAdmissionMs =
                requestReadyTimeMs > 0L ? Math.max(0L, admissionTimeMs - requestReadyTimeMs) : 0L;
        long remainingExpectedMs = expectedMaxTtlMs - elapsedBeforeAdmissionMs;
        long expectedExpiresAtMs =
                remainingExpectedMs >= 0L
                        ? addSaturating(admissionTimeMs, remainingExpectedMs)
                        : addSaturating(requestReadyTimeMs, expectedMaxTtlMs);
        return Math.min(configExpiresAtMs, expectedExpiresAtMs);
    }

    private static long addSaturating(long baseMs, long deltaMs) {
        if (deltaMs <= 0L) {
            return baseMs;
        }
        return baseMs > Long.MAX_VALUE - deltaMs ? Long.MAX_VALUE : baseMs + deltaMs;
    }

    public enum Type {
        DIRECT,
        QUEUE
    }
}
