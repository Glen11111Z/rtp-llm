package org.flexlb.config;

import lombok.Getter;
import lombok.Setter;
import org.flexlb.enums.EngineType;

/**
 * Groups worker liveness polling and cache-status refresh policy.
 */
@Getter
@Setter
public final class WorkerRegistryConfig {

    private EngineType engineType = EngineType.LLM;

    private HealthConfig health = new HealthConfig();
    private CacheStatusConfig cacheStatus = new CacheStatusConfig();

    /**
     * Defines status polling, RPC timeout, stale-status and cleanup intervals in milliseconds.
     */
    @Getter
    @Setter
    public static final class HealthConfig {
        private long statusPollIntervalMs = 50;
        private long statusRpcTimeoutMs = 5000;
        private Long statusStaleAfterMs;

        @com.fasterxml.jackson.annotation.JsonIgnore
        public long staleTimeoutUs() {
            return statusStaleAfterMs == null ? Long.MAX_VALUE
                    : java.util.concurrent.TimeUnit.MILLISECONDS.toMicros(statusStaleAfterMs);
        }
        private long cleanupIntervalMs = 3000;
    }

    /**
     * Configures cache poll submission, adaptive refresh and local metadata diffs.
     */
    @Getter
    @Setter
    public static final class CacheStatusConfig {
        private int targetDiffSize = 30;
        private int diffParallelism = 16;
        private int pollExecutorThreads = 32;
        private int pollExecutorQueueCapacity = 15_000;
        private long minRefreshIntervalMs = 200;
        private long maxRefreshIntervalMs = 3000;
        private boolean fullSnapshotDebugMode;
    }
}
