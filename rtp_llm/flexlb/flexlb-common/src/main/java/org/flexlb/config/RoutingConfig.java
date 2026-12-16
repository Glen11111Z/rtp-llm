package org.flexlb.config;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonSetter;
import lombok.AccessLevel;
import lombok.Getter;
import lombok.Setter;
import org.flexlb.balance.prediction.DecodeCostFormula;

/**
 * Groups role-selection policies and the traffic rules used to choose a routing group.
 */
@Getter
@Setter
public final class RoutingConfig {

    /** Multiplicative scale for all percentage-valued routing settings. */
    public static final double PERCENTAGE_SCALE = 100.0;

    private int batchScheduleMaxCount = 1000;
    private volatile TrafficPolicyConfig groupSelector;
    private RolesConfig roles = new RolesConfig();

    /**
     * Holds the independent Prefill, Decode and ViT selection policies.
     */
    @Getter
    @Setter
    public static final class RolesConfig {
        private PrefillConfig prefill = new PrefillConfig();
        private DecodeConfig decode = new DecodeConfig();
        private VitConfig vit = new VitConfig();
    }

    /**
     * Controls whether new ViT routes prefer cached media within the allowed load gap.
     */
    @Getter
    @Setter
    public static final class VitConfig {
        public static final long DEFAULT_MAX_EXTRA_INFLIGHT_INPUTS = 32L;

        private boolean cacheAffinityEnabled = true;

        private long loadMaxAgeMs = 5_000L;

        /** How many more in-flight media inputs the best cache match may have. */
        private long maxExtraInflightInputs = DEFAULT_MAX_EXTRA_INFLIGHT_INPUTS;
    }

    /**
     * Configures execution-time estimation and bounded cache-affinity preference.
     */
    @Getter
    @Setter
    public static final class PrefillConfig {
        private ExecutionTimeEstimatorConfig executionTimeEstimator =
                new ExecutionTimeEstimatorConfig();
        private CacheAffinityConfig cacheAffinity = new CacheAffinityConfig();
    
private HotspotReleaseConfig hotspotRelease = new HotspotReleaseConfig();

private TokenBalanceConfig tokenBalance;
}

    /**
     * Selects the estimator and the expression used to predict Prefill execution work.
     */
    @Getter
    @Setter
    public static final class ExecutionTimeEstimatorConfig {
        private EstimatorType type = EstimatorType.FORMULA;
        private String expression =
                "sum(computeTokens) + 0.02*sum(hitCacheTokens)";
    }

    public enum EstimatorType {
        FORMULA,
        LEARNING
    }

    /**
     * Bounds cache preference by extra TTFT, prefix-hit percentage and outstanding uncached work.
     */
    @Getter
    @Setter
    public static final class CacheAffinityConfig {
        /** Explicit TTFT penalty limit. When omitted, use half the configured queue timeout. */
        private Long maxExtraTtftMs;

        /** Minimum reusable-prefix percentage required before affinity applies. */
        private double minPrefixHitPercent = 30;

        /** Credit applied to remote-source cache matches when estimating effective hit tokens. */
        private double remoteDiscount = 0.2;

        /**
         * Optional guard for local lifecycle work plus this request's uncached tokens.
         * Zero disables the guard.
         */
        private long maxOutstandingUncachedTokens;
    
        private boolean enabled = true;

        @JsonSetter("maxExtraTtftMs")
        public void setMaxExtraTtftMs(long maxExtraTtftMs) {
            this.maxExtraTtftMs = maxExtraTtftMs;
        }

        public long resolveMaxExtraTtftMs(long queueTimeoutMs) {
            return maxExtraTtftMs == null ? queueTimeoutMs / 2 : maxExtraTtftMs;
        }
    }

    /**
     * Combines Decode cost ranking with the independent admission limits.
     */
    @Getter
    @Setter
    public static final class DecodeConfig {
        private DecodeCostEstimatorConfig costEstimator = new DecodeCostEstimatorConfig();
        private DecodeAvailabilityConfig availability = new DecodeAvailabilityConfig();
    }

    /**
     * Caches the compiled Decode cost expression and refreshes it when the expression changes.
     */
    @Getter
    @Setter
    public static final class DecodeCostEstimatorConfig {
        private volatile String expression = "1.0 * running_size / max_running_size";

        @JsonIgnore
        @Getter(AccessLevel.NONE)
        @Setter(AccessLevel.NONE)
        private volatile DecodeCostFormula compiledCost;

        @JsonIgnore
        public DecodeCostFormula compiledFormula() {
            String currentExpression = expression;
            DecodeCostFormula cached = compiledCost;
            if (cached != null && cached.expression().equals(currentExpression)) {
                return cached;
            }
            synchronized (this) {
                currentExpression = expression;
                cached = compiledCost;
                if (cached == null || !cached.expression().equals(currentExpression)) {
                    cached = DecodeCostFormula.parse(currentExpression);
                    compiledCost = cached;
                }
                return cached;
            }
        }
    }

    /**
     * Limits Decode KV usage percentage and optional concurrent engine requests.
     */
    @Getter
    @Setter
    public static final class DecodeAvailabilityConfig {
        /** Maximum Decode KV usage percentage, in [1, 100]. */
        private long maxKvUsagePercent = -1;

        /** Master-side cap for all Engine-facing Decode ownership. */
        private Long maxEngineRequests = -1L;
    
private long maxRunningStreamSize = 64L;
}

@Getter
    @Setter
    public static final class TokenBalanceConfig {
        /** Above this percentage, the largest reusable prefix wins without a TTFT cap. */
        private double minPrefixHitPercent = 5.0;
        /** Engine waiting-queue depth that blocks admission and dispatch; null disables the gate. */
        private Long engineQueueAdmissionThreshold = 10L;
        /** Sustained-above-threshold waiting depth before a worker counts as congested. */
        private long engineQueueOverloadDurationMs = 5_000L;
    }

public enum QueuedRequestPolicy {
        DISABLED,
        HIGHEST_HIT_RATE_FIRST,
        LOWEST_HIT_RATE_FIRST,
        /** Always choose the minimum source prefix hit ratio among eligible queued requests. */
        MIN_SOURCE_CACHE_HIT_RATE
    }

public enum HotspotTargetPolicy {
        ROUTING_STRATEGY,
        MIN_PENDING_COMPUTE,
        MIN_PENDING_COMPUTE_WITHIN_ONE_BLOCK
    }

@Getter
    @Setter
    public static final class HotspotReleaseConfig {
        /** Enable redirects from a congested cache leader. */
        private boolean enabled = true;
        /** Ranking among eligible receivers after a hotspot has been detected. */
        private HotspotTargetPolicy targetPolicy = HotspotTargetPolicy.ROUTING_STRATEGY;
        /** Which waiting requests to move from a hot Prefill queue. */
        private QueuedRequestPolicy queuedRequestPolicy = QueuedRequestPolicy.MIN_SOURCE_CACHE_HIT_RATE;
        /** Maximum queued migration attempts per request. */
        private int maxQueuedMigrationAttempts = 1;
        /** Fleet-median multiple above which a worker counts as congested; at least 1.0. */
        private double outlierFactor = 1.75;
        /** Time above the pool's congestion threshold before declaring a hotspot. */
        private long sustainedPressureMs = 0L;
        /** Maximum source workers selected per pool in a one-second window. Zero includes all hotspots. */
        private int sourceTopK = 5;
        /** Additional uncached Prefill tokens allowed per thousand baseline compute tokens. */
        private int maxExtraComputePermille = 200;
        /** Minimum outstanding-request threshold for the fleet-relative comparison. */
        private long setpointFloor = 10L;
        /** Minimum compute-token threshold, in tokens, independent of the outstanding-request floor. */
        private long computeTokenFloor = 1000L;
    }
}
