package org.flexlb.config;

import lombok.Getter;
import lombok.Setter;

/**
 * Request inactivity and post-decision Engine visibility are separate deadlines.
 */
@Getter
@Setter
public final class RequestLifecycleConfig {

    private RequestConfig request = new RequestConfig();
    private DecisionConfig decision = new DecisionConfig();

    /**
     * Controls how long a request can go without matching Engine activity.
     */
    @Getter
    @Setter
    public static final class RequestConfig {
        /** Maximum silence since registration or the latest matching Engine request status. */
        private Long timeoutMs = 60_000L;
    }

    /**
     * Scales predicted work to set the post-delivery engine-visibility deadline. The multiplier is
     * finite and at least one; request inactivity uses its separate timeout.
     */
    @Getter
    @Setter
    public static final class DecisionConfig {
        private Double lifetime = 2.0;
    }
}
