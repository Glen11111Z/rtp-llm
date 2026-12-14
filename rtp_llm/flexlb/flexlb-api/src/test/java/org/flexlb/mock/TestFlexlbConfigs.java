package org.flexlb.mock;

import org.flexlb.config.FlexlbConfig;
import org.flexlb.testfixture.BatchSchedulingFixture;


/**
 * Workload values shared by API test fixtures.
 */
public final class TestFlexlbConfigs {
    private TestFlexlbConfigs() {}

    public static FlexlbConfig create() {
        FlexlbConfig config = BatchSchedulingFixture.create();
        config.getRequestLifecycle().getRequest().setTimeoutMs(3_600_000L);
        config.getRequestLifecycle().getDecision().setLifetime(2.0);
        return config;
    }
}
