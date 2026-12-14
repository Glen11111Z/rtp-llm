package org.flexlb.testfixture;

import org.flexlb.config.DecisionPolicyConfig;
import org.flexlb.config.DispatcherConfig;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.QueueOrderingConfig;
import org.flexlb.config.RoutingConfig;
import org.flexlb.config.SchedulerConfig;

/**
 * Scheduling inputs for tests that route one request at a time through a priority queue.
 * Each scenario can override individual fields before constructing the router or workers.
 */
public final class PriorityQueueFixture {
    private PriorityQueueFixture() {}

    public static FlexlbConfig create() {
        FlexlbConfig config = new FlexlbConfig();
        config.setScheduler(singlePriorityQueue());
        config.setDispatcher(smoothCostOrderedNonBatch());
        var roles = config.getRouter().getRoles();
        roles.getDecode().getAvailability().setMaxKvUsagePercent(-1L);
        roles.getDecode().getAvailability().setMaxEngineRequests(-1L);
        roles.getDecode().getAvailability().setMaxRunningStreamSize(64L);
        roles.getDecode().getCostEstimator().setExpression("1.0 * running_size / max_running_size");
        roles.getPrefill().getCacheAffinity().setEnabled(true);
        roles.getPrefill().setHotspotRelease(hotspotRelease());
        return config;
    }

    public static SchedulerConfig singlePriorityQueue() {
        var scheduler = new SchedulerConfig();
        scheduler.setType(SchedulerConfig.Type.QUEUE);
        scheduler.setOrdering(QueueOrderingConfig.priority());
        scheduler.setDecision(DecisionPolicyConfig.single());
        scheduler.getPrefillQueueShedding().setEnable(true);
        return scheduler;
    }

    public static DispatcherConfig smoothCostOrderedNonBatch() {
        DispatcherConfig dispatcher = DispatcherConfig.nonBatch();
        dispatcher.setSmoothPrefillDispatch(true);
        dispatcher.setPrefillCostOrder(true);
        return dispatcher;
    }

    public static RoutingConfig.HotspotReleaseConfig hotspotRelease() {
        var release = new RoutingConfig.HotspotReleaseConfig();
        release.setEnabled(true);
        release.setOutlierFactor(1.75);
        release.setSustainedPressureMs(0L);
        release.setSetpointFloor(10L);
        release.setMaxExtraComputePermille(200);
        release.setComputeTokenFloor(1000L);
        release.setSourceTopK(5);
        release.setQueuedRequestPolicy(RoutingConfig.QueuedRequestPolicy.MIN_SOURCE_CACHE_HIT_RATE);
        return release;
    }
}
