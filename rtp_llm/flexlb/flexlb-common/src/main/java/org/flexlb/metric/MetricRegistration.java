package org.flexlb.metric;

import org.flexlb.enums.FlexMetricType;
import org.flexlb.enums.FlexPriorityType;

/**
 * Registers metrics whose type may be unknown to the active monitor backend.
 *
 * <p>Timer metrics degrade to gauges because that is how a backend without
 * timer support exports duration samples; other rejected types stay fatal.
 */
public final class MetricRegistration {

    private MetricRegistration() {
    }

    public static void register(FlexMonitor monitor, String metricName,
                                FlexMetricType metricType, FlexPriorityType priorityType) {
        try {
            monitor.register(metricName, metricType, priorityType);
        } catch (IllegalArgumentException unsupportedType) {
            if (metricType != FlexMetricType.TIMER) {
                throw unsupportedType;
            }
            monitor.register(metricName, FlexMetricType.GAUGE, priorityType);
        }
    }
}
