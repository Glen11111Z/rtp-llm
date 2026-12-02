package org.flexlb.dispatcher;

import org.flexlb.enums.FlexMetricType;
import org.flexlb.metric.FlexMetricTags;
import org.flexlb.metric.FlexMonitor;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import javax.annotation.PostConstruct;
import java.util.List;
import java.util.Map;

/** Bounded-cardinality process-local gauges; no host names or request IDs in metric tags. */
@Component
@ConditionalOnProperty(prefix = "dispatch", name = "fe-pool-service-id")
public final class DispatchLoadMetrics {
    private static final String TOTAL = "app.dispatcher.local.assigned_chunks";
    private static final String MAX = "app.dispatcher.local.max_target_assigned_chunks";
    private final DispatchLoadTracker tracker;
    private final FlexMonitor monitor;

    public DispatchLoadMetrics(DispatchLoadTracker tracker, FlexMonitor monitor) {
        this.tracker = tracker;
        this.monitor = monitor;
    }

    @PostConstruct
    public void init() {
        monitor.register(TOTAL, FlexMetricType.GAUGE);
        monitor.register(MAX, FlexMetricType.GAUGE);
    }

    @Scheduled(fixedDelay = 1000)
    public void report() {
        Map<DispatchLoadTracker.Key, Long> counts = tracker.activeCounts();
        for (String target : List.of("fe", "be")) {
            var values = counts.entrySet().stream().filter(e -> target.equals(e.getKey().scope()))
                    .mapToLong(Map.Entry::getValue).summaryStatistics();
            FlexMetricTags tags = FlexMetricTags.of("scope", "http_dispatcher", "target", target);
            monitor.report(TOTAL, tags, values.getSum());
            monitor.report(MAX, tags, values.getCount() == 0 ? 0 : values.getMax());
        }
    }
}
