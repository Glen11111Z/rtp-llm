package org.flexlb.dispatcher;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class DispatchLoadTrackerTest {
    @Test
    void tiesRotateAmongOnlyMinimumLoadTargets() {
        DispatchLoadTracker tracker = new DispatchLoadTracker();
        var c = new DispatchLoadTracker.Key("fe", "c", 1);
        var d = new DispatchLoadTracker.Key("fe", "d", 1);
        try (var busyB = tracker.acquire(List.of(b), List.of(), false);
             var busyC = tracker.acquire(List.of(c), List.of(), false)) {
            List<DispatchLoadTracker.Key> picks = new ArrayList<>();
            for (int i = 0; i < 20; i++) {
                try (var lease = tracker.acquire(List.of(a, b, c, d), List.of(), false)) {
                    picks.add(lease.fe());
                }
            }
            assertEquals(10, picks.stream().filter(a::equals).count());
            assertEquals(10, picks.stream().filter(d::equals).count());
        }
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }

    private final DispatchLoadTracker.Key a = new DispatchLoadTracker.Key("fe", "a", 1);
    private final DispatchLoadTracker.Key b = new DispatchLoadTracker.Key("fe", "b", 1);
    private final DispatchLoadTracker.Key backend = new DispatchLoadTracker.Key("be", "be", 10);

    @Test
    void slowEndpointIsSkippedAndCloseIsIdempotent() {
        DispatchLoadTracker tracker = new DispatchLoadTracker();
        var first = tracker.acquire(List.of(a, b), List.of(backend), true);
        var second = tracker.acquire(List.of(a, b), List.of(backend), true);
        assertNotEquals(first.fe(), second.fe());
        second.close();
        second.close();
        var third = tracker.acquire(List.of(a, b), List.of(backend), true);
        assertEquals(second.fe(), third.fe());
        assertEquals(4, DispatcherTestSupport.activeTotal(tracker));
        first.close();
        third.close();
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }

    @Test
    void unavailableBackendNeverLeaksAnFeAssignment() {
        DispatchLoadTracker tracker = new DispatchLoadTracker();
        assertThrows(DispatchTargetUnavailableException.class,
                () -> tracker.acquire(List.of(a, b), List.of(), true));
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }

    @Test
    void retiredGenerationCompletionCannotReleaseReplacement() {
        DispatchLoadTracker tracker = new DispatchLoadTracker();
        var old = tracker.acquire(List.of(a), List.of(), false);
        var replacement = new DispatchLoadTracker.Key("fe", "a", 2);
        var current = tracker.acquire(List.of(replacement), List.of(), false);
        old.close();
        old.close();
        assertEquals(1, DispatcherTestSupport.activeTotal(tracker));
        assertEquals(1, tracker.activeCounts().get(replacement));
        assertFalse(tracker.activeCounts().containsKey(a));
        current.close();
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }

    @Test
    void concurrentSelectionAndIncrementRemainBalanced() throws Exception {
        DispatchLoadTracker tracker = new DispatchLoadTracker();
        try (var executor = Executors.newFixedThreadPool(12)) {
            var pending = new ArrayList<java.util.concurrent.Future<DispatchLoadTracker.Lease>>();
            for (int i = 0; i < 200; i++) {
                pending.add(executor.submit(() -> tracker.acquire(List.of(a, b), List.of(), false)));
            }
            var leases = new ArrayList<DispatchLoadTracker.Lease>();
            for (var future : pending) {
                leases.add(future.get(5, TimeUnit.SECONDS));
            }
            assertEquals(100, tracker.activeCounts().get(a));
            assertEquals(100, tracker.activeCounts().get(b));
            leases.forEach(DispatchLoadTracker.Lease::close);
        }
        assertEquals(0, DispatcherTestSupport.activeTotal(tracker));
    }
}
