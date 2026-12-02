package org.flexlb.dispatcher;

import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ThreadLocalRandom;

/**
 * Process-local assigned-but-not-finished raw chunks and whole Chat calls, not GPU reservations.
 * Selection and both increments share one short lock. Leases hold exact state objects,
 * so a completion from a retired generation cannot decrement its replacement.
 */
@Component
@ConditionalOnProperty(prefix = "dispatch", name = "fe-pool-service-id")
public final class DispatchLoadTracker {
    public record Key(String scope, String address, long generation) { }

    private final Map<Key, State> states = new HashMap<>();
    private long feCursor = ThreadLocalRandom.current().nextLong();
    private long beCursor = ThreadLocalRandom.current().nextLong();

    public synchronized Lease acquire(List<Key> fes, List<Key> bes, boolean assignBe) {
        reconcile(fes, bes);
        if (fes.isEmpty() || (assignBe && bes.isEmpty())) {
            throw new DispatchTargetUnavailableException();
        }
        State fe = choose(fes, feCursor);
        State be = assignBe ? choose(bes, beCursor) : null;
        // Advance after the selected target, not merely one slot in the entire pool:
        // otherwise gaps occupied by busy targets bias ties toward the next idle target.
        feCursor = fes.indexOf(fe.key) + 1L;
        if (be != null) {
            beCursor = bes.indexOf(be.key) + 1L;
        }
        fe.active++;
        if (be != null) {
            be.active++;
        }
        return new Lease(fe, be);
    }

    /** Retired zero-count states are removed even when no later request uses their address. */
    public synchronized void reconcile(List<Key> fes, List<Key> bes) {
        Set<Key> live = new HashSet<>(fes);
        live.addAll(bes);
        states.forEach((key, state) -> state.retired = !live.contains(key));
        states.entrySet().removeIf(e -> e.getValue().retired && e.getValue().active == 0);
        live.forEach(key -> states.computeIfAbsent(key, State::new));
    }

    private State choose(List<Key> keys, long cursor) {
        State best = null;
        int start = Math.floorMod(cursor, keys.size());
        for (int i = 0; i < keys.size(); i++) {
            State current = states.get(keys.get((start + i) % keys.size()));
            if (best == null || current.active < best.active) {
                best = current;
            }
        }
        return best;
    }

    /** Read-only counters for diagnostics and low-cardinality aggregate metrics. */
    public synchronized Map<Key, Long> activeCounts() {
        Map<Key, Long> snapshot = new HashMap<>();
        states.forEach((key, state) -> snapshot.put(key, state.active));
        return Map.copyOf(snapshot);
    }

    private void release(State state) {
        if (state == null) {
            return;
        }
        state.active--;
        if (state.retired && state.active == 0) {
            states.remove(state.key, state);
        }
    }

    public final class Lease implements AutoCloseable {
        private final State fe;
        private final State be;
        private boolean closed;

        private Lease(State fe, State be) { this.fe = fe; this.be = be; }
        public Key fe() { return fe.key; }
        public Key be() { return be == null ? null : be.key; }

        @Override
        public void close() {
            synchronized (DispatchLoadTracker.this) {
                if (!closed) {
                    closed = true;
                    release(fe);
                    release(be);
                }
            }
        }
    }

    private static final class State {
        private final Key key;
        private long active;
        private boolean retired;
        private State(Key key) { this.key = key; }
    }
}
