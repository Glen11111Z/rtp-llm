package org.flexlb.dispatcher;

import org.flexlb.balance.strategy.BackendCandidateProvider;
import org.flexlb.consistency.LBStatusConsistencyService;
import org.flexlb.dao.loadbalance.BatchScheduleTarget;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;
import org.springframework.util.Assert;

import javax.annotation.PostConstruct;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Local raw-fanout and Chat FE placement. A snapshot is metadata only, not a remote reservation.
 * No network, JSON or wait occurs under the allocator lock. The caller must scope the
 * returned handle to its actual inner subscription, including serialization and cancellation.
 */
@Component
@ConditionalOnProperty(prefix = "dispatch", name = "fe-pool-service-id")
public final class DispatchTargetAllocator {
    private final FePool fePool;
    private final BackendCandidateProvider backends;
    private final DispatchLoadTracker tracker;
    private final DispatchConfig cfg;
    private final LBStatusConsistencyService consistency;

    public DispatchTargetAllocator(FePool fePool, BackendCandidateProvider backends, DispatchLoadTracker tracker,
                                   DispatchConfig cfg, LBStatusConsistencyService consistency) {
        this.fePool = fePool;
        this.backends = backends;
        this.tracker = tracker;
        this.cfg = cfg;
        this.consistency = consistency;
    }

    @PostConstruct
    public void validateConfiguration() {
        if (cfg.getTargetSelection() == DispatchConfig.TargetSelection.LEAST_ACTIVE) {
            Assert.isTrue(cfg.getFeAllocation() == DispatchConfig.FeAllocation.LOCAL,
                    "LEAST_ACTIVE requires feAllocation=LOCAL");
            Assert.isTrue(!cfg.isPreAssignBe() || !consistency.isNeedConsistency(),
                    "LEAST_ACTIVE with preAssignBe requires consistency disabled; counters are process-local");
            if (cfg.isPreAssignBe()) {
                Assert.isNull(backends.validationError(), "LEAST_ACTIVE backend preassignment requires single-role routing without traffic policy");
            }
        }
    }

    /** Fail fast before sending; this check neither advances cursors nor acquires a lease. */
    public synchronized void preflight(boolean assignBe) {
        Snapshot snapshot = snapshot(assignBe);
        tracker.reconcile(snapshot.fes(), List.copyOf(snapshot.bes().keySet()));
        if (snapshot.fes().isEmpty() || (assignBe && snapshot.bes().isEmpty())) {
            throw new DispatchTargetUnavailableException();
        }
    }

    public synchronized DispatchAssignment acquire(boolean assignBe) {
        Snapshot snapshot = snapshot(assignBe);
        DispatchLoadTracker.Lease lease = tracker.acquire(snapshot.fes(), List.copyOf(snapshot.bes().keySet()), assignBe);
        return new DispatchAssignment(lease.fe().address(), snapshot.bes().get(lease.be()), lease);
    }

    private Snapshot snapshot(boolean assignBe) {
        Map<DispatchLoadTracker.Key, BatchScheduleTarget> bes = new LinkedHashMap<>();
        if (assignBe) {
            // Recheck at the send boundary: a live configuration change cannot bypass leader ownership.
            if (consistency.isNeedConsistency()) {
                throw new DispatchTargetUnavailableException();
            }
            for (BackendCandidateProvider.Candidate candidate : backends.snapshot()) {
                // Raw role_addrs carries gRPC endpoints. Do not count an ARPC-only target
                // that BatchChunkAssembler cannot actually attach to the outgoing request.
                if (candidate.target().getGrpcPort() != null) {
                    bes.put(new DispatchLoadTracker.Key("be", candidate.identity(), candidate.generation()), candidate.target());
                }
            }
        }
        return new Snapshot(fePool.healthyCandidates(), bes);
    }

    private record Snapshot(List<DispatchLoadTracker.Key> fes,
                            Map<DispatchLoadTracker.Key, BatchScheduleTarget> bes) { }
}
