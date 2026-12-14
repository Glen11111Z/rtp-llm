package org.flexlb.testfixture;

import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.master.WorkerStatusResponse;

public final class WorkerStatusTestFixtures {
    private WorkerStatusTestFixtures() {}

    public static WorkerStatus readyForScheduling(WorkerStatus worker) {
        receive(worker, true, null);
        return worker;
    }

    public static WorkerStatus.PollLease beginStatusPoll(WorkerStatus worker, boolean alive) {
        var lease = java.util.Objects.requireNonNull(worker.tryBeginStatusPoll());
        worker.recordStatusRpcResult(lease, System.nanoTime() / 1000L, true, alive, false);
        return lease;
    }

    public static WorkerStatus.PollHealth receive(WorkerStatus worker, boolean alive, Throwable failure) {
        try (var lease = java.util.Objects.requireNonNull(worker.tryBeginStatusPoll())) {
            worker.recordStatusRpcResult(lease, System.nanoTime() / 1000L, failure == null, alive, failure != null);
        }
        return worker.pollHealth();
    }

    public static WorkerStatus.StatusObservation observation(WorkerStatus worker, WorkerStatusResponse response) {
        return worker.freezeStatusResponse(response);
    }

    public static WorkerStatus.PreparedStatus prepare(WorkerStatus worker, WorkerStatus.StatusObservation observation) {
        return worker.prepareNewStatus(observation);
    }
}
