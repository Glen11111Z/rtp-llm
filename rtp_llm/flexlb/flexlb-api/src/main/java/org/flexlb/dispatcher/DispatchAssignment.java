package org.flexlb.dispatcher;

import org.flexlb.dao.loadbalance.BatchScheduleTarget;

/** Exact FE/BE assignment for one subscribed HTTP child; close is idempotent. */
public record DispatchAssignment(String feUrl, BatchScheduleTarget backend,
                                 DispatchLoadTracker.Lease lease) implements AutoCloseable {
    @Override
    public void close() { lease.close(); }
}
