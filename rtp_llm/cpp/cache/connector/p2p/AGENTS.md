# Decode P2P KV release

Bound the time a failed Decode transfer can retain target KV. For TCP and RDMA, cancel the local call and attempt a `CANCEL_READ` broadcast. For explicit cancellation, use the first broadcast attempt during cancellation as the start of quarantine. For a transfer timeout, use the first broadcast attempt triggered by the timeout. The default additional wait is 300,000 ms. Retry failed submissions. Preserve the original cutoff across submission failures, repeated cancellation and lease queries.

Release the target hold immediately when all ranks confirm physical stop. At the cutoff, release it exactly once even if a worker is unreachable. The last reference makes the physical block available for another request. This capacity limit accepts the risk that a late TCP H2D copy or RDMA READ can overwrite the new owner's KV. Record unconfirmed releases separately from confirmed stops.

The current implementation starts the timer only on successful broadcast submission. Repeated local submission failure can still retain KV indefinitely. An implementation of the first-attempt rule needs regression coverage for this case.
