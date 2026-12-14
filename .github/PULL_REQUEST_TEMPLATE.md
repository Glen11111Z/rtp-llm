## Why
<!-- 1-3 lines: root cause, linked issue/review ID, and why this PR boundary is split cleanly. -->

## What changed
<!-- <= 5 bullets naming key files/symbols. Include the single key safety fact proven at Level 4 (real test/script) or Level 5 (e2e). -->
- 
- Blast-Radius safety fact (Level 4/5): 

## Scope
- Included: 
- Excluded (Follow-up PR, if any): 

## Tradeoffs
<!-- Optional: rejected alternatives a reviewer would otherwise ask about; delete section if empty. -->

## Blast Radius
- Touched invariants (CUDA Graph / RDMA / SPMD / Bazel visibility / config): 
- Overlap & NO-OP check: checked recent open PRs and verified live callers for new helpers.

## Verification
<!-- Keep PR body <= 40 lines; put full logs, long tables, and benchmark dumps in a PR comment. -->
- Head / Patch-ID: `<40-char SHA>` / `patch-id: <git patch-id --stable>`
- Funnel Gates: Static/CPU `[ ]` | Unit/Single-GPU `[ ]` | CI/Multi-GPU `[ ]`
- Independent Verifier (`PASS` / `PASS+NOTES` / `FAIL`, non-author): 
