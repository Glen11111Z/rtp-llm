package org.flexlb.dispatcher;

import com.alibaba.fastjson2.JSONArray;
import com.alibaba.fastjson2.JSONObject;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

/** Merges the ordered results emitted by FanoutService, padding failures at their input indices. */
public final class ResponseMerger {
    private ResponseMerger() {}

    public record MergedResponse(int status, JSONObject body) {
    }

    public static MergedResponse merge(List<SubBatchResult> subs, BatchEndpointSpec spec,
                                       JSONObject originalRequest) {
        JSONObject envelope = null;
        // Explicit positions also make completion order irrelevant for non-contiguous raw batches.
        subs = subs.stream().sorted(Comparator.comparingInt(s -> s.layout().chunkOrdinal())).toList();
        int totalItems = subs.stream().mapToInt(SubBatchResult::chunkSize).sum();
        JSONArray merged = new JSONArray(Collections.nCopies(totalItems, null));
        List<Integer> failedIndices = new ArrayList<>();
        List<String> failedReasons = new ArrayList<>();
        for (SubBatchResult sub : subs) {
            if (wellFormed(sub, spec)) {
                if (envelope == null) {
                    envelope = new JSONObject(sub.body());
                }
                JSONArray values = sub.body().getJSONArray(spec.getResponseArrayField());
                for (int i = 0; i < sub.chunkSize(); i++) {
                    merged.set(sub.layout().originalIndices().get(i), values.get(i));
                }
            } else {
                String reason = reasonFor(sub);
                failedReasons.add(reason);
                for (int i = 0; i < sub.chunkSize(); i++) {
                    int index = sub.layout().originalIndices().get(i);
                    merged.set(index, spec.failedItem(index, reason));
                    failedIndices.add(index);
                }
            }
        }
        failedIndices.sort(Integer::compareTo);
        boolean allFailed = envelope == null && !subs.isEmpty();
        if (allFailed || (spec.isFailOnPartialFailure() && !failedIndices.isEmpty())) {
            return new MergedResponse(allFailed ? commonErrorStatus(subs) : 500,
                    JSONObject.of("error", allFailed ? "all_sub_batches_failed" : "sub_batch_failed",
                            "failed_count", failedIndices.size(), "total_count", totalItems,
                            "total_chunks", subs.size(),
                            "failed_reasons", failedReasons.stream().distinct().toList()));
        }
        if (envelope == null) {
            envelope = new JSONObject();
        }
        envelope.put(spec.getResponseArrayField(), merged);
        if (!failedIndices.isEmpty()) {
            envelope.put("_partial_failure", JSONObject.of("failed_count", failedIndices.size(),
                    "total_count", totalItems, "failed_indices", new JSONArray(failedIndices)));
        }
        spec.finishMerge(envelope, subs, originalRequest);
        return new MergedResponse(200, envelope);
    }

    /** On total failure, preserve a 4xx only when every chunk received that same status. */
    private static int commonErrorStatus(List<SubBatchResult> subs) {
        int status = subs.getFirst().feStatus();
        return status >= 400 && status < 500 && subs.stream().allMatch(s -> s.feStatus() == status)
                ? status : 500;
    }

    /** Client-facing failure reason: a stable, bounded code — never the raw exception text. */
    private static String reasonFor(SubBatchResult s) {
        if (s.success()) {
            return "malformed_sub_batch";
        }
        int st = s.feStatus();
        if (st >= 400 && st < 500) {
            return "fe_client_error";
        }
        if (st >= 500) {
            return "fe_server_error";
        }
        return "fe_unavailable";
    }

    static boolean wellFormed(SubBatchResult s, BatchEndpointSpec spec) {
        if (!s.success() || s.body() == null) {
            return false;
        }
        Object value = s.body().get(spec.getResponseArrayField());
        return value instanceof List<?> arr && arr.size() == s.chunkSize();
    }
}
