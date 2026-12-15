package org.flexlb.dispatcher;

import com.alibaba.fastjson2.JSONObject;

/** One chunk's body, input position and FE status (zero if no FE response arrived). */
public record SubBatchResult(JSONObject body, ChunkLayout layout, int feStatus) {
    public SubBatchResult(JSONObject body, int chunkSize, int startIndex, int feStatus) {
        this(body, ChunkLayout.contiguous(startIndex, startIndex, chunkSize), feStatus);
    }

    public int chunkSize() {
        return layout.originalIndices().size();
    }

    /** Compatibility accessor for the protocols that still use contiguous chunks. */
    public int startIndex() {
        return layout.originalIndices().isEmpty() ? 0 : layout.originalIndices().getFirst();
    }

    public boolean success() {
        return feStatus >= 200 && feStatus < 300;
    }

    public static SubBatchResult ok(JSONObject body, int chunkSize, int startIndex) {
        return new SubBatchResult(body, chunkSize, startIndex, 200);
    }

    public static SubBatchResult failed(int chunkSize, int startIndex, int feStatus) {
        return new SubBatchResult(null, chunkSize, startIndex, feStatus);
    }
}
