package org.flexlb.dispatcher;

import com.alibaba.fastjson2.JSONArray;
import com.alibaba.fastjson2.JSONObject;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GreedyBatchTest {
    @Test
    void jsonEncodedStringIsNotAcceptedAsAnActualResponseArray() {
        ChunkLayout first = new ChunkLayout(0, List.of(0, 3), 8);
        ChunkLayout second = new ChunkLayout(1, List.of(1, 2), 8);
        SubBatchResult good = new SubBatchResult(JSONObject.of("response_batch", JSONArray.of("a", "d")), first, 200);
        SubBatchResult malformed = new SubBatchResult(JSONObject.of("response_batch", "[\"b\",\"c\"]"), second, 200);
        var merged = ResponseMerger.merge(List.of(malformed, good), BatchEndpointSpec.ROOT, new JSONObject());
        assertEquals(JSONArray.of("a", null, null, "d"), merged.body().getJSONArray("response_batch"));
        assertEquals(JSONArray.of(1, 2), merged.body().getJSONObject("_partial_failure").getJSONArray("failed_indices"));
    }

    @Test
    void lengthPartitionUsesUtf8BytesAndPreservesOriginalText() {
        // UTF-8 weights: 6, 4, 3, 2, 1. Greedy groups: [0,3] and [1,2,4].
        JSONObject body = JSONObject.of("prompt_batch", JSONArray.of("中文", "aaaa", "bbb", "cc", "d"));
        BatchChunkAssembler batch = greedy(body, "count:2");
        assertEquals(List.of(0, 3), batch.layouts().get(0).originalIndices());
        assertEquals(List.of(1, 2, 4), batch.layouts().get(1).originalIndices());
        assertEquals(List.of(8L, 8L), batch.layouts().stream().map(ChunkLayout::inputBytes).toList());
        assertEquals(JSONArray.of("中文", "cc"), batch.chunks(List.of()).get(0).getJSONArray("prompt_batch"));
        assertEquals(5, body.getJSONArray("prompt_batch").size());
        assertEquals(batch.projectedBytes(), batch.chunks(List.of()).stream()
                .mapToLong(c -> BatchBodyParser.serialize(c).length).sum());
    }

    @Test
    void sizeLimitAndDuplicateEmptyInputsKeepEveryOriginalPosition() {
        JSONObject body = JSONObject.of("prompt_batch", JSONArray.of("long".repeat(80), "", "x", "x", "", "x", "x"));
        BatchChunkAssembler batch = greedy(body, "size:2");
        assertEquals(4, batch.chunkCount());
        assertTrue(batch.layouts().stream().allMatch(l -> l.originalIndices().size() <= 2));
        assertEquals(List.of(0, 1, 2, 3, 4, 5, 6), batch.layouts().stream()
                .flatMap(l -> l.originalIndices().stream()).sorted().toList());
        assertEquals(batch.layouts(), greedy(body, "size:2").layouts());
        assertTrue(greedy(JSONObject.of("prompt_batch", new JSONArray()), "count:5").layouts().isEmpty());
    }

    @Test
    void nonContiguousResultsMergeByOriginalPositionEvenWhenReversed() {
        ChunkLayout first = new ChunkLayout(0, List.of(0, 3), 8);
        ChunkLayout second = new ChunkLayout(1, List.of(1, 2, 4), 8);
        SubBatchResult a = new SubBatchResult(JSONObject.of("response_batch", JSONArray.of("a", "d"), "source", "first"), first, 200);
        SubBatchResult b = new SubBatchResult(JSONObject.of("response_batch", JSONArray.of("b", "c", "e"), "source", "second"), second, 200);
        var merged = ResponseMerger.merge(List.of(b, a), BatchEndpointSpec.ROOT, new JSONObject());
        assertEquals(JSONArray.of("a", "b", "c", "d", "e"), merged.body().getJSONArray("response_batch"));
        assertEquals("first", merged.body().getString("source"));
        var partial = ResponseMerger.merge(List.of(new SubBatchResult(null, second, 503), a), BatchEndpointSpec.ROOT, new JSONObject());
        assertEquals(JSONArray.of("a", null, null, "d", null), partial.body().getJSONArray("response_batch"));
        assertEquals(JSONArray.of(1, 2, 4), partial.body().getJSONObject("_partial_failure").getJSONArray("failed_indices"));
    }

    @Test
    void sharedOrUnknownPerItemFieldsDisableRawOptimization() {
        JSONObject body = JSONObject.of("prompt_batch", JSONArray.of("a", "b"),
                "generate_config", JSONObject.of("return_logits_token_ids", JSONArray.of(1, 2)));
        assertNull(BatchEndpointSpec.ROOT.rawOptimizationFallback(body));
        for (String field : List.of("shared_images", "ids", "unknown_companion")) {
            JSONObject withCompanion = new JSONObject(body);
            withCompanion.put(field, JSONArray.of("x", "y"));
            assertNotNull(BatchEndpointSpec.ROOT.rawOptimizationFallback(withCompanion));
        }
        body.put("prompt_batch", JSONArray.of("a", new JSONObject()));
        assertNotNull(BatchEndpointSpec.ROOT.rawOptimizationFallback(body));
    }

    private BatchChunkAssembler greedy(JSONObject body, String split) {
        return new BatchChunkAssembler(body, BatchEndpointSpec.ROOT, SubBatchSpec.parse(split),
                DispatchConfig.PartitionStrategy.UTF8_GREEDY);
    }
}
