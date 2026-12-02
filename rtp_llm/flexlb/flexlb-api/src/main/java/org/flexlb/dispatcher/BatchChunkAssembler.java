package org.flexlb.dispatcher;

import com.alibaba.fastjson2.JSON;
import com.alibaba.fastjson2.JSONArray;
import com.alibaba.fastjson2.JSONObject;
import com.alibaba.fastjson2.JSONWriter;
import org.flexlb.dao.loadbalance.BatchScheduleTarget;

import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;

/** A batch's envelope, shared by size projection and chunk materialization. */
public final class BatchChunkAssembler {
    private final JSONObject template;
    private final JSONArray items;
    private final BatchEndpointSpec endpoint;
    private final List<ChunkLayout> layouts;
    private final int count;
    private final String configKey;

    public BatchChunkAssembler(JSONObject body, BatchEndpointSpec endpoint,
                                SubBatchSpec split) {
        this(body, endpoint, split, DispatchConfig.PartitionStrategy.CONTIGUOUS);
    }

    public BatchChunkAssembler(JSONObject body, BatchEndpointSpec endpoint, SubBatchSpec split,
                               DispatchConfig.PartitionStrategy strategy) {
        this.items = body.getJSONArray(endpoint.getRequestArrayField());
        this.endpoint = endpoint;
        this.layouts = ChunkLayout.partition(items, split, strategy);
        this.count = layouts.size();
        template = new JSONObject(body);
        template.put(endpoint.getRequestArrayField(), new JSONArray());
        configKey = body.containsKey("generate_config") || !body.containsKey("generation_config")
                ? "generate_config" : "generation_config";
        endpoint.prepareChunkBody(template);
    }

    public int chunkCount() {
        return count;
    }

    public int chunkSize(int index) {
        return layouts.get(index).originalIndices().size();
    }

    public List<ChunkLayout> layouts() {
        return layouts;
    }

    static int chunkCount(int total, SubBatchSpec split) {
        if (total == 0) {
            return 0;
        }
        return split.mode() == SubBatchSpec.Mode.SIZE
                ? 1 + (total - 1) / split.value() : Math.min(total, split.value());
    }

    /**
     * Exact bytes before BE assignment. Routing fields are only known after placement;
     * FanoutService charges the actual bytes, including these fields, before sending each chunk.
     */
    public long projectedBytes() {
        if (count == 0) {
            return 0;
        }
        long templateBytes = BatchBodyParser.serialize(template).length;
        long arrayBytes = JSON.writeTo(OutputStream.nullOutputStream(), items, JSONWriter.Feature.WriteNulls);
        // templateBytes is long before multiplication; repeated envelopes can exceed 2 GiB.
        return (templateBytes - 2) * count + arrayBytes + count - 1L;
    }

    /** Each chunk owns its array, envelope and mutable config; large read-only fields stay shared. */
    public List<JSONObject> chunks(List<BatchScheduleTarget> targets) {
        List<JSONObject> chunks = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            chunks.add(chunk(i, i < targets.size() ? targets.get(i) : null));
        }
        return chunks;
    }

    /** Materialized only after acquiring an actual fanout slot in adaptive mode. */
    public JSONObject chunk(int index, BatchScheduleTarget target) {
        JSONObject chunk = new JSONObject(template);
        JSONArray selected = new JSONArray();
        for (int original : layouts.get(index).originalIndices()) {
            selected.add(items.get(original));
        }
        chunk.put(endpoint.getRequestArrayField(), selected);
        if (template.containsKey(configKey)) {
            chunk.put(configKey, new JSONObject(template.getJSONObject(configKey)));
        }
        if (target != null && target.getGrpcPort() != null) {
            JSONObject config = (JSONObject) chunk.computeIfAbsent(configKey, key -> new JSONObject());
            config.put("role_addrs", roleAddrs(target));
        }
        return chunk;
    }

    private static JSONArray roleAddrs(BatchScheduleTarget target) {
        return JSONArray.of(JSONObject.of("role", target.getRole().name(), "ip", target.getServerIp(),
                "http_port", target.getHttpPort(), "grpc_port", target.getGrpcPort()));
    }
}
