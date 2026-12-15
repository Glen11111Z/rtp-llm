package org.flexlb.dispatcher;

import com.alibaba.fastjson2.JSONArray;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;
import java.util.stream.IntStream;

/**
 * Immutable mapping from one outbound chunk to original input positions.
 * The mapping stays inside the proxy; prompt text and model inputs are never annotated.
 */
public record ChunkLayout(int chunkOrdinal, List<Integer> originalIndices, long inputBytes) {
    public ChunkLayout {
        originalIndices = List.copyOf(originalIndices);
    }

    static ChunkLayout contiguous(int ordinal, int start, int size) {
        return new ChunkLayout(ordinal, IntStream.range(start, start + size).boxed().toList(), 0);
    }

    static List<ChunkLayout> partition(JSONArray items, SubBatchSpec split, DispatchConfig.PartitionStrategy strategy) {
        int count = BatchChunkAssembler.chunkCount(items.size(), split);
        if (count == 0) {
            return List.of();
        }
        long[] weights = new long[items.size()];
        for (int i = 0; i < items.size(); i++) {
            Object item = items.get(i);
            weights[i] = Math.max(1, (item instanceof String s ? s : String.valueOf(item))
                    .getBytes(StandardCharsets.UTF_8).length);
        }
        List<Group> groups = IntStream.range(0, count).mapToObj(Group::new).toList();
        if (strategy == DispatchConfig.PartitionStrategy.UTF8_GREEDY) {
            List<Integer> ordered = IntStream.range(0, items.size()).boxed()
                    .sorted(Comparator.<Integer>comparingLong(i -> weights[i]).reversed().thenComparingInt(i -> i)).toList();
            PriorityQueue<Group> heap = new PriorityQueue<>(Comparator.comparingLong((Group g) -> g.bytes)
                    .thenComparingInt(g -> g.ordinal));
            heap.addAll(groups);
            for (int index : ordered) {
                Group group = heap.remove();
                group.add(index, weights[index]);
                if (split.mode() != SubBatchSpec.Mode.SIZE || group.indices.size() < split.value()) {
                    heap.add(group);
                }
            }
        } else {
            int offset = 0;
            for (Group group : groups) {
                int size = split.mode() == SubBatchSpec.Mode.SIZE ? Math.min(split.value(), items.size() - offset)
                        : items.size() / count + (group.ordinal < items.size() % count ? 1 : 0);
                for (int j = 0; j < size; j++, offset++) {
                    group.add(offset, weights[offset]);
                }
            }
        }
        return groups.stream().map(g -> {
            g.indices.sort(Integer::compareTo);
            return new ChunkLayout(g.ordinal, g.indices, g.bytes);
        }).toList();
    }

    private static final class Group {
        private final int ordinal;
        private final List<Integer> indices = new ArrayList<>();
        private long bytes;

        private Group(int ordinal) { this.ordinal = ordinal; }

        private void add(int index, long weight) {
            indices.add(index);
            bytes += weight;
        }
    }
}
