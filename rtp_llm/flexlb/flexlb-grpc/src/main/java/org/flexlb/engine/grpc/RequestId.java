package org.flexlb.engine.grpc;

import com.google.protobuf.ByteString;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.InvalidProtocolBufferException;
import com.google.protobuf.WireFormat;
import org.flexlb.schedule.grpc.FlexlbScheduleProtocol;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * 在 Protobuf 边界统一读取请求 ID，业务层始终使用字符串，不生成或映射新的 ID。
 */
public final class RequestId {
    private static final int TOKEN_FIELD = EngineRpcService.GenerateInputPB.TOKEN_IDS_FIELD_NUMBER;
    private static final int PACKED_TOKENS =
            (TOKEN_FIELD << 3) | WireFormat.WIRETYPE_LENGTH_DELIMITED;
    private static final int SINGLE_TOKEN = (TOKEN_FIELD << 3) | WireFormat.WIRETYPE_VARINT;

    private RequestId() {}

    /**
     * Validate the current Engine's int64 generation boundary before admitting a batch request.
     * The Master keeps the original string ID; it does not normalize or remap it.
     */
    public static void requireMatchingGenerateInput(String requestId, ByteString generateInput) {
        if (generateInput.isEmpty()) {
            throw new IllegalArgumentException("generate_input is required for BATCH generation");
        }
        long inputRequestId;
        try {
            inputRequestId = validateGenerateInputAndReadRequestId(generateInput);
        } catch (InvalidProtocolBufferException error) {
            throw new IllegalArgumentException(
                    "generate_input must contain a valid GenerateInputPB", error);
        }
        if (!Long.toString(inputRequestId).equals(requestId)) {
            throw new IllegalArgumentException(
                    "BATCH request_id must be the canonical int64 decimal string matching generate_input.request_id");
        }
    }

    /**
     * 读取 Worker Status 的请求 ID，优先使用字符串字段。
     */
    public static String parse(EngineRpcService.TaskInfoPBOrBuilder message) {
        return preferString(message.getRequestIdStr(), message.getRequestId());
    }

    /**
     * 读取调度请求 ID，优先使用字符串字段。
     */
    public static String parse(FlexlbScheduleProtocol.FlexlbScheduleRequestPBOrBuilder message) {
        return preferString(message.getRequestIdStr(), message.getRequestId());
    }

    /**
     * 读取取消请求 ID，优先使用字符串字段。
     */
    public static String parse(FlexlbScheduleProtocol.FlexlbCancelRequestPBOrBuilder message) {
        return preferString(message.getRequestIdStr(), message.getRequestId());
    }

    /**
     * 读取状态查询 ID，优先使用字符串字段。
     */
    public static String parse(FlexlbScheduleProtocol.GetRequestStateRequestPBOrBuilder message) {
        return preferString(message.getRequestIdStr(), message.getRequestId());
    }

    /** 将引擎消息中的 int64 请求 ID 转为字符串。 */
    public static String parse(EngineRpcService.GenerateInputPBOrBuilder message) {
        return Long.toString(message.getRequestId());
    }

    /** 将引擎消息中的 int64 请求 ID 转为字符串。 */
    public static String parse(EngineRpcService.EnqueueBatchSuccessPBOrBuilder message) {
        return Long.toString(message.getRequestId());
    }

    /** 将引擎消息中的 int64 请求 ID 转为字符串。 */
    public static String parse(EngineRpcService.EnqueueBatchErrorPBOrBuilder message) {
        return Long.toString(message.getRequestId());
    }

    /**
     * Encode an Engine cancellation ID without allowing a different spelling to cancel another Master ID.
     */
    public static long toEngineRequestId(String requestId) {
        long engineRequestId = Long.parseLong(requestId);
        if (!Long.toString(engineRequestId).equals(requestId)) {
            throw new IllegalArgumentException(
                    "Engine request_id must be a canonical int64 decimal string");
        }
        return engineRequestId;
    }

    /**
     * Validates a length-delimited packed varint slice directly over the backing bytes.
     *
     * <p>Matches {@link CodedInputStream#readInt32()} wire validation exactly: no varint may exceed
     * 10 bytes (9 continuation bytes with MSB set) and the slice must not end mid-varint.
     */
    public static void validatePackedVarints(ByteString slice)
            throws InvalidProtocolBufferException {
        if (slice.isEmpty()) {
            return;
        }
        int continuationRun = 0;
        for (ByteBuffer buffer : slice.asReadOnlyByteBufferList()) {
            int pos = buffer.position();
            int limit = buffer.limit();
            if (limit - pos >= Long.BYTES) {
                ByteBuffer le =
                        buffer.order() == ByteOrder.LITTLE_ENDIAN
                                ? buffer
                                : buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN);
                int alignedEnd = limit - Long.BYTES;
                while (pos <= alignedEnd) {
                    long word = le.getLong(pos);
                    long msb = word & 0x8080808080808080L;
                    if (msb == 0L) {
                        continuationRun = 0;
                    } else if (msb == 0x8080808080808080L) {
                        continuationRun += Long.BYTES;
                        if (continuationRun >= 10) {
                            throw new InvalidProtocolBufferException(
                                    "CodedInputStream encountered a malformed varint.");
                        }
                    } else {
                        long terminators = (~word) & 0x8080808080808080L;
                        int leading = Long.numberOfTrailingZeros(terminators) >>> 3;
                        if (continuationRun + leading >= 10) {
                            throw new InvalidProtocolBufferException(
                                    "CodedInputStream encountered a malformed varint.");
                        }
                        continuationRun = Long.numberOfLeadingZeros(terminators) >>> 3;
                    }
                    pos += Long.BYTES;
                }
            }
            for (; pos < limit; pos++) {
                if (buffer.get(pos) < 0) {
                    if (++continuationRun == 10) {
                        throw new InvalidProtocolBufferException(
                                "CodedInputStream encountered a malformed varint.");
                    }
                } else {
                    continuationRun = 0;
                }
            }
        }
        if (continuationRun != 0) {
            throw new InvalidProtocolBufferException(
                    "While parsing a protocol message, the input ended unexpectedly in the middle of a field.");
        }
    }

    private static long validateGenerateInputAndReadRequestId(ByteString bytes)
            throws InvalidProtocolBufferException {
        try {
            CodedInputStream input = bytes.newCodedInput();
            EngineRpcService.GenerateInputPB.Builder metadata =
                    EngineRpcService.GenerateInputPB.newBuilder();
            int retainedStart = 0;
            int tagStart = 0;
            for (int tag; (tag = input.readTag()) != 0; tagStart = input.getTotalBytesRead()) {
                if (tag == SINGLE_TOKEN || tag == PACKED_TOKENS) {
                    mergeMetadata(metadata, bytes, retainedStart, tagStart);
                    if (tag == PACKED_TOKENS) {
                        validatePackedInt32(input, bytes);
                    } else {
                        input.readInt32();
                    }
                    retainedStart = input.getTotalBytesRead();
                } else if (!input.skipField(tag)) {
                    input.checkLastTagWas(0);
                }
            }
            input.checkLastTagWas(0);
            mergeMetadata(metadata, bytes, retainedStart, bytes.size());
            return metadata.getRequestId();
        } catch (InvalidProtocolBufferException malformed) {
            throw malformed.setUnfinishedMessage(null);
        } catch (IOException failure) {
            throw new InvalidProtocolBufferException(failure);
        }
    }

    private static void mergeMetadata(
            EngineRpcService.GenerateInputPB.Builder metadata,
            ByteString bytes,
            int start,
            int end)
            throws IOException {
        if (start == end) {
            return;
        }
        CodedInputStream slice = bytes.substring(start, end).newCodedInput();
        slice.enableAliasing(true);
        metadata.mergeFrom(slice);
        slice.checkLastTagWas(0);
    }

    private static void validatePackedInt32(CodedInputStream input, ByteString bytes)
            throws IOException {
        int length = input.readRawVarint32();
        if (length < 0) {
            throw new InvalidProtocolBufferException(
                    "CodedInputStream encountered an embedded string or message which claimed to have negative size.");
        }
        int start = input.getTotalBytesRead();
        input.skipRawBytes(length);
        if (length > 0) {
            validatePackedVarints(bytes.substring(start, start + length));
        }
    }

    private static String preferString(String stringRequestId, long numericId) {
        if (!stringRequestId.isBlank()) {
            return stringRequestId;
        }
        return Long.toString(numericId);
    }
}
