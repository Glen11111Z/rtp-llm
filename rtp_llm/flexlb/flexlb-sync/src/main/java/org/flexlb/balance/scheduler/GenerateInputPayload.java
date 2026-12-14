package org.flexlb.balance.scheduler;

import com.google.protobuf.ByteString;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import com.google.protobuf.InvalidProtocolBufferException;
import com.google.protobuf.UnknownFieldSet;
import com.google.protobuf.WireFormat;
import org.flexlb.engine.grpc.EngineRpcService.GenerateInputPB;
import org.flexlb.engine.grpc.RequestId;

import java.io.IOException;

/**
 * Validates the batch delivery input and keeps token IDs encoded while the dispatcher edits metadata.
 * The wire message writes the tokens under the original field number for the Engine to decode.
 */
final class GenerateInputPayload {
    private static final int TOKEN_FIELD = GenerateInputPB.TOKEN_IDS_FIELD_NUMBER;
    private static final int PACKED_TOKENS =
            (TOKEN_FIELD << 3) | WireFormat.WIRETYPE_LENGTH_DELIMITED;
    private static final int SINGLE_TOKEN = (TOKEN_FIELD << 3) | WireFormat.WIRETYPE_VARINT;

    private final GenerateInputPB wireMessage;

    private GenerateInputPayload(GenerateInputPB wireMessage) {
        this.wireMessage = wireMessage;
    }

    static GenerateInputPayload parse(ByteString bytes) throws InvalidProtocolBufferException {
        try {
            CodedInputStream input = bytes.newCodedInput();
            var metadata = GenerateInputPB.newBuilder();
            var tokens = new Tokens();
            int retainedStart = 0;
            int tagStart = 0;
            for (int tag; (tag = input.readTag()) != 0; tagStart = input.getTotalBytesRead()) {
                if (tag == SINGLE_TOKEN || tag == PACKED_TOKENS) {
                    mergeMetadata(metadata, bytes, retainedStart, tagStart);
                    if (tag == PACKED_TOKENS) {
                        tokens.readPacked(input, bytes);
                    } else {
                        tokens.writer().writeInt32NoTag(input.readInt32());
                    }
                    retainedStart = input.getTotalBytesRead();
                } else if (!input.skipField(tag)) {
                    input.checkLastTagWas(0);
                }
            }
            input.checkLastTagWas(0);
            mergeMetadata(metadata, bytes, retainedStart, bytes.size());
            var parsed = metadata.build();
            ByteString encoded = tokens.finish();
            if (!encoded.isEmpty() && bytes.asReadOnlyByteBufferList().size() > 1) {
                // A segmented input may use a copying stream decoder for metadata. Give
                // tokens their own compact storage so they cannot pin copied large fields.
                var compact = ByteString.newOutput(encoded.size());
                encoded.writeTo(compact);
                encoded = compact.toByteString();
            }
            if (!encoded.isEmpty()) {
                // Unknown fields use the standard protobuf writer. On the Engine this is the
                // known packed token_ids field again; no schema or RPC method changes.
                var field = UnknownFieldSet.Field.newBuilder().addLengthDelimited(encoded).build();
                parsed =
                        parsed.toBuilder()
                                .mergeUnknownFields(
                                        UnknownFieldSet.newBuilder()
                                                .mergeField(TOKEN_FIELD, field)
                                                .build())
                                .build();
            }
            return new GenerateInputPayload(parsed);
        } catch (InvalidProtocolBufferException malformed) {
            // Diagnostics can outlive dispatch. Never let a parse failure pin a partial
            // tensor/message.
            throw malformed.setUnfinishedMessage(null);
        } catch (IOException failure) {
            throw new InvalidProtocolBufferException(failure);
        }
    }

    /**
     * Parses non-token metadata fields without decoding {@code token_ids}. Callers that only
     * inspect routing flags avoid scanning token varints on the single-threaded batcher loop; full
     * token validation still runs in {@link #parse(ByteString)} before dispatch.
     */
    static GenerateInputPB parseMetadata(ByteString bytes) throws InvalidProtocolBufferException {
        try {
            CodedInputStream input = bytes.newCodedInput();
            var metadata = GenerateInputPB.newBuilder();
            int retainedStart = 0;
            int tagStart = 0;
            for (int tag; (tag = input.readTag()) != 0; tagStart = input.getTotalBytesRead()) {
                if (tag == SINGLE_TOKEN || tag == PACKED_TOKENS) {
                    mergeMetadata(metadata, bytes, retainedStart, tagStart);
                    input.skipField(tag);
                    retainedStart = input.getTotalBytesRead();
                } else if (!input.skipField(tag)) {
                    input.checkLastTagWas(0);
                }
            }
            input.checkLastTagWas(0);
            mergeMetadata(metadata, bytes, retainedStart, bytes.size());
            return metadata.build();
        } catch (InvalidProtocolBufferException malformed) {
            throw malformed.setUnfinishedMessage(null);
        } catch (IOException failure) {
            throw new InvalidProtocolBufferException(failure);
        }
    }

    /**
     * Returns a builder whose token IDs are available after the Engine decodes the wire message.
     */
    GenerateInputPB.Builder toWireBuilder() {
        return wireMessage.toBuilder();
    }

    private static void mergeMetadata(
            GenerateInputPB.Builder metadata, ByteString bytes, int start, int end)
            throws IOException {
        if (start == end) {
            return;
        }
        var input = bytes.substring(start, end).newCodedInput();
        // ByteString is immutable: tensors and unknown byte fields can share its storage.
        input.enableAliasing(true);
        metadata.mergeFrom(input);
        input.checkLastTagWas(0);
    }

    /**
     * Retains a packed chunk or joins token fragments in their original wire order.
     */
    private static final class Tokens {
        private ByteString packed;
        private ByteString.Output combined;
        private CodedOutputStream writer;

        private void readPacked(CodedInputStream input, ByteString bytes) throws IOException {
            int length = input.readRawVarint32();
            if (length < 0) {
                throw new InvalidProtocolBufferException(
                        "CodedInputStream encountered an embedded string or message which claimed to have negative size.");
            }
            int start = input.getTotalBytesRead();
            input.skipRawBytes(length);
            ByteString chunk = bytes.substring(start, start + length);
            RequestId.validatePackedVarints(chunk);
            if (packed == null && writer == null) {
                packed = chunk;
            } else {
                writer().writeRawBytes(chunk);
            }
        }

        private CodedOutputStream writer() throws IOException {
            if (writer == null) {
                combined = ByteString.newOutput(packed == null ? 32 : Math.max(32, packed.size()));
                writer = CodedOutputStream.newInstance(combined, 64);
                if (packed != null) {
                    writer.writeRawBytes(packed);
                    packed = null;
                }
            }
            return writer;
        }

        private ByteString finish() throws IOException {
            if (writer == null) {
                return packed == null ? ByteString.EMPTY : packed;
            }
            writer.flush();
            return combined.toByteString();
        }
    }
}
