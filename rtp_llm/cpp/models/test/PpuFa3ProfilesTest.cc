#include "rtp_llm/cpp/models/PpuFa3Profiles.h"

#include <iostream>

using namespace rtp_llm;

int main() {
    if (!ppuFa3ProfilesEnabled("", "1", "1", 1) || ppuFa3ProfilesEnabled("off", "1", "1", 1)
        || ppuFa3ProfilesEnabled("", "0", "1", 1) || ppuFa3ProfilesEnabled("64:1:64", "", "1", 1)
        || ppuFa3ProfilesEnabled("64:1:64", "1", "0", 1) || ppuFa3ProfilesEnabled("64:1:64", "1", "1", 2)
        || !ppuFa3ProfilesEnabled("64:1:64", "1", "", 1) || !ppuFa3ProfilesEnabled("64:1:64", "1", "1", 1)) {
        return 5;
    }
    const std::vector<int> buckets{64, 128, 192, 1536};
    if (!parsePpuFa3Profiles("off", buckets, 32).empty()) {
        return 1;
    }
    auto p = parsePpuFa3Profiles("192:4:64,192:4:192,1536:32:64", buckets, 32);
    if (p.size() != 3 || p[0].key >= 0 || p[0].key == p[1].key || !p[0].accepts(192, 3, 144, 48)
        || p[0].accepts(192, 5, 160, 32) || p[0].accepts(192, 3, 144, 80)
        || p[0].accepts(192, 3, 127, 45) || p[0].accepts(128, 2, 120, 60)
        || !p[2].accepts(1536, 32, 1536, 48) || p[2].accepts(1536, 33, 1536, 48)) {
        return 2;
    }
    // The same request may be prepared and replayed on different threads.
    // Interleaved lookups must not depend on any previous selection.
    const auto profiles = parsePpuFa3Profiles("192:4:48,192:4:64,1536:32:64", buckets, 32);
    const auto route = [&](std::vector<int32_t> lengths) {
        return selectPpuFa3Profile(profiles, buckets, lengths.data(), static_cast<int>(lengths.size()));
    };
    const size_t original = profiles.size();
    if (route({48, 48, 48}) != 0 || route({49, 48, 47}) != 1 || route({65, 47, 32}) != original
        || route({48, 48, 47}) != 1 || route({32, 32, 32, 32, 32}) != original
        || route({64, 64}) != original || route({48, 48, 48}) != 0 || route({}) != original
        || route({0, 48, 48, 48}) != original || route({-1, 48, 48, 48}) != original
        || route(std::vector<int32_t>(32, 48)) != 2 || route(std::vector<int32_t>(33, 48)) != original) {
        return 4;
    }
    // Exercise the nine production profiles against the original 64-token grid.
    std::vector<int> grid;
    for (int t = 64; t <= 2048; t += 64) {
        grid.push_back(t);
    }
    const auto deployed = parsePpuFa3Profiles(
        "64:1:64,128:2:64,192:4:64,256:5:64,320:6:64,384:8:64,448:9:64,512:10:64,1536:32:64", grid, 32);
    // The default must cover the measured short batches without capturing every bucket twice.
    for (const auto mode : {"", "auto"}) {
        const auto generated = parsePpuFa3Profiles(mode, grid, 32);
        if (generated.size() != deployed.size()) {
            return 7;
        }
        for (size_t i = 0; i < generated.size(); ++i) {
            const auto& a = generated[i];
            const auto& b = deployed[i];
            if (a.tokens != b.tokens || a.requests != b.requests || a.query_limit != b.query_limit || a.key != b.key) {
                return 8;
            }
        }
    }
    // Adapt to sparse/unaligned buckets, exclude unrepresentable or redundant graphs.
    const std::vector<int> sparse{32, 65, 256, 320, 512};
    const auto             automatic = parsePpuFa3Profiles("", sparse, 4);
    if (automatic.size() != 3 || automatic[0].requests != 1 || automatic[0].query_limit != 32
        || automatic[1].requests != 2 || automatic[1].query_limit != 64 || automatic[2].requests != 4
        || automatic[2].tokens != 256 || !parsePpuFa3Profiles("", grid, 1).empty()
        || !parsePpuFa3Profiles("", {1024, 2048}, 4).empty()) {
        return 9;
    }
    // The optional full batch graph uses the first fitting existing bucket only.
    std::vector<int> uneven{64, 128, 192, 256, 320, 384, 448, 512, 576, 1601};
    auto             limited = parsePpuFa3Profiles("", uneven, 32);
    if (limited.size() != 9 || limited.back().tokens != 576) {
        return 11;  // Padding of 65 exceeds the single-page bound.
    }
    uneven.back()         = 1600;
    limited               = parsePpuFa3Profiles("", uneven, 32);
    const auto auto_route = [&](const std::vector<int32_t>& lengths) {
        return selectPpuFa3Profile(limited, uneven, lengths.data(), static_cast<int>(lengths.size()));
    };
    if (limited.size() != 9 || limited.back().tokens != 1600 || auto_route(std::vector<int32_t>(32, 48)) != 8
        || auto_route(std::vector<int32_t>(31, 48)) != limited.size() || auto_route({65, 63}) != limited.size()
        || auto_route({32, 32, 32, 32, 32}) != limited.size()) {
        return 12;
    }
    const auto explicit_only = parsePpuFa3Profiles("192:4:48", grid, 32);
    if (explicit_only.size() != 1 || explicit_only[0].query_limit != 48) {
        return 10;
    }
    for (int batch = 1; batch <= 32; ++batch) {
        for (int length = 1; length <= 65; ++length) {
            const std::vector<int32_t> lengths(batch, length);
            const int total = batch * length;
            const int bucket = (total + 63) / 64 * 64;
            size_t expected = deployed.size();
            for (size_t i = 0; i < deployed.size(); ++i) {
                if (deployed[i].tokens == bucket && batch <= deployed[i].requests && length <= 64) {
                    expected = i;
                    break;
                }
            }
            if (selectPpuFa3Profile(deployed, grid, lengths.data(), batch) != expected) {
                return 6;
            }
        }
    }
    for (auto bad : {"auto,64:1:64",
                     "off,64:1:64",
                     "64:1:0",
                     "192:2:64",
                     "128:2",
                     "64:1:64,",
                     "64:1:64,64:1:64",
                     "64:32:64",
                     "64:33:64",
                     "256:4:64",
                     "64:0:64",
                     "192:4:193",
                     "64:1:999999999999"}) {
        try {
            parsePpuFa3Profiles(bad, buckets, 32);
            std::cerr << "invalid profile accepted: " << bad << std::endl;
            return 3;
        } catch (const std::invalid_argument&) {}
    }
    return 0;
}
