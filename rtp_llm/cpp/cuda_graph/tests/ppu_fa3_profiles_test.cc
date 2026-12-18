#include "rtp_llm/cpp/cuda_graph/ppu_fa3_profiles.h"

#include <iostream>

using namespace rtp_llm;

int main() {
    const std::vector<int> buckets{64, 128, 192, 1536};
    if (!parsePpuFa3Profiles("", buckets, 32).empty()) {
        return 1;
    }
    auto p = parsePpuFa3Profiles("192:4:64,192:4:192,1536:32:64", buckets, 32);
    if (p.size() != 3 || p[0].key >= 0 || p[0].key == p[1].key || !p[0].accepts(192, 3, 144, 48)
        || p[0].accepts(192, 5, 160, 32) || p[0].accepts(192, 3, 144, 80)
        || p[0].accepts(192, 3, 127, 45) || p[0].accepts(128, 2, 120, 60)
        || !p[2].accepts(1536, 32, 1536, 48) || p[2].accepts(1536, 33, 1536, 48)) {
        return 2;
    }
    for (auto bad : {"64:1:0", "192:2:64", "128:2", "64:1:64,", "64:1:64,64:1:64", "64:32:64",
                     "64:33:64", "256:4:64", "64:0:64", "192:4:193", "64:1:999999999999"}) {
        try {
            parsePpuFa3Profiles(bad, buckets, 32);
            std::cerr << "invalid profile accepted: " << bad << std::endl;
            return 3;
        } catch (const std::invalid_argument&) {}
    }
    return 0;
}
