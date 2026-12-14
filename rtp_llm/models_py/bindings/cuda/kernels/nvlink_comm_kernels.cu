#include "rtp_llm/models_py/bindings/cuda/kernels/nvlink_comm_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace rtp_llm {

namespace {

constexpr uint32_t kWarpSize         = 32u;
constexpr uint32_t kArNumBuffers     = static_cast<uint32_t>(kNvlinkCommArNumBuffers);
constexpr uint32_t kMaxAgBlocks      = static_cast<uint32_t>(kNvlinkCommMaxAgBlocks);
constexpr uint32_t kMaxPackedTensors = static_cast<uint32_t>(kNvlinkCommMaxPackedTensors);
// Top 512 KiB of each AG slot is reserved for zero-barrier self-tagged 64-bit small AG.
constexpr int64_t kTaggedAgReserveBytes = 512 * 1024;

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ int64_t align16_i64(int64_t x) {
    return (x + 15) & ~int64_t{15};
}

// Device PTX primitives (SM80+, PDL guarded by __CUDA_ARCH__ >= 900).
namespace ptx {

template<bool kUsePDL>
__device__ __forceinline__ void pdl_wait_primary() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (kUsePDL) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif
}

template<bool kUsePDL>
__device__ __forceinline__ void pdl_trigger_secondary() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (kUsePDL) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

__device__ __forceinline__ uint4 ld_global_16B(const void* base, uint64_t vec_idx) {
    const uint8_t* addr = static_cast<const uint8_t*>(base) + (vec_idx << 4);
    uint4          val;
    asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(addr)
                 : "memory");
    return val;
}

__device__ __forceinline__ void st_global_16B(uint4 val, void* base, uint64_t vec_idx) {
    uint8_t* addr = static_cast<uint8_t*>(base) + (vec_idx << 4);
    asm volatile("st.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr)
                 : "memory");
}

__device__ __forceinline__ uint4 ld_relaxed_sys_16B(const void* base, uint64_t vec_idx) {
    const uint8_t* addr = static_cast<const uint8_t*>(base) + (vec_idx << 4);
    uint4          val;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(addr)
                 : "memory");
    return val;
}

__device__ __forceinline__ void st_relaxed_sys_16B(uint4 val, void* base, uint64_t vec_idx) {
    uint8_t* addr = static_cast<uint8_t*>(base) + (vec_idx << 4);
    asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr)
                 : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void atom_add_acq_rel_gpu_u64(uint64_t* ptr, uint64_t val) {
    uint64_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(ptr), "l"(val) : "memory");
    (void)old;
}

__device__ __forceinline__ void fence_release_sys() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.release.sys;" ::: "memory");
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_relaxed_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

}  // namespace ptx

// On-device 64-bit epoch counter: low 32b track CTA arrivals, high 32b store monotonic epoch.
struct EpochCounter {
    union {
        uint64_t word;
        uint32_t half[2];
    };

    __device__ __forceinline__ uint32_t load() const {
        return ptx::ld_acquire_gpu_u32(&half[1]);
    }

    __device__ __forceinline__ void commit(uint32_t block_idx, uint32_t num_blocks) {
        const uint64_t delta =
            (block_idx == 0u) ? ((uint64_t{1} << 32) - static_cast<uint64_t>(num_blocks - 1u)) : uint64_t{1};
        ptx::atom_add_acq_rel_gpu_u64(&word, delta);
    }
};
static_assert(sizeof(EpochCounter) == 8, "EpochCounter must match 1x int64 tensor");

// Cache-line-padded per-block cross-GPU monotonic flag bank (128B per block).
struct alignas(128) Semaphore {
    uint32_t arrival[kNvlinkCommMaxWorldSize];
    uint32_t reserved[32 - kNvlinkCommMaxWorldSize];
};
static_assert(sizeof(Semaphore) == kNvlinkCommSemaphoreBytes, "Semaphore must be 128B padded");

template<uint32_t kWorldSize>
__device__ __forceinline__ void ag_barrier_rel_acq(const std::array<Semaphore*, kWorldSize>& sems,
                                                   uint32_t                                  rank,
                                                   uint32_t                                  block_idx,
                                                   uint32_t                                  target_epoch) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        ptx::fence_release_sys();
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            const uint32_t dst = (rank + 1u + step) % kWorldSize;
            ptx::st_relaxed_sys_u32(&sems[dst][block_idx].arrival[rank], target_epoch);
        }
    }
    if (threadIdx.x < kWorldSize - 1u) {
        const uint32_t  src      = (rank + 1u + threadIdx.x) % kWorldSize;
        const uint32_t* flag_ptr = &sems[rank][block_idx].arrival[src];
        while (static_cast<int32_t>(ptx::ld_acquire_sys_u32(flag_ptr) - target_epoch) < 0) {}
    }
    __syncthreads();
}

template<bool kUsePDL>
__device__ __forceinline__ void commit_and_pdl(EpochCounter* counter) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        counter->commit(blockIdx.x, gridDim.x);
    }
    __syncthreads();
    ptx::pdl_trigger_secondary<kUsePDL>();
}

__device__ __forceinline__ uint32_t compute_global_tid() {
    const uint32_t warp_in_cta = threadIdx.x / kWarpSize;
    const uint32_t lane_id     = threadIdx.x % kWarpSize;
    return (blockIdx.x + gridDim.x * warp_in_cta) * kWarpSize + lane_id;
}

// Triple-buffered Lamport push plane (phase = epoch % 3; each slot zeroed immediately after read).
template<uint32_t kWorldSize>
struct PushWorkSpace {
    std::array<uint8_t*, kWorldSize> workspaces;
    EpochCounter*                    counter;
    uint64_t                         slot_bytes;
};

template<uint32_t kWorldSize>
struct PushEpochTriple {
    const PushWorkSpace<kWorldSize>& ws;
    uint64_t                         phase_byte_offset;

    __device__ __forceinline__ explicit PushEpochTriple(const PushWorkSpace<kWorldSize>& workspace): ws(workspace) {
        const uint32_t phase = workspace.counter->load() % kArNumBuffers;
        phase_byte_offset    = static_cast<uint64_t>(phase) * static_cast<uint64_t>(kWorldSize) * workspace.slot_bytes;
    }

    __device__ __forceinline__ uint8_t* slot_ptr(uint32_t dst, uint32_t src) const {
        return ws.workspaces[dst] + phase_byte_offset + static_cast<uint64_t>(src) * ws.slot_bytes;
    }

    __device__ __forceinline__ uint64_t slot_vecs() const {
        return ws.slot_bytes >> 4;
    }
};

// Type traits: Lamport +0.0 -> -0.0 sentinel and FP32-accumulated vector reduction.
template<uint32_t kNegZero>
struct LamportZeroBase {
    static constexpr uint32_t kNegZeroWord = kNegZero;

    __device__ __forceinline__ static uint4 clear_pos_zero(uint4 v) {
        if (v.x == 0u)
            v.x = kNegZeroWord;
        if (v.y == 0u)
            v.y = kNegZeroWord;
        if (v.z == 0u)
            v.z = kNegZeroWord;
        if (v.w == 0u)
            v.w = kNegZeroWord;
        return v;
    }

    __device__ __forceinline__ static bool has_pos_zero(uint4 v) {
        return (v.x == 0u) | (v.y == 0u) | (v.z == 0u) | (v.w == 0u);
    }
};

struct Bf16Vec2Ops {
    using Vec2 = __nv_bfloat162;
    __device__ __forceinline__ static float2 to_f2(Vec2 v) {
        return __bfloat1622float2(v);
    }
    __device__ __forceinline__ static Vec2 from_f2(float2 f) {
        return __float22bfloat162_rn(f);
    }
};

struct Fp16Vec2Ops {
    using Vec2 = __half2;
    __device__ __forceinline__ static float2 to_f2(Vec2 v) {
        return __half22float2(v);
    }
    __device__ __forceinline__ static Vec2 from_f2(float2 f) {
        return __float22half2_rn(f);
    }
};

template<typename Ops>
struct Half16Trait: LamportZeroBase<0x00008000u> {
    using Vec2                             = typename Ops::Vec2;
    static constexpr uint32_t kElemsPerVec = 8u;

    template<uint32_t kWorldSize>
    __device__ __forceinline__ static uint4 reduce_fp32(const uint4 (&vecs)[kWorldSize]) {
        const Vec2* v0 = reinterpret_cast<const Vec2*>(&vecs[0]);
        float2      acc[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            acc[j] = Ops::to_f2(v0[j]);
        }
#pragma unroll
        for (uint32_t i = 1u; i < kWorldSize; ++i) {
            const Vec2* vi = reinterpret_cast<const Vec2*>(&vecs[i]);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float2 f = Ops::to_f2(vi[j]);
                acc[j].x += f.x;
                acc[j].y += f.y;
            }
        }
        uint4 out;
        Vec2* dst = reinterpret_cast<Vec2*>(&out);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            dst[j] = Ops::from_f2(acc[j]);
        }
        return out;
    }

    __device__ __forceinline__ static uint4 add_vec(uint4 a, uint4 b) {
        const Vec2* pa = reinterpret_cast<const Vec2*>(&a);
        const Vec2* pb = reinterpret_cast<const Vec2*>(&b);
        uint4       out;
        Vec2*       dst = reinterpret_cast<Vec2*>(&out);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float2 fa = Ops::to_f2(pa[j]);
            const float2 fb = Ops::to_f2(pb[j]);
            dst[j]          = Ops::from_f2(make_float2(fa.x + fb.x, fa.y + fb.y));
        }
        return out;
    }

    __device__ __forceinline__ static void unpack_fp32(uint4 v, float (&f)[8]) {
        const Vec2* p = reinterpret_cast<const Vec2*>(&v);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float2 tmp = Ops::to_f2(p[j]);
            f[2u * j]        = tmp.x;
            f[2u * j + 1u]   = tmp.y;
        }
    }

    __device__ __forceinline__ static uint4
    pack_rmsnorm(const float (&vals)[8], uint4 w_vec, float inv_rms, float w_off) {
        const Vec2* pw = reinterpret_cast<const Vec2*>(&w_vec);
        uint4       out;
        Vec2*       dst = reinterpret_cast<Vec2*>(&out);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float2 fw = Ops::to_f2(pw[j]);
            dst[j]          = Ops::from_f2(
                make_float2(vals[2u * j] * inv_rms * (fw.x + w_off), vals[2u * j + 1u] * inv_rms * (fw.y + w_off)));
        }
        return out;
    }
};

template<typename T>
struct TypeTrait;

template<>
struct TypeTrait<__nv_bfloat16>: Half16Trait<Bf16Vec2Ops> {};

template<>
struct TypeTrait<__half>: Half16Trait<Fp16Vec2Ops> {};

template<>
struct TypeTrait<float>: LamportZeroBase<0x80000000u> {
    static constexpr uint32_t kElemsPerVec = 4u;

    template<uint32_t kWorldSize>
    __device__ __forceinline__ static uint4 reduce_fp32(const uint4 (&vecs)[kWorldSize]) {
        float4 acc = *reinterpret_cast<const float4*>(&vecs[0]);
#pragma unroll
        for (uint32_t i = 1u; i < kWorldSize; ++i) {
            const float4 fi = *reinterpret_cast<const float4*>(&vecs[i]);
            acc.x += fi.x;
            acc.y += fi.y;
            acc.z += fi.z;
            acc.w += fi.w;
        }
        return *reinterpret_cast<const uint4*>(&acc);
    }

    __device__ __forceinline__ static uint4 add_vec(uint4 a, uint4 b) {
        const float4 fa  = *reinterpret_cast<const float4*>(&a);
        const float4 fb  = *reinterpret_cast<const float4*>(&b);
        const float4 out = make_float4(fa.x + fb.x, fa.y + fb.y, fa.z + fb.z, fa.w + fb.w);
        return *reinterpret_cast<const uint4*>(&out);
    }

    __device__ __forceinline__ static void unpack_fp32(uint4 v, float (&f)[4]) {
        const float4 tmp = *reinterpret_cast<const float4*>(&v);
        f[0]             = tmp.x;
        f[1]             = tmp.y;
        f[2]             = tmp.z;
        f[3]             = tmp.w;
    }

    __device__ __forceinline__ static uint4
    pack_rmsnorm(const float (&vals)[4], uint4 w_vec, float inv_rms, float w_off) {
        const float4 fw  = *reinterpret_cast<const float4*>(&w_vec);
        const float4 out = make_float4(vals[0] * inv_rms * (fw.x + w_off),
                                       vals[1] * inv_rms * (fw.y + w_off),
                                       vals[2] * inv_rms * (fw.z + w_off),
                                       vals[3] * inv_rms * (fw.w + w_off));
        return *reinterpret_cast<const uint4*>(&out);
    }
};

// Shared Lamport peer push / poll+reduce / clear helpers.
template<uint32_t kWorldSize>
__device__ __forceinline__ void
init_peer_push_ptrs(const PushEpochTriple<kWorldSize>& epoch, uint32_t r, uint8_t* (&push_ptrs)[kWorldSize - 1u]) {
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        push_ptrs[step] = epoch.slot_ptr((r + 1u + step) % kWorldSize, r);
    }
}

template<uint32_t kWorldSize>
__device__ __forceinline__ void
lamport_push_peers(uint4 self_vec, uint8_t* const (&push_ptrs)[kWorldSize - 1u], uint64_t vid) {
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        ptx::st_relaxed_sys_16B(self_vec, push_ptrs[step], vid);
    }
}

template<typename Trait, uint32_t kWorldSize>
__device__ __forceinline__ uint4
lamport_poll_reduce(uint8_t* poll_base, uint64_t slot_vecs, uint64_t vid, uint32_t r, uint4 self_vec) {
    uint4 vecs[kWorldSize];
    do {
        bool has_zero = false;
#pragma unroll
        for (uint32_t i = 0u; i < kWorldSize; ++i) {
            if (i != r) {
                vecs[i] = ptx::ld_relaxed_sys_16B(poll_base, i * slot_vecs + vid);
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < kWorldSize; ++i) {
            if (i != r) {
                has_zero |= Trait::has_pos_zero(vecs[i]);
            }
        }
        if (!has_zero) {
            break;
        }
    } while (true);

#pragma unroll
    for (uint32_t i = 0u; i < kWorldSize; ++i) {
        if (i == r) {
            vecs[i] = self_vec;
        }
    }
    return Trait::template reduce_fp32<kWorldSize>(vecs);
}

template<uint32_t kWorldSize>
__device__ __forceinline__ void lamport_clear_peers(uint8_t* poll_base, uint64_t slot_vecs, uint64_t vid, uint32_t r) {
    const uint4 zero_vec = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (uint32_t i = 0u; i < kWorldSize; ++i) {
        if (i != r) {
            ptx::st_relaxed_sys_16B(zero_vec, poll_base, i * slot_vecs + vid);
        }
    }
}

// Unaligned 16B load/store, tail byte copy, and tagged 64B AG helpers.
__device__ __forceinline__ uint4 load_16B_unaligned_safe(const uint8_t* ptr, bool aligned16) {
    if (aligned16) {
        return ptx::ld_global_16B(ptr, 0u);
    }
    uint8_t buf[16];
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        buf[i] = ptr[i];
    }
    uint4 out;
    memcpy(&out, buf, 16u);
    return out;
}

__device__ __forceinline__ void store_16B_unaligned_safe(uint4 val, uint8_t* ptr, bool aligned16) {
    if (aligned16) {
        ptx::st_global_16B(val, ptr, 0u);
        return;
    }
    uint8_t buf[16];
    memcpy(buf, &val, 16u);
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        ptr[i] = buf[i];
    }
}

__device__ __forceinline__ void st_tagged_vec_64B(uint64_t* dst, uint4 v, uint64_t tag_hi) {
    ptx::st_relaxed_sys_u64(dst + 0u, tag_hi | static_cast<uint64_t>(v.x));
    ptx::st_relaxed_sys_u64(dst + 1u, tag_hi | static_cast<uint64_t>(v.y));
    ptx::st_relaxed_sys_u64(dst + 2u, tag_hi | static_cast<uint64_t>(v.z));
    ptx::st_relaxed_sys_u64(dst + 3u, tag_hi | static_cast<uint64_t>(v.w));
}

__device__ __forceinline__ uint4 poll_tagged_vec_64B(const uint64_t* p, uint32_t tag) {
    uint64_t w0, w1, w2, w3;
    do {
        w0 = ptx::ld_relaxed_sys_u64(p + 0u);
        w1 = ptx::ld_relaxed_sys_u64(p + 1u);
        w2 = ptx::ld_relaxed_sys_u64(p + 2u);
        w3 = ptx::ld_relaxed_sys_u64(p + 3u);
    } while ((static_cast<uint32_t>(w0 >> 32) != tag) | (static_cast<uint32_t>(w1 >> 32) != tag)
             | (static_cast<uint32_t>(w2 >> 32) != tag) | (static_cast<uint32_t>(w3 >> 32) != tag));
    return make_uint4(
        static_cast<uint32_t>(w0), static_cast<uint32_t>(w1), static_cast<uint32_t>(w2), static_cast<uint32_t>(w3));
}

__device__ __forceinline__ uint4 load_tail_and_self_copy(
    const uint8_t* in_ptr, uint8_t* self_out, uint64_t tail_off, uint32_t tail_bytes, bool need_self_copy) {
    uint8_t buf[16] = {};
    for (uint32_t b = 0u; b < tail_bytes; ++b) {
        const uint8_t byte_val = in_ptr[tail_off + b];
        buf[b]                 = byte_val;
        if (need_self_copy) {
            self_out[tail_off + b] = byte_val;
        }
    }
    uint4 tv;
    memcpy(&tv, buf, 16u);
    return tv;
}

__device__ __forceinline__ void unpack_tail_16B(uint4 tv, uint8_t* dst, uint64_t tail_off, uint32_t tail_bytes) {
    uint8_t buf[16];
    memcpy(buf, &tv, 16u);
    for (uint32_t b = 0u; b < tail_bytes; ++b) {
        dst[tail_off + b] = buf[b];
    }
}

__device__ __forceinline__ uint32_t find_packed_tensor(uint32_t gv, uint32_t num_tensors, const uint32_t* vec_prefix) {
    uint32_t k = 0u;
    while (k + 1u < num_tensors && gv >= vec_prefix[k + 1u]) {
        ++k;
    }
    return k;
}

// Kernel 1: 1-Shot Triple-Buffered Lamport Push AllReduce
template<uint32_t kWorldSize>
struct AllReducePushParams {
    const void* __restrict__ input;
    void* __restrict__ output;
    uint32_t                  num_vecs;
    uint32_t                  rank;
    PushWorkSpace<kWorldSize> ws;
};

template<typename T, uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void nvlink_allreduce_1shot_push_kernel(
    const __grid_constant__ AllReducePushParams<kWorldSize> params) {
    using Trait                = TypeTrait<T>;
    const uint32_t r           = params.rank;
    const uint32_t num_vecs    = params.num_vecs;
    const uint32_t num_threads = blockDim.x * gridDim.x;
    const uint32_t global_tid  = compute_global_tid();

    ptx::pdl_wait_primary<kUsePDL>();
    const PushEpochTriple<kWorldSize> epoch(params.ws);

    uint8_t* push_ptrs[kWorldSize - 1u];
    init_peer_push_ptrs<kWorldSize>(epoch, r, push_ptrs);
    uint8_t*       poll_base = epoch.slot_ptr(r, 0u);
    const uint64_t slot_vecs = epoch.slot_vecs();

    if (num_vecs <= num_threads) {
        if (global_tid < num_vecs) {
            const uint4 self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, global_tid));
            lamport_push_peers<kWorldSize>(self_vec, push_ptrs, global_tid);
            const uint4 out_vec = lamport_poll_reduce<Trait, kWorldSize>(poll_base, slot_vecs, global_tid, r, self_vec);
            ptx::st_global_16B(out_vec, params.output, global_tid);
            lamport_clear_peers<kWorldSize>(poll_base, slot_vecs, global_tid, r);
        }
    } else {
        for (uint32_t vid = global_tid; vid < num_vecs; vid += num_threads) {
            const uint4 self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
            lamport_push_peers<kWorldSize>(self_vec, push_ptrs, vid);
        }
        for (uint32_t vid = global_tid; vid < num_vecs; vid += num_threads) {
            const uint4 self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
            const uint4 out_vec  = lamport_poll_reduce<Trait, kWorldSize>(poll_base, slot_vecs, vid, r, self_vec);
            ptx::st_global_16B(out_vec, params.output, vid);
            lamport_clear_peers<kWorldSize>(poll_base, slot_vecs, vid, r);
        }
    }

    commit_and_pdl<kUsePDL>(params.ws.counter);
}

// Kernel 2: 2-Shot Triple-Buffered Lamport Push AllReduce
template<typename T, uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(512, 1) void nvlink_allreduce_2shot_push_kernel(
    const __grid_constant__ AllReducePushParams<kWorldSize> params) {
    using Trait                = TypeTrait<T>;
    constexpr uint32_t kFan    = kWorldSize - 1u;
    const uint32_t     r       = params.rank;
    const uint32_t     n_vecs  = params.num_vecs;
    const uint32_t     chunk   = div_ceil_u32(n_vecs, kWorldSize);
    const auto         get_len = [&](uint32_t c) -> uint32_t {
        const uint32_t start = c * chunk;
        return (start < n_vecs) ? min(chunk, n_vecs - start) : 0u;
    };

    const uint32_t num_threads  = blockDim.x * gridDim.x;
    const uint32_t num_warps    = num_threads / kWarpSize;
    const uint32_t warp_in_cta  = threadIdx.x / kWarpSize;
    const uint32_t lane_id      = threadIdx.x % kWarpSize;
    const uint32_t global_warp  = blockIdx.x + gridDim.x * warp_in_cta;
    const uint32_t global_tid   = global_warp * kWarpSize + lane_id;
    const uint32_t peer_slot    = global_warp % kFan;
    const uint32_t peer         = (r + 1u + peer_slot) % kWorldSize;
    const uint32_t group_warps  = num_warps / kFan + (peer_slot < (num_warps % kFan) ? 1u : 0u);
    const uint32_t group_tid    = (global_warp / kFan) * kWarpSize + lane_id;
    const uint32_t group_stride = group_warps * kWarpSize;
    const uint32_t peer_len     = get_len(peer);

    ptx::pdl_wait_primary<kUsePDL>();
    const PushEpochTriple<kWorldSize> epoch(params.ws);

    // Stage 1 (Reduce-Scatter Push)
    {
        uint8_t*       push_ptr = epoch.slot_ptr(peer, r);
        const uint64_t in_base  = static_cast<uint64_t>(peer) * chunk;
        for (uint32_t j = group_tid; j < peer_len; j += group_stride) {
            ptx::st_relaxed_sys_16B(Trait::clear_pos_zero(ptx::ld_global_16B(params.input, in_base + j)), push_ptr, j);
        }
    }

    uint8_t*       poll_base = epoch.slot_ptr(r, 0u);
    const uint64_t slot_vecs = epoch.slot_vecs();

    // Stage 2 (Owner Poll + Reduce + Broadcast Push + Clear Stage-1 slots)
    const uint32_t my_len  = get_len(r);
    const uint64_t my_base = static_cast<uint64_t>(r) * chunk;
    for (uint32_t j = global_tid; j < my_len; j += num_threads) {
        const uint4 self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, my_base + j));
        const uint4 out_vec =
            Trait::clear_pos_zero(lamport_poll_reduce<Trait, kWorldSize>(poll_base, slot_vecs, j, r, self_vec));
#pragma unroll
        for (uint32_t step = 0u; step < kFan; ++step) {
            const uint32_t dst = (r + 1u + step) % kWorldSize;
            ptx::st_relaxed_sys_16B(out_vec, epoch.slot_ptr(dst, r), static_cast<uint64_t>(chunk) + j);
        }
        ptx::st_global_16B(out_vec, params.output, my_base + j);
        lamport_clear_peers<kWorldSize>(poll_base, slot_vecs, j, r);
    }
    __syncthreads();

    // Stage 3 (All-Gather Poll + Store + Clear Stage-2 slots)
    {
        uint8_t*       poll_ptr = epoch.slot_ptr(r, peer);
        const uint64_t out_base = static_cast<uint64_t>(peer) * chunk;
        const uint4    zero_vec = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t j = group_tid; j < peer_len; j += group_stride) {
            const uint64_t slot_vid = static_cast<uint64_t>(chunk) + j;
            uint4          v;
            do {
                v = ptx::ld_relaxed_sys_16B(poll_ptr, slot_vid);
            } while (Trait::has_pos_zero(v));
            ptx::st_global_16B(v, params.output, out_base + j);
            ptx::st_relaxed_sys_16B(zero_vec, poll_ptr, slot_vid);
        }
    }

    commit_and_pdl<kUsePDL>(params.ws.counter);
}

// Kernel 3a: Bit-Exact Multi-Dtype Push-AllGather (Tagged & Barrier paths)
template<uint32_t kWorldSize>
struct PushAgBytesParams {
    std::array<uint8_t*, kWorldSize>   ag_bufs;
    std::array<Semaphore*, kWorldSize> sems;
    EpochCounter*                      epoch_counter;
    const uint8_t*                     input;
    uint8_t*                           output;
    uint64_t                           ag_slot_bytes;
    uint32_t                           rank;
    uint32_t                           dst_offsets[kWorldSize + 1u];
    uint32_t                           slot_offsets[kWorldSize];
};

template<uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void nvlink_push_allgather_bytes_tagged_kernel(
    const __grid_constant__ PushAgBytesParams<kWorldSize> params) {
    const uint32_t r           = params.rank;
    const uint32_t num_threads = gridDim.x * blockDim.x;
    const uint32_t global_tid  = compute_global_tid();

    ptx::pdl_wait_primary<kUsePDL>();
    const uint32_t epoch      = params.epoch_counter->load();
    const uint32_t tag        = epoch + 1u;
    const uint64_t tag_hi     = static_cast<uint64_t>(tag) << 32;
    const uint64_t tagged_off = static_cast<uint64_t>(epoch & 1u) * params.ag_slot_bytes
                                + (params.ag_slot_bytes - static_cast<uint64_t>(kTaggedAgReserveBytes));

    const uint32_t my_dst_off     = params.dst_offsets[r];
    const uint32_t my_vecs        = (params.dst_offsets[r + 1u] - my_dst_off) >> 4;
    const uint8_t* in_ptr         = params.input;
    uint8_t*       self_out       = params.output + my_dst_off;
    const bool     in_aligned16   = (reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u;
    const bool     self_aligned16 = (reinterpret_cast<uintptr_t>(self_out) & 15u) == 0u;
    const bool     need_self_copy = (self_out != in_ptr);

    uint64_t* peer_dst[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst = (r + 1u + step) % kWorldSize;
        peer_dst[step]     = reinterpret_cast<uint64_t*>(params.ag_bufs[dst] + tagged_off + params.slot_offsets[r]);
    }

    for (uint32_t j = global_tid; j < my_vecs; j += num_threads) {
        const uint4 v = load_16B_unaligned_safe(in_ptr + (static_cast<uint64_t>(j) << 4), in_aligned16);
        if (need_self_copy) {
            store_16B_unaligned_safe(v, self_out + (static_cast<uint64_t>(j) << 4), self_aligned16);
        }
        const uint64_t idx = static_cast<uint64_t>(j) << 2;
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            st_tagged_vec_64B(peer_dst[step] + idx, v, tag_hi);
        }
    }

    const uint8_t* my_tagged_slot = params.ag_bufs[r] + tagged_off;
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t  src         = (r + 1u + step) % kWorldSize;
        const uint32_t  src_dst_off = params.dst_offsets[src];
        const uint32_t  src_vecs    = (params.dst_offsets[src + 1u] - src_dst_off) >> 4;
        const uint64_t* src_slot    = reinterpret_cast<const uint64_t*>(my_tagged_slot + params.slot_offsets[src]);
        uint8_t*        dst_out_ptr = params.output + src_dst_off;
        const bool      dst_aligned = (reinterpret_cast<uintptr_t>(dst_out_ptr) & 15u) == 0u;
        for (uint32_t j = global_tid; j < src_vecs; j += num_threads) {
            const uint4 out_v = poll_tagged_vec_64B(src_slot + (static_cast<uint64_t>(j) << 2), tag);
            store_16B_unaligned_safe(out_v, dst_out_ptr + (static_cast<uint64_t>(j) << 4), dst_aligned);
        }
    }

    commit_and_pdl<kUsePDL>(params.epoch_counter);
}

template<uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(512, 1) void nvlink_push_allgather_bytes_kernel(
    const __grid_constant__ PushAgBytesParams<kWorldSize> params) {
    const uint32_t r           = params.rank;
    const uint32_t tid         = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t num_threads = gridDim.x * blockDim.x;

    ptx::pdl_wait_primary<kUsePDL>();
    const uint32_t epoch         = params.epoch_counter->load();
    const uint32_t target_epoch  = epoch + 1u;
    const uint64_t slot_byte_off = static_cast<uint64_t>(epoch & 1u) * params.ag_slot_bytes;

    const uint32_t my_dst_off     = params.dst_offsets[r];
    const uint32_t my_bytes       = params.dst_offsets[r + 1u] - my_dst_off;
    const uint32_t my_vecs        = my_bytes >> 4;
    const uint32_t my_tail        = my_bytes & 15u;
    const uint8_t* in_ptr         = params.input;
    uint8_t*       self_out       = params.output + my_dst_off;
    const bool     in_aligned16   = (reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u;
    const bool     self_aligned16 = (reinterpret_cast<uintptr_t>(self_out) & 15u) == 0u;
    const bool     need_self_copy = (self_out != in_ptr);

    uint8_t* peer_dst[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst = (r + 1u + step) % kWorldSize;
        peer_dst[step]     = params.ag_bufs[dst] + slot_byte_off + params.slot_offsets[r];
    }

    for (uint32_t j = tid; j < my_vecs; j += num_threads) {
        const uint4 v = load_16B_unaligned_safe(in_ptr + (static_cast<uint64_t>(j) << 4), in_aligned16);
        if (need_self_copy) {
            store_16B_unaligned_safe(v, self_out + (static_cast<uint64_t>(j) << 4), self_aligned16);
        }
        lamport_push_peers<kWorldSize>(v, peer_dst, j);
    }

    if (my_tail > 0u && blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint4 tv =
            load_tail_and_self_copy(in_ptr, self_out, static_cast<uint64_t>(my_vecs) << 4, my_tail, need_self_copy);
        lamport_push_peers<kWorldSize>(tv, peer_dst, my_vecs);
    }

    ag_barrier_rel_acq<kWorldSize>(params.sems, r, blockIdx.x, target_epoch);

    const uint8_t* my_ag_slot = params.ag_bufs[r] + slot_byte_off;
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t src          = (r + 1u + step) % kWorldSize;
        const uint32_t src_dst_off  = params.dst_offsets[src];
        const uint32_t src_bytes    = params.dst_offsets[src + 1u] - src_dst_off;
        const uint32_t src_vecs     = src_bytes >> 4;
        const uint32_t src_tail     = src_bytes & 15u;
        const uint8_t* src_slot_ptr = my_ag_slot + params.slot_offsets[src];
        uint8_t*       dst_out_ptr  = params.output + src_dst_off;
        const bool     dst_aligned  = (reinterpret_cast<uintptr_t>(dst_out_ptr) & 15u) == 0u;

        for (uint32_t j = tid; j < src_vecs; j += num_threads) {
            store_16B_unaligned_safe(
                ptx::ld_relaxed_sys_16B(src_slot_ptr, j), dst_out_ptr + (static_cast<uint64_t>(j) << 4), dst_aligned);
        }
        if (src_tail > 0u && blockIdx.x == 0u && threadIdx.x == 0u) {
            unpack_tail_16B(ptx::ld_relaxed_sys_16B(src_slot_ptr, src_vecs),
                            dst_out_ptr,
                            static_cast<uint64_t>(src_vecs) << 4,
                            src_tail);
        }
    }

    commit_and_pdl<kUsePDL>(params.epoch_counter);
}

// Kernel 3b: Fused Multi-Tensor Pack + Push-AllGather + Unpack
template<uint32_t kWorldSize>
struct PackedAgParams {
    std::array<uint8_t*, kWorldSize>   ag_bufs;
    std::array<Semaphore*, kWorldSize> sems;
    EpochCounter*                      epoch_counter;
    uint64_t                           ag_slot_bytes;
    uint32_t                           rank;
    uint32_t                           num_tensors;
    uint32_t                           total_vecs;
    uint32_t                           rank_slot_bytes;
    const uint8_t*                     in_ptrs[kMaxPackedTensors];
    uint8_t*                           out_ptrs[kMaxPackedTensors];
    uint32_t                           in_bytes[kMaxPackedTensors];
    uint32_t                           seg_offsets[kMaxPackedTensors];
    uint32_t                           vec_prefix[kMaxPackedTensors + 1u];
    uint8_t                            has_any_tail;
};

template<uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void nvlink_push_allgather_packed_tagged_kernel(
    const __grid_constant__ PackedAgParams<kWorldSize> params) {
    const uint32_t r           = params.rank;
    const uint32_t num_threads = gridDim.x * blockDim.x;
    const uint32_t global_tid  = compute_global_tid();
    const uint32_t num_tensors = params.num_tensors;
    const uint32_t total_vecs  = params.total_vecs;

    ptx::pdl_wait_primary<kUsePDL>();
    const uint32_t epoch      = params.epoch_counter->load();
    const uint32_t tag        = epoch + 1u;
    const uint64_t tag_hi     = static_cast<uint64_t>(tag) << 32;
    const uint64_t tagged_off = static_cast<uint64_t>(epoch & 1u) * params.ag_slot_bytes
                                + (params.ag_slot_bytes - static_cast<uint64_t>(kTaggedAgReserveBytes));
    const uint64_t rank_tagged_u64s = static_cast<uint64_t>(total_vecs) << 2;

    uint64_t* peer_rank_base[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst = (r + 1u + step) % kWorldSize;
        peer_rank_base[step] =
            reinterpret_cast<uint64_t*>(params.ag_bufs[dst] + tagged_off) + static_cast<uint64_t>(r) * rank_tagged_u64s;
    }
    const uint64_t* my_tagged_base = reinterpret_cast<const uint64_t*>(params.ag_bufs[r] + tagged_off);

    for (uint32_t gv = global_tid; gv < total_vecs; gv += num_threads) {
        const uint32_t k              = find_packed_tensor(gv, num_tensors, params.vec_prefix);
        const uint32_t j              = gv - params.vec_prefix[k];
        const uint8_t* in_ptr         = params.in_ptrs[k];
        const uint32_t bytes_k        = params.in_bytes[k];
        uint8_t*       out_k          = params.out_ptrs[k];
        uint8_t*       self_out       = out_k + static_cast<uint64_t>(r) * bytes_k;
        const bool     in_aligned16   = (reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u;
        const bool     self_aligned16 = (reinterpret_cast<uintptr_t>(self_out) & 15u) == 0u;

        const uint4 v = load_16B_unaligned_safe(in_ptr + (static_cast<uint64_t>(j) << 4), in_aligned16);
        if (self_out != in_ptr) {
            store_16B_unaligned_safe(v, self_out + (static_cast<uint64_t>(j) << 4), self_aligned16);
        }
        const uint64_t idx = static_cast<uint64_t>(gv) << 2;
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            st_tagged_vec_64B(peer_rank_base[step] + idx, v, tag_hi);
        }
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            const uint32_t  src         = (r + 1u + step) % kWorldSize;
            const uint64_t* p           = my_tagged_base + static_cast<uint64_t>(src) * rank_tagged_u64s + idx;
            uint8_t*        dst_out_ptr = out_k + static_cast<uint64_t>(src) * bytes_k;
            const bool      dst_aligned = (reinterpret_cast<uintptr_t>(dst_out_ptr) & 15u) == 0u;
            store_16B_unaligned_safe(
                poll_tagged_vec_64B(p, tag), dst_out_ptr + (static_cast<uint64_t>(j) << 4), dst_aligned);
        }
    }

    commit_and_pdl<kUsePDL>(params.epoch_counter);
}

template<uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(512, 1) void nvlink_push_allgather_packed_kernel(
    const __grid_constant__ PackedAgParams<kWorldSize> params) {
    const uint32_t r           = params.rank;
    const uint32_t tid         = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t num_threads = gridDim.x * blockDim.x;
    const uint32_t num_tensors = params.num_tensors;
    const uint32_t total_vecs  = params.total_vecs;

    ptx::pdl_wait_primary<kUsePDL>();
    const uint32_t epoch         = params.epoch_counter->load();
    const uint32_t target_epoch  = epoch + 1u;
    const uint64_t slot_byte_off = static_cast<uint64_t>(epoch & 1u) * params.ag_slot_bytes;
    const uint64_t my_rank_off   = static_cast<uint64_t>(r) * params.rank_slot_bytes;

    uint8_t* peer_rank_base[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst   = (r + 1u + step) % kWorldSize;
        peer_rank_base[step] = params.ag_bufs[dst] + slot_byte_off + my_rank_off;
    }

    for (uint32_t gv = tid; gv < total_vecs; gv += num_threads) {
        const uint32_t k              = find_packed_tensor(gv, num_tensors, params.vec_prefix);
        const uint32_t j              = gv - params.vec_prefix[k];
        const uint8_t* in_ptr         = params.in_ptrs[k];
        const uint32_t bytes_k        = params.in_bytes[k];
        const uint32_t seg_off        = params.seg_offsets[k];
        uint8_t*       self_out       = params.out_ptrs[k] + static_cast<uint64_t>(r) * bytes_k;
        const bool     in_aligned16   = (reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u;
        const bool     self_aligned16 = (reinterpret_cast<uintptr_t>(self_out) & 15u) == 0u;

        const uint4 v = load_16B_unaligned_safe(in_ptr + (static_cast<uint64_t>(j) << 4), in_aligned16);
        if (self_out != in_ptr) {
            store_16B_unaligned_safe(v, self_out + (static_cast<uint64_t>(j) << 4), self_aligned16);
        }
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            ptx::st_relaxed_sys_16B(v, peer_rank_base[step] + seg_off, j);
        }
    }

    if (params.has_any_tail && blockIdx.x == 0u && threadIdx.x == 0u) {
        for (uint32_t k = 0u; k < num_tensors; ++k) {
            const uint32_t bytes_k = params.in_bytes[k];
            const uint32_t tail_k  = bytes_k & 15u;
            if (tail_k == 0u) {
                continue;
            }
            const uint32_t vecs_k   = bytes_k >> 4;
            const uint8_t* in_ptr   = params.in_ptrs[k];
            uint8_t*       self_out = params.out_ptrs[k] + static_cast<uint64_t>(r) * bytes_k;
            const uint32_t seg_off  = params.seg_offsets[k];
            const uint4    tv       = load_tail_and_self_copy(
                in_ptr, self_out, static_cast<uint64_t>(vecs_k) << 4, tail_k, self_out != in_ptr);
#pragma unroll
            for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
                ptx::st_relaxed_sys_16B(tv, peer_rank_base[step] + seg_off, vecs_k);
            }
        }
    }

    ag_barrier_rel_acq<kWorldSize>(params.sems, r, blockIdx.x, target_epoch);

    const uint8_t* my_ag_slot = params.ag_bufs[r] + slot_byte_off;
    for (uint32_t gv = tid; gv < total_vecs; gv += num_threads) {
        const uint32_t k       = find_packed_tensor(gv, num_tensors, params.vec_prefix);
        const uint32_t j       = gv - params.vec_prefix[k];
        const uint32_t bytes_k = params.in_bytes[k];
        const uint32_t seg_off = params.seg_offsets[k];
        uint8_t*       out_k   = params.out_ptrs[k];

        uint4 loaded[kWorldSize - 1u];
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            const uint32_t src = (r + 1u + step) % kWorldSize;
            loaded[step] =
                ptx::ld_relaxed_sys_16B(my_ag_slot + static_cast<uint64_t>(src) * params.rank_slot_bytes + seg_off, j);
        }
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            const uint32_t src         = (r + 1u + step) % kWorldSize;
            uint8_t*       dst_out_ptr = out_k + static_cast<uint64_t>(src) * bytes_k;
            const bool     dst_aligned = (reinterpret_cast<uintptr_t>(dst_out_ptr) & 15u) == 0u;
            store_16B_unaligned_safe(loaded[step], dst_out_ptr + (static_cast<uint64_t>(j) << 4), dst_aligned);
        }
    }

    if (params.has_any_tail && blockIdx.x == 0u && threadIdx.x == 0u) {
        for (uint32_t k = 0u; k < num_tensors; ++k) {
            const uint32_t bytes_k = params.in_bytes[k];
            const uint32_t tail_k  = bytes_k & 15u;
            if (tail_k == 0u) {
                continue;
            }
            const uint32_t vecs_k  = bytes_k >> 4;
            const uint32_t seg_off = params.seg_offsets[k];
            uint8_t*       out_k   = params.out_ptrs[k];
#pragma unroll
            for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
                const uint32_t src = (r + 1u + step) % kWorldSize;
                const uint8_t* src_slot_ptr =
                    my_ag_slot + static_cast<uint64_t>(src) * params.rank_slot_bytes + seg_off;
                unpack_tail_16B(ptx::ld_relaxed_sys_16B(src_slot_ptr, vecs_k),
                                out_k + static_cast<uint64_t>(src) * bytes_k,
                                static_cast<uint64_t>(vecs_k) << 4,
                                tail_k);
            }
        }
    }

    commit_and_pdl<kUsePDL>(params.epoch_counter);
}

// Kernel 4: Fused 1-Shot Lamport Push AllReduce [+ Residual Add] + RMSNorm
template<uint32_t kWorldSize>
struct AllReduceRmsNormParams {
    const void* __restrict__ input;
    const void* __restrict__ residual;
    const void* __restrict__ weight;
    void* __restrict__ norm_out;
    void* __restrict__ residual_out;
    float                     eps;
    float                     weight_offset;
    uint32_t                  num_tokens;
    uint32_t                  hidden_size;
    uint32_t                  row_vecs;
    uint32_t                  rank;
    PushWorkSpace<kWorldSize> ws;
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float
block_compute_inv_rms(float sq_sum, float* smem_sq, float* smem_inv_rms, uint32_t hidden_size, float eps) {
    const uint32_t lane    = threadIdx.x & (kWarpSize - 1u);
    const uint32_t warp    = threadIdx.x / kWarpSize;
    const uint32_t n_warps = blockDim.x / kWarpSize;
    sq_sum                 = warp_reduce_sum(sq_sum);
    if (lane == 0u) {
        smem_sq[warp] = sq_sum;
    }
    __syncthreads();
    if (warp == 0u) {
        float block_sq = warp_reduce_sum((lane < n_warps) ? smem_sq[lane] : 0.0f);
        if (lane == 0u) {
            *smem_inv_rms = rsqrtf(block_sq / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();
    return *smem_inv_rms;
}

template<typename Trait, uint32_t kWorldSize, bool kHasResidual>
__device__ __forceinline__ uint4 reduce_residual_and_sq(const AllReduceRmsNormParams<kWorldSize>& params,
                                                        uint8_t*                                  poll_base,
                                                        uint64_t                                  slot_vecs,
                                                        uint64_t                                  vid,
                                                        uint4                                     self_vec,
                                                        float (&vals)[Trait::kElemsPerVec],
                                                        float& sq_sum) {
    uint4 val_vec = lamport_poll_reduce<Trait, kWorldSize>(poll_base, slot_vecs, vid, params.rank, self_vec);
    lamport_clear_peers<kWorldSize>(poll_base, slot_vecs, vid, params.rank);
    if constexpr (kHasResidual) {
        val_vec = Trait::add_vec(val_vec, ptx::ld_global_16B(params.residual, vid));
        if (params.residual_out != nullptr) {
            ptx::st_global_16B(val_vec, params.residual_out, vid);
        }
    }
    Trait::unpack_fp32(val_vec, vals);
#pragma unroll
    for (uint32_t j = 0u; j < Trait::kElemsPerVec; ++j) {
        sq_sum = fmaf(vals[j], vals[j], sq_sum);
    }
    return val_vec;
}

template<typename T, uint32_t kWorldSize, bool kHasResidual, bool kSingleVecPerThread, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void nvlink_allreduce_residual_rmsnorm_kernel(
    const __grid_constant__ AllReduceRmsNormParams<kWorldSize> params) {
    using Trait                     = TypeTrait<T>;
    constexpr uint32_t kElemsPerVec = Trait::kElemsPerVec;
    const uint32_t     r            = params.rank;
    const uint32_t     tx           = threadIdx.x;
    const uint32_t     row_vecs     = params.row_vecs;

    ptx::pdl_wait_primary<kUsePDL>();
    const PushEpochTriple<kWorldSize> epoch(params.ws);

    uint8_t* push_ptrs[kWorldSize - 1u];
    init_peer_push_ptrs<kWorldSize>(epoch, r, push_ptrs);
    uint8_t*       poll_base = epoch.slot_ptr(r, 0u);
    const uint64_t slot_vecs = epoch.slot_vecs();
    const uint64_t row_base  = static_cast<uint64_t>(blockIdx.x) * row_vecs;

    __shared__ float smem_sq[32];
    __shared__ float smem_inv_rms;
    float            sq_sum = 0.0f;

    if constexpr (kSingleVecPerThread) {
        float vals[kElemsPerVec];
        if (tx < row_vecs) {
            const uint64_t vid      = row_base + tx;
            const uint4    self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
            lamport_push_peers<kWorldSize>(self_vec, push_ptrs, vid);
            reduce_residual_and_sq<Trait, kWorldSize, kHasResidual>(
                params, poll_base, slot_vecs, vid, self_vec, vals, sq_sum);
        }
        const float inv_rms = block_compute_inv_rms(sq_sum, smem_sq, &smem_inv_rms, params.hidden_size, params.eps);
        if (tx < row_vecs) {
            const uint4 w_vec = ptx::ld_global_16B(params.weight, tx);
            ptx::st_global_16B(
                Trait::pack_rmsnorm(vals, w_vec, inv_rms, params.weight_offset), params.norm_out, row_base + tx);
        }
    } else {
        for (uint32_t hvec = tx; hvec < row_vecs; hvec += blockDim.x) {
            const uint64_t vid      = row_base + hvec;
            const uint4    self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
            lamport_push_peers<kWorldSize>(self_vec, push_ptrs, vid);
        }
        for (uint32_t hvec = tx; hvec < row_vecs; hvec += blockDim.x) {
            const uint64_t vid      = row_base + hvec;
            const uint4    self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
            float          vals[kElemsPerVec];
            const uint4    val_vec = reduce_residual_and_sq<Trait, kWorldSize, kHasResidual>(
                params, poll_base, slot_vecs, vid, self_vec, vals, sq_sum);
            ptx::st_global_16B(val_vec, params.norm_out, vid);
        }
        const float inv_rms = block_compute_inv_rms(sq_sum, smem_sq, &smem_inv_rms, params.hidden_size, params.eps);
        for (uint32_t hvec = tx; hvec < row_vecs; hvec += blockDim.x) {
            const uint64_t vid = row_base + hvec;
            float          vals[kElemsPerVec];
            Trait::unpack_fp32(ptx::ld_global_16B(params.norm_out, vid), vals);
            const uint4 w_vec = ptx::ld_global_16B(params.weight, hvec);
            ptx::st_global_16B(Trait::pack_rmsnorm(vals, w_vec, inv_rms, params.weight_offset), params.norm_out, vid);
        }
    }

    commit_and_pdl<kUsePDL>(params.ws.counter);
}

// Host launch, dispatch, and validation helpers.
struct DeviceInfo {
    uint32_t sm_count = 0u;
    int      cc_major = 0;
};

DeviceInfo get_device_info(int device_id) {
    static constexpr int kMaxCachedDevices = 32;
    static DeviceInfo    cache[kMaxCachedDevices];
    if (device_id >= 0 && device_id < kMaxCachedDevices && cache[device_id].sm_count > 0u) {
        return cache[device_id];
    }
    int sm_count = 0, cc_major = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id) == cudaSuccess,
                "cudaDeviceGetAttribute(MultiProcessorCount) failed");
    TORCH_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device_id) == cudaSuccess,
                "cudaDeviceGetAttribute(ComputeCapabilityMajor) failed");
    const DeviceInfo info{static_cast<uint32_t>(sm_count), cc_major};
    if (device_id >= 0 && device_id < kMaxCachedDevices) {
        cache[device_id] = info;
    }
    return info;
}

template<typename KernelFn, typename ParamsT>
void launch_with_optional_pdl(
    KernelFn kernel, dim3 grid, dim3 block, cudaStream_t stream, bool use_pdl, const ParamsT& params) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (use_pdl) {
        cudaLaunchConfig_t  cfg                         = {};
        cudaLaunchAttribute attr                        = {};
        cfg.gridDim                                     = grid;
        cfg.blockDim                                    = block;
        cfg.stream                                      = stream;
        attr.id                                         = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs                                       = &attr;
        cfg.numAttrs                                    = 1;
        const cudaError_t err                           = cudaLaunchKernelEx(&cfg, kernel, params);
        TORCH_CHECK(err == cudaSuccess, "nvlink_comm cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
        return;
    }
#else
    (void)use_pdl;
#endif
    kernel<<<grid, block, 0, stream>>>(params);
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "nvlink_comm kernel launch failed: ", cudaGetErrorString(err));
}

template<typename Fn>
void dispatch_bool(bool flag, Fn&& fn) {
    if (flag) {
        fn(std::true_type{});
    } else {
        fn(std::false_type{});
    }
}

void choose_1shot_launch(uint32_t num_vecs, uint32_t sm_count, uint32_t& num_blocks, uint32_t& block_size) {
    for (const uint32_t bs : {32u, 64u, 128u, 256u, 512u}) {
        const uint32_t blocks = div_ceil_u32(num_vecs, bs);
        if (blocks <= sm_count) {
            block_size = bs;
            num_blocks = std::max(1u, blocks);
            return;
        }
    }
    block_size = 1024u;
    num_blocks = std::min(sm_count, std::max(1u, div_ceil_u32(num_vecs, block_size)));
}

void choose_2shot_launch(
    uint32_t num_vecs, uint32_t world_size, uint32_t sm_count, uint32_t& num_blocks, uint32_t& block_size) {
    const uint32_t chunk_vecs = div_ceil_u32(num_vecs, world_size);
    const uint32_t fan        = world_size - 1u;
    num_blocks                = std::min(sm_count, std::max(fan, div_ceil_u32(num_vecs, 256u)));
    uint32_t bs               = 128u;
    for (const uint32_t cand : {128u, 256u, 512u}) {
        bs = cand;
        if (div_ceil_u32(std::max(chunk_vecs, num_vecs / 2u), cand) <= num_blocks) {
            break;
        }
    }
    block_size = std::min(std::max(bs, div_ceil_u32(fan, num_blocks) * kWarpSize), 512u);
}

void choose_ag_launch(uint32_t work_vecs, uint32_t sm_count, uint32_t& num_blocks, uint32_t& block_size) {
    const uint32_t cap_blocks = std::min(sm_count, kMaxAgBlocks);
    block_size                = (work_vecs <= 2048u) ? 128u : ((work_vecs <= 8192u) ? 256u : 512u);
    num_blocks                = std::max(1u, std::min(cap_blocks, div_ceil_u32(work_vecs, block_size)));
}

template<typename Fn>
void dispatch_world_size(int64_t world_size, Fn&& fn) {
    switch (world_size) {
        case 2:
            fn(std::integral_constant<uint32_t, 2u>{});
            break;
        case 4:
            fn(std::integral_constant<uint32_t, 4u>{});
            break;
        case 8:
            fn(std::integral_constant<uint32_t, 8u>{});
            break;
        default:
            TORCH_CHECK(false, "nvlink_comm only supports world_size in {2, 4, 8}, got ", world_size);
    }
}

template<typename Fn>
void dispatch_ar_dtype(at::ScalarType dtype, Fn&& fn) {
    switch (dtype) {
        case at::kBFloat16:
            fn(static_cast<__nv_bfloat16*>(nullptr));
            break;
        case at::kHalf:
            fn(static_cast<__half*>(nullptr));
            break;
        case at::kFloat:
            fn(static_cast<float*>(nullptr));
            break;
        default:
            TORCH_CHECK(false, "nvlink_comm AllReduce only supports bfloat16, float16, float32, got ", dtype);
    }
}

void validate_world_rank_epoch(const torch::Tensor& epoch_counter, int64_t rank, int64_t world_size) {
    TORCH_CHECK(
        world_size == 2 || world_size == 4 || world_size == 8, "world_size must be in {2, 4, 8}, got ", world_size);
    TORCH_CHECK(rank >= 0 && rank < world_size, "invalid rank ", rank, " for world_size ", world_size);
    TORCH_CHECK(epoch_counter.is_cuda() && epoch_counter.scalar_type() == at::kLong && epoch_counter.numel() >= 1
                    && epoch_counter.is_contiguous(),
                "epoch_counter must be a contiguous CUDA int64 tensor with >= 1 element");
}

void validate_common_ar_args(const torch::Tensor&        input,
                             const torch::Tensor&        output,
                             const std::vector<int64_t>& peer_ar_ptrs,
                             const torch::Tensor&        ar_epoch_counter,
                             int64_t                     rank,
                             int64_t                     world_size,
                             int64_t                     slot_bytes) {
    validate_world_rank_epoch(ar_epoch_counter, rank, world_size);
    TORCH_CHECK(static_cast<int64_t>(peer_ar_ptrs.size()) == world_size,
                "peer_ar_ptrs size mismatch: ",
                peer_ar_ptrs.size(),
                " vs ",
                world_size);
    TORCH_CHECK(input.is_cuda() && output.is_cuda(), "input and output must be CUDA tensors");
    TORCH_CHECK(input.device() == output.device() && input.device() == ar_epoch_counter.device(),
                "all tensors must be on the same CUDA device");
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous(), "input and output must be contiguous");
    TORCH_CHECK(input.scalar_type() == output.scalar_type(), "input and output dtypes must match");
    TORCH_CHECK(input.numel() == output.numel(), "input and output numel must match");
    TORCH_CHECK(slot_bytes > 0 && (slot_bytes % 16) == 0, "slot_bytes must be positive and 16B aligned");
    const int64_t nbytes = input.numel() * input.element_size();
    TORCH_CHECK((nbytes % 16) == 0, "AllReduce payload nbytes must be a multiple of 16, got ", nbytes);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) % 16) == 0
                    && (reinterpret_cast<uintptr_t>(output.data_ptr()) % 16) == 0,
                "AllReduce input and output data_ptr must be 16-byte aligned");
}

void validate_aligned_matching_tensor(const torch::Tensor& t, const torch::Tensor& ref, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.is_contiguous() && t.scalar_type() == ref.scalar_type()
                    && t.sizes() == ref.sizes(),
                name,
                " must match input device, dtype, shape, and contiguity");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) == 0, name, " must be 16B aligned");
}

template<uint32_t kW>
void init_push_workspace(PushWorkSpace<kW>&          ws,
                         const std::vector<int64_t>& peer_ar_ptrs,
                         const torch::Tensor&        ar_epoch_counter,
                         int64_t                     slot_bytes) {
    ws.counter    = reinterpret_cast<EpochCounter*>(ar_epoch_counter.data_ptr());
    ws.slot_bytes = static_cast<uint64_t>(slot_bytes);
    for (uint32_t i = 0u; i < kW; ++i) {
        ws.workspaces[i] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(peer_ar_ptrs[i]));
    }
}

template<bool kTwoShot>
void launch_ar_push_common(const torch::Tensor&        input,
                           torch::Tensor&              output,
                           const std::vector<int64_t>& peer_ar_ptrs,
                           const torch::Tensor&        ar_epoch_counter,
                           int64_t                     rank,
                           int64_t                     world_size,
                           int64_t                     slot_bytes) {
    validate_common_ar_args(input, output, peer_ar_ptrs, ar_epoch_counter, rank, world_size, slot_bytes);
    const int64_t nbytes = input.numel() * input.element_size();
    if (nbytes == 0) {
        return;
    }
    const int64_t num_vecs_i64 = nbytes / 16;
    TORCH_CHECK(num_vecs_i64 <= std::numeric_limits<uint32_t>::max(), "num_vecs overflow");
    if constexpr (kTwoShot) {
        const int64_t chunk_vecs = (num_vecs_i64 + world_size - 1) / world_size;
        TORCH_CHECK(2 * chunk_vecs * 16 <= slot_bytes,
                    "2-shot push AllReduce requires 2 * chunk_bytes (",
                    2 * chunk_vecs * 16,
                    ") <= slot_bytes (",
                    slot_bytes,
                    ")");
    } else {
        TORCH_CHECK(
            nbytes <= slot_bytes, "1-shot push AllReduce nbytes (", nbytes, ") exceeds slot_bytes (", slot_bytes, ")");
    }

    const c10::cuda::CUDAGuard device_guard(input.device());
    const cudaStream_t         stream     = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    const DeviceInfo           dev_info   = get_device_info(input.get_device());
    uint32_t                   num_blocks = 1u, block_size = kTwoShot ? 128u : 64u;
    if constexpr (kTwoShot) {
        choose_2shot_launch(static_cast<uint32_t>(num_vecs_i64),
                            static_cast<uint32_t>(world_size),
                            dev_info.sm_count,
                            num_blocks,
                            block_size);
    } else {
        choose_1shot_launch(static_cast<uint32_t>(num_vecs_i64), dev_info.sm_count, num_blocks, block_size);
    }

    dispatch_world_size(world_size, [&](auto w_tag) {
        constexpr uint32_t      kW = decltype(w_tag)::value;
        AllReducePushParams<kW> params{};
        params.input    = input.data_ptr();
        params.output   = output.data_ptr();
        params.num_vecs = static_cast<uint32_t>(num_vecs_i64);
        params.rank     = static_cast<uint32_t>(rank);
        init_push_workspace<kW>(params.ws, peer_ar_ptrs, ar_epoch_counter, slot_bytes);

        dispatch_ar_dtype(input.scalar_type(), [&](auto* type_tag) {
            using T = std::remove_pointer_t<decltype(type_tag)>;
            dispatch_bool(dev_info.cc_major >= 9, [&](auto pdl_tag) {
                constexpr bool kUsePDL = decltype(pdl_tag)::value;
                if constexpr (kTwoShot) {
                    launch_with_optional_pdl(nvlink_allreduce_2shot_push_kernel<T, kW, kUsePDL>,
                                             dim3(num_blocks),
                                             dim3(block_size),
                                             stream,
                                             kUsePDL,
                                             params);
                } else {
                    launch_with_optional_pdl(nvlink_allreduce_1shot_push_kernel<T, kW, kUsePDL>,
                                             dim3(num_blocks),
                                             dim3(block_size),
                                             stream,
                                             kUsePDL,
                                             params);
                }
            });
        });
    });
}

}  // namespace

// Public C++ Entry Points
void nvlink_allreduce_1shot_push(const torch::Tensor&        input,
                                 torch::Tensor&              output,
                                 const std::vector<int64_t>& peer_ar_ptrs,
                                 const torch::Tensor&        ar_epoch_counter,
                                 int64_t                     rank,
                                 int64_t                     world_size,
                                 int64_t                     slot_bytes) {
    launch_ar_push_common<false>(input, output, peer_ar_ptrs, ar_epoch_counter, rank, world_size, slot_bytes);
}

void nvlink_allreduce_2shot_push(const torch::Tensor&        input,
                                 torch::Tensor&              output,
                                 const std::vector<int64_t>& peer_ar_ptrs,
                                 const torch::Tensor&        ar_epoch_counter,
                                 int64_t                     rank,
                                 int64_t                     world_size,
                                 int64_t                     slot_bytes) {
    launch_ar_push_common<true>(input, output, peer_ar_ptrs, ar_epoch_counter, rank, world_size, slot_bytes);
}

void nvlink_push_allgather_bytes(const torch::Tensor&        input,
                                 torch::Tensor&              output,
                                 const std::vector<int64_t>& peer_ag_ptrs,
                                 const std::vector<int64_t>& peer_sem_ptrs,
                                 const torch::Tensor&        ag_epoch_counter,
                                 const std::vector<int64_t>& dst_byte_offsets,
                                 int64_t                     rank,
                                 int64_t                     world_size,
                                 int64_t                     ag_slot_bytes) {
    validate_world_rank_epoch(ag_epoch_counter, rank, world_size);
    TORCH_CHECK(static_cast<int64_t>(peer_ag_ptrs.size()) == world_size
                    && static_cast<int64_t>(peer_sem_ptrs.size()) == world_size,
                "peer pointer count mismatch");
    TORCH_CHECK(input.is_cuda() && output.is_cuda() && input.device() == output.device()
                    && input.device() == ag_epoch_counter.device(),
                "input, output, and ag_epoch_counter must be on the same CUDA device");
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous(), "input and output must be contiguous");

    const int64_t in_nbytes  = input.numel() * input.element_size();
    const int64_t out_nbytes = output.numel() * output.element_size();

    std::array<int64_t, kNvlinkCommMaxWorldSize + 1> offsets{};
    if (dst_byte_offsets.empty()) {
        for (int64_t i = 0; i <= world_size; ++i) {
            offsets[i] = i * in_nbytes;
        }
    } else {
        TORCH_CHECK(static_cast<int64_t>(dst_byte_offsets.size()) == world_size + 1,
                    "dst_byte_offsets must be empty or have length world_size + 1");
        TORCH_CHECK(dst_byte_offsets[0] == 0, "dst_byte_offsets[0] must be 0");
        for (int64_t i = 0; i <= world_size; ++i) {
            offsets[i] = dst_byte_offsets[i];
            if (i > 0) {
                TORCH_CHECK(offsets[i] >= offsets[i - 1], "dst_byte_offsets must be non-decreasing");
            }
        }
    }

    const int64_t total_out_bytes = offsets[world_size];
    if (total_out_bytes == 0) {
        return;
    }
    TORCH_CHECK(offsets[rank + 1] - offsets[rank] == in_nbytes,
                "rank ",
                rank,
                " input nbytes (",
                in_nbytes,
                ") does not match dst_byte_offsets slice (",
                offsets[rank + 1] - offsets[rank],
                ")");
    TORCH_CHECK(out_nbytes >= total_out_bytes, "output buffer too small: ", out_nbytes, " < ", total_out_bytes);
    TORCH_CHECK(total_out_bytes <= std::numeric_limits<uint32_t>::max(), "total_out_bytes exceeds uint32");

    std::array<int64_t, kNvlinkCommMaxWorldSize> slot_offs{};
    int64_t                                      slot_cursor   = 0;
    uint32_t                                     max_rank_vecs = 0u;
    bool                                         all_aligned16 = true;
    for (int64_t i = 0; i < world_size; ++i) {
        const int64_t rb = offsets[i + 1] - offsets[i];
        slot_offs[i]     = slot_cursor;
        slot_cursor += align16_i64(rb);
        max_rank_vecs = std::max(max_rank_vecs, static_cast<uint32_t>((rb + 15) / 16));
        if ((rb & 15) != 0) {
            all_aligned16 = false;
        }
    }

    const bool    has_tagged_reserve = (ag_slot_bytes >= 2 * kTaggedAgReserveBytes);
    const int64_t barrier_cap        = has_tagged_reserve ? (ag_slot_bytes - kTaggedAgReserveBytes) : ag_slot_bytes;
    const bool    use_tagged = has_tagged_reserve && all_aligned16 && (slot_cursor * 2 <= kTaggedAgReserveBytes);
    if (!use_tagged) {
        TORCH_CHECK(slot_cursor <= barrier_cap,
                    "Push-AllGather required aligned slot bytes (",
                    slot_cursor,
                    ") exceeds Barrier-AG capacity (",
                    barrier_cap,
                    ")");
    } else {
        for (int64_t i = 0; i < world_size; ++i) {
            slot_offs[i] *= 2;
        }
    }

    const c10::cuda::CUDAGuard device_guard(input.device());
    const cudaStream_t         stream     = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    const DeviceInfo           dev_info   = get_device_info(input.get_device());
    uint32_t                   num_blocks = 1u, block_size = 64u;
    if (use_tagged) {
        choose_1shot_launch(std::max(1u, max_rank_vecs), dev_info.sm_count, num_blocks, block_size);
    } else {
        choose_ag_launch(max_rank_vecs, dev_info.sm_count, num_blocks, block_size);
    }

    dispatch_world_size(world_size, [&](auto w_tag) {
        constexpr uint32_t    kW = decltype(w_tag)::value;
        PushAgBytesParams<kW> params{};
        params.epoch_counter = reinterpret_cast<EpochCounter*>(ag_epoch_counter.data_ptr());
        params.input         = reinterpret_cast<const uint8_t*>(input.data_ptr());
        params.output        = reinterpret_cast<uint8_t*>(output.data_ptr());
        params.ag_slot_bytes = static_cast<uint64_t>(ag_slot_bytes);
        params.rank          = static_cast<uint32_t>(rank);
        for (uint32_t i = 0u; i < kW; ++i) {
            params.ag_bufs[i]      = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(peer_ag_ptrs[i]));
            params.sems[i]         = reinterpret_cast<Semaphore*>(static_cast<uintptr_t>(peer_sem_ptrs[i]));
            params.dst_offsets[i]  = static_cast<uint32_t>(offsets[i]);
            params.slot_offsets[i] = static_cast<uint32_t>(slot_offs[i]);
        }
        params.dst_offsets[kW] = static_cast<uint32_t>(offsets[kW]);

        dispatch_bool(use_tagged, [&](auto tagged_tag) {
            dispatch_bool(dev_info.cc_major >= 9, [&](auto pdl_tag) {
                constexpr bool kTagged = decltype(tagged_tag)::value;
                constexpr bool kUsePDL = decltype(pdl_tag)::value;
                if constexpr (kTagged) {
                    launch_with_optional_pdl(nvlink_push_allgather_bytes_tagged_kernel<kW, kUsePDL>,
                                             dim3(num_blocks),
                                             dim3(block_size),
                                             stream,
                                             kUsePDL,
                                             params);
                } else {
                    launch_with_optional_pdl(nvlink_push_allgather_bytes_kernel<kW, kUsePDL>,
                                             dim3(num_blocks),
                                             dim3(block_size),
                                             stream,
                                             kUsePDL,
                                             params);
                }
            });
        });
    });
}

void nvlink_push_allgather_packed(const std::vector<torch::Tensor>& inputs,
                                  const std::vector<torch::Tensor>& outputs,
                                  const std::vector<int64_t>&       peer_ag_ptrs,
                                  const std::vector<int64_t>&       peer_sem_ptrs,
                                  const torch::Tensor&              ag_epoch_counter,
                                  int64_t                           rank,
                                  int64_t                           world_size,
                                  int64_t                           ag_slot_bytes) {
    TORCH_CHECK(!inputs.empty() && inputs.size() <= kMaxPackedTensors,
                "inputs must contain 1..",
                kMaxPackedTensors,
                " tensors, got ",
                inputs.size());
    TORCH_CHECK(inputs.size() == outputs.size(), "inputs and outputs length mismatch");
    validate_world_rank_epoch(ag_epoch_counter, rank, world_size);
    TORCH_CHECK(static_cast<int64_t>(peer_ag_ptrs.size()) == world_size
                    && static_cast<int64_t>(peer_sem_ptrs.size()) == world_size,
                "peer pointer count mismatch");

    const auto                                   device          = inputs[0].device();
    int64_t                                      rank_slot_bytes = 0;
    uint32_t                                     total_vecs      = 0u;
    uint8_t                                      has_any_tail    = 0u;
    std::array<uint32_t, kMaxPackedTensors>      bytes_arr{};
    std::array<uint32_t, kMaxPackedTensors>      seg_off_arr{};
    std::array<uint32_t, kMaxPackedTensors + 1u> vec_prefix_arr{};

    for (size_t k = 0; k < inputs.size(); ++k) {
        const auto& in_t  = inputs[k];
        const auto& out_t = outputs[k];
        TORCH_CHECK(in_t.is_cuda() && out_t.is_cuda() && in_t.device() == device && out_t.device() == device,
                    "all packed tensors must be on the same CUDA device");
        TORCH_CHECK(in_t.is_contiguous() && out_t.is_contiguous(),
                    "all packed input/output tensors must be contiguous");
        const int64_t in_b  = in_t.numel() * in_t.element_size();
        const int64_t out_b = out_t.numel() * out_t.element_size();
        TORCH_CHECK(out_b == in_b * world_size,
                    "output[",
                    k,
                    "] nbytes (",
                    out_b,
                    ") must equal world_size * input[",
                    k,
                    "] nbytes (",
                    in_b * world_size,
                    ")");
        TORCH_CHECK(in_b <= std::numeric_limits<uint32_t>::max(), "tensor nbytes overflow");
        seg_off_arr[k] = static_cast<uint32_t>(rank_slot_bytes);
        bytes_arr[k]   = static_cast<uint32_t>(in_b);
        rank_slot_bytes += align16_i64(in_b);
        total_vecs += static_cast<uint32_t>(in_b >> 4);
        vec_prefix_arr[k + 1] = total_vecs;
        if ((in_b & 15) != 0) {
            has_any_tail = 1u;
        }
    }

    if (rank_slot_bytes == 0) {
        return;
    }
    const bool    has_tagged_reserve = (ag_slot_bytes >= 2 * kTaggedAgReserveBytes);
    const int64_t barrier_cap        = has_tagged_reserve ? (ag_slot_bytes - kTaggedAgReserveBytes) : ag_slot_bytes;
    const int64_t tagged_total_bytes = static_cast<int64_t>(total_vecs) * 32 * world_size;
    const bool    use_tagged         = has_tagged_reserve && (has_any_tail == 0u) && (total_vecs > 0u)
                            && (tagged_total_bytes <= kTaggedAgReserveBytes);
    if (!use_tagged) {
        TORCH_CHECK(rank_slot_bytes * world_size <= barrier_cap,
                    "Packed Push-AllGather total bytes (",
                    rank_slot_bytes * world_size,
                    ") exceeds Barrier-AG capacity (",
                    barrier_cap,
                    ")");
    }
    TORCH_CHECK(ag_epoch_counter.device() == device, "ag_epoch_counter device mismatch");

    const c10::cuda::CUDAGuard device_guard(device);
    const cudaStream_t         stream     = at::cuda::getCurrentCUDAStream(device.index()).stream();
    const DeviceInfo           dev_info   = get_device_info(device.index());
    uint32_t                   num_blocks = 1u, block_size = 64u;
    if (use_tagged) {
        choose_1shot_launch(total_vecs, dev_info.sm_count, num_blocks, block_size);
    } else {
        choose_ag_launch(std::max(1u, total_vecs), dev_info.sm_count, num_blocks, block_size);
    }

    dispatch_world_size(world_size, [&](auto w_tag) {
        constexpr uint32_t kW = decltype(w_tag)::value;
        PackedAgParams<kW> params{};
        params.epoch_counter   = reinterpret_cast<EpochCounter*>(ag_epoch_counter.data_ptr());
        params.ag_slot_bytes   = static_cast<uint64_t>(ag_slot_bytes);
        params.rank            = static_cast<uint32_t>(rank);
        params.num_tensors     = static_cast<uint32_t>(inputs.size());
        params.total_vecs      = total_vecs;
        params.rank_slot_bytes = static_cast<uint32_t>(rank_slot_bytes);
        params.has_any_tail    = has_any_tail;
        for (uint32_t i = 0u; i < kW; ++i) {
            params.ag_bufs[i] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(peer_ag_ptrs[i]));
            params.sems[i]    = reinterpret_cast<Semaphore*>(static_cast<uintptr_t>(peer_sem_ptrs[i]));
        }
        for (size_t k = 0; k < inputs.size(); ++k) {
            params.in_ptrs[k]     = reinterpret_cast<const uint8_t*>(inputs[k].data_ptr());
            params.out_ptrs[k]    = reinterpret_cast<uint8_t*>(outputs[k].data_ptr());
            params.in_bytes[k]    = bytes_arr[k];
            params.seg_offsets[k] = seg_off_arr[k];
            params.vec_prefix[k]  = vec_prefix_arr[k];
        }
        params.vec_prefix[inputs.size()] = total_vecs;

        dispatch_bool(use_tagged, [&](auto tagged_tag) {
            dispatch_bool(dev_info.cc_major >= 9, [&](auto pdl_tag) {
                constexpr bool kTagged = decltype(tagged_tag)::value;
                constexpr bool kUsePDL = decltype(pdl_tag)::value;
                if constexpr (kTagged) {
                    launch_with_optional_pdl(nvlink_push_allgather_packed_tagged_kernel<kW, kUsePDL>,
                                             dim3(num_blocks),
                                             dim3(block_size),
                                             stream,
                                             kUsePDL,
                                             params);
                } else {
                    launch_with_optional_pdl(nvlink_push_allgather_packed_kernel<kW, kUsePDL>,
                                             dim3(num_blocks),
                                             dim3(block_size),
                                             stream,
                                             kUsePDL,
                                             params);
                }
            });
        });
    });
}

void nvlink_allreduce_residual_rmsnorm(const torch::Tensor&                input,
                                       const std::optional<torch::Tensor>& residual,
                                       const torch::Tensor&                weight,
                                       torch::Tensor&                      norm_out,
                                       const std::optional<torch::Tensor>& residual_out,
                                       double                              eps,
                                       double                              weight_offset,
                                       const std::vector<int64_t>&         peer_ar_ptrs,
                                       const torch::Tensor&                ar_epoch_counter,
                                       int64_t                             rank,
                                       int64_t                             world_size,
                                       int64_t                             slot_bytes) {
    validate_common_ar_args(input, norm_out, peer_ar_ptrs, ar_epoch_counter, rank, world_size, slot_bytes);
    TORCH_CHECK(input.dim() == 2 && norm_out.dim() == 2, "input and norm_out must be 2D [num_tokens, hidden_size]");
    TORCH_CHECK(input.sizes() == norm_out.sizes(), "input and norm_out shape mismatch");
    TORCH_CHECK(weight.is_cuda() && weight.device() == input.device() && weight.is_contiguous()
                    && weight.scalar_type() == input.scalar_type() && weight.dim() == 1
                    && weight.size(0) == input.size(1),
                "weight must be contiguous 1D [hidden_size] matching input device and dtype");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16) == 0, "weight must be 16B aligned");

    const int64_t num_tokens  = input.size(0);
    const int64_t hidden_size = input.size(1);
    if (num_tokens == 0 || hidden_size == 0) {
        return;
    }
    const int64_t row_bytes = hidden_size * input.element_size();
    TORCH_CHECK((row_bytes % 16) == 0, "hidden_size * sizeof(T) must be a multiple of 16 bytes");
    const int64_t nbytes = num_tokens * row_bytes;
    TORCH_CHECK(
        nbytes <= slot_bytes, "fused AllReduce+RMSNorm nbytes (", nbytes, ") exceeds slot_bytes (", slot_bytes, ")");

    const bool  has_residual = residual.has_value();
    const void* res_ptr      = nullptr;
    void*       res_out_ptr  = nullptr;
    if (has_residual) {
        validate_aligned_matching_tensor(residual.value(), input, "residual");
        res_ptr = residual.value().data_ptr();
        if (residual_out.has_value()) {
            validate_aligned_matching_tensor(residual_out.value(), input, "residual_out");
            res_out_ptr = residual_out.value().data_ptr();
        }
    }

    const uint32_t row_vecs   = static_cast<uint32_t>(row_bytes / 16);
    const bool     single_vec = (row_vecs <= 1024u);
    const uint32_t block_size = single_vec ? std::min(1024u, div_ceil_u32(row_vecs, kWarpSize) * kWarpSize) : 1024u;

    const c10::cuda::CUDAGuard device_guard(input.device());
    const cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    const DeviceInfo           dev_info = get_device_info(input.get_device());

    dispatch_world_size(world_size, [&](auto w_tag) {
        constexpr uint32_t         kW = decltype(w_tag)::value;
        AllReduceRmsNormParams<kW> params{};
        params.input         = input.data_ptr();
        params.residual      = res_ptr;
        params.weight        = weight.data_ptr();
        params.norm_out      = norm_out.data_ptr();
        params.residual_out  = res_out_ptr;
        params.eps           = static_cast<float>(eps);
        params.weight_offset = static_cast<float>(weight_offset);
        params.num_tokens    = static_cast<uint32_t>(num_tokens);
        params.hidden_size   = static_cast<uint32_t>(hidden_size);
        params.row_vecs      = row_vecs;
        params.rank          = static_cast<uint32_t>(rank);
        init_push_workspace<kW>(params.ws, peer_ar_ptrs, ar_epoch_counter, slot_bytes);

        dispatch_ar_dtype(input.scalar_type(), [&](auto* type_tag) {
            using T = std::remove_pointer_t<decltype(type_tag)>;
            dispatch_bool(has_residual, [&](auto res_tag) {
                dispatch_bool(single_vec, [&](auto single_tag) {
                    dispatch_bool(dev_info.cc_major >= 9, [&](auto pdl_tag) {
                        constexpr bool kRes    = decltype(res_tag)::value;
                        constexpr bool kSingle = decltype(single_tag)::value;
                        constexpr bool kUsePDL = decltype(pdl_tag)::value;
                        launch_with_optional_pdl(
                            nvlink_allreduce_residual_rmsnorm_kernel<T, kW, kRes, kSingle, kUsePDL>,
                            dim3(static_cast<uint32_t>(num_tokens)),
                            dim3(block_size),
                            stream,
                            kUsePDL,
                            params);
                    });
                });
            });
        });
    });
}

}  // namespace rtp_llm
