#ifndef ___HGGC_BF16_EXTEND_H___
#define ___HGGC_BF16_EXTEND_H___

#if defined(__HGGCCC__)
#include "hgrt/details/hggc_bf16_libdevice_declares.h"

#ifndef __HGGC_BF16_DECL__
#define __HGGC_BF16_DECL__ static __device__ __inline__
#endif

__HGGC_BF16_DECL__ __ppu_bfloat162 atomicAdd_block(__ppu_bfloat162* address, __ppu_bfloat162 val) { return __UI_AS_BF2(__ppukernel_atomicAdd_2bf16(__PBF2_AS_PUI(address), __BF2_AS_UI(val))); }
__HGGC_BF16_DECL__ __ppu_bfloat16 atomicAdd_block(__ppu_bfloat16* address, __ppu_bfloat16 val) { return __US_AS_BF(__ppukernel_atomicAdd_bf16(__PBF_AS_PUS(address), __BF_AS_US(val))); }

__HGGC_BF16_DECL__ __ppu_bfloat162 atomicAdd_system(__ppu_bfloat162* address, __ppu_bfloat162 val) { return __UI_AS_BF2(__ppukernel_atomicAdd_2bf16(__PBF2_AS_PUI(address), __BF2_AS_UI(val))); }
__HGGC_BF16_DECL__ __ppu_bfloat16 atomicAdd_system(__ppu_bfloat16* address, __ppu_bfloat16 val) { return __US_AS_BF(__ppukernel_atomicAdd_bf16(__PBF_AS_PUS(address), __BF_AS_US(val))); }

__HGGC_BF16_DECL__ __ppu_bfloat16 __ldce(const __ppu_bfloat16* ptr) { return __US_AS_BF(__ppukernel_ldce_bf16(__PBF_AS_PCUS(ptr))); }
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldce(const __ppu_bfloat162* ptr) { return __UI_AS_BF2(__ppukernel_ldce_2bf16(__PBF2_AS_PCUI(ptr))); }
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldbl(const __ppu_bfloat16* ptr) { return __US_AS_BF(__ppukernel_ldbl_bf16(__PBF_AS_PCUS(ptr))); }
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldbl(const __ppu_bfloat162* ptr) { return __UI_AS_BF2(__ppukernel_ldbl_2bf16(__PBF2_AS_PCUI(ptr))); }
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldba(const __ppu_bfloat16* ptr) { return __US_AS_BF(__ppukernel_ldba_bf16(__PBF_AS_PCUS(ptr))); }
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldba(const __ppu_bfloat162* ptr) { return __UI_AS_BF2(__ppukernel_ldba_2bf16(__PBF2_AS_PCUI(ptr))); }
__HGGC_BF16_DECL__ void __stbl(__ppu_bfloat16* ptr, __ppu_bfloat16 value) { return __ppukernel_stbl_bf16(__PBF_AS_PUS(ptr), __BF_AS_US(value)); }
__HGGC_BF16_DECL__ void __stbl(__ppu_bfloat162* ptr, __ppu_bfloat162 value) { return __ppukernel_stbl_2bf16(__PBF2_AS_PUI(ptr), __BF2_AS_UI(value)); }
__HGGC_BF16_DECL__ void __stba(__ppu_bfloat16* ptr, __ppu_bfloat16 value) { return __ppukernel_stba_bf16(__PBF_AS_PUS(ptr), __BF_AS_US(value)); }
__HGGC_BF16_DECL__ void __stba(__ppu_bfloat162* ptr, __ppu_bfloat162 value) { return __ppukernel_stba_2bf16(__PBF2_AS_PUI(ptr), __BF2_AS_UI(value)); }

__HGGC_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rn_relu(const float a)
{
    __ppu_bfloat16 val;
    val = __US_AS_BF(__ppukernel_float2bfloat16_rn_ctrl_bf16(a, 4/*CNVT_CTRL_RELU*/));
    return val;
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rz_relu(const float a)
{
    __ppu_bfloat16 val;
    val = __US_AS_BF(__ppukernel_float2bfloat16_rz_ctrl_bf16(a, 4/*CNVT_CTRL_RELU*/));
    return val;
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __floats2bfloat162_rn_relu(const float a, const float b)
{
    __ppu_bfloat162 val;
    val = __UI_AS_BF2(__ppukernel_floats2bfloat162_rn_ctrl_2bf16(b, a, 4/*CNVT_CTRL_RELU*/));
    return val;
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __floats2bfloat162_rz_relu(const float a, const float b)
{
    __ppu_bfloat162 val;
    val = __UI_AS_BF2(__ppukernel_floats2bfloat162_rz_ctrl_2bf16(b, a, 4/*CNVT_CTRL_RELU*/));
    return val;
}

#ifdef __HGGC_BF16_DECL__
#undef __HGGC_BF16_DECL__
#endif

#endif // __HGGCCC__
#endif // ___HGGC_BF16_EXTEND_H___