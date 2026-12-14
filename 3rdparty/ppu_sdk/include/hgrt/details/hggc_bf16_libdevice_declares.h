/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * This software and the accompanying documentation are proprietary to
 * T-Head and are furnished pursuant to, and subject to, a written
 * license agreement executed between T-Head and the recipient.
 * Unauthorized copying, distribution, or disclosure in whole or in
 * part is strictly prohibited.
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS. T-HEAD EXPRESSLY
 * DISCLAIMS ALL WARRANTIES, WHETHER EXPRESS, IMPLIED, STATUTORY, OR
 * OTHERWISE, INCLUDING BUT NOT LIMITED TO WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE, AND
 * NON-INFRINGEMENT.
 *
 * IN NO EVENT SHALL T-HEAD BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES ARISING
 * OUT OF OR IN CONNECTION WITH THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGES.
 *
 * Recipients are required to retain this notice in all copies and
 * derivative works.
 */

#if !defined(__HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__)
#warning "hgrt/hggc_bf16_libdevice_declares.h is for internal use, always inlucde hggc_runtime.h"
#define __HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__
#define __UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_BF16_LIBDEVICE_DECLARES_H__
#endif

#ifndef ___HGGC_BF16_LIBDEVICE_DECLARES_H___
#define ___HGGC_BF16_LIBDEVICE_DECLARES_H___

#define __BF_AS_US(var) ({ \
  __ppu_bfloat16 __tmp = var; \
  unsigned short __ret = *(reinterpret_cast<unsigned short *>(&(__tmp))); \
  __ret; \
})
#define __BF_AS_CUS(var) ({ \
  __ppu_bfloat16 __tmp = var; \
  const unsigned short __ret = *(reinterpret_cast<const unsigned short *>(&(__tmp))); \
  __ret; \
})
#define __BF2_AS_UI(var) ({ \
  __ppu_bfloat162 __tmp = var; \
  unsigned int __ret = *(reinterpret_cast<unsigned int *>(&(__tmp))); \
  __ret; \
})
#define __BF2_AS_CUI(var) ({ \
  __ppu_bfloat162 __tmp = var; \
  const unsigned int __ret = *(reinterpret_cast<const unsigned int *>(&(__tmp))); \
  __ret; \
})

#define __PBF_AS_PUS(var) reinterpret_cast<unsigned short *>(var)
#define __PBF_AS_PCUS(var) reinterpret_cast<const unsigned short *>(var)
#define __PBF2_AS_PUI(var) reinterpret_cast<unsigned int *>(var)
#define __PBF2_AS_PCUI(var) reinterpret_cast<const unsigned int *>(var)
  
#define __US_AS_BF(var) ({ \
  unsigned short __tmp = var; \
  __ppu_bfloat16 __ret = *(reinterpret_cast<__ppu_bfloat16 *>(&(__tmp))); \
  __ret; \
})
#define __US_AS_CBF(var) ({ \
  unsigned short __tmp = var; \
  const __ppu_bfloat16 __ret = *(reinterpret_cast<const __ppu_bfloat16 *>(&(__tmp))); \
  __ret; \
})
#define __UI_AS_BF2(var) ({ \
  unsigned int __tmp = var; \
  __ppu_bfloat162 __ret = *(reinterpret_cast<__ppu_bfloat162 *>(&(__tmp))); \
  __ret; \
})
#define __UI_AS_CBF2(var) ({ \
  unsigned int __tmp = var; \
  const __ppu_bfloat162 __ret = *(reinterpret_cast<const __ppu_bfloat162 *>(&(__tmp))); \
  __ret; \
})
  
#define __PUS_AS_PBF(var) reinterpret_cast<__ppu_bfloat16 *>(var)
#define __PUS_AS_PCBF(var) reinterpret_cast<const __ppu_bfloat16 *>(var)
#define __PUI_AS_PBF2(var) reinterpret_cast<__ppu_bfloat162 *>(var)
#define __PUI_AS_PCBF2(var) reinterpret_cast<const __ppu_bfloat162 *>(var)

#if defined(__cplusplus)
extern "C" {
#endif

#define __DEVICE__ __device__ __device_builtin__

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bfloat16 Arithmetic Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ unsigned int __ppumath_h2div_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned short __ppumath_habs_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_hadd_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hadd_sat_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hdiv_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hfma_bf16(const unsigned short a, const unsigned short b, const unsigned short c);
__DEVICE__ unsigned short __ppumath_hfma_relu_bf16(const unsigned short a, const unsigned short b, const unsigned short c);
__DEVICE__ unsigned short __ppumath_hfma_sat_bf16(const unsigned short a, const unsigned short b, const unsigned short c);
__DEVICE__ unsigned short __ppumath_hmul_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hmul_sat_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hneg_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_hsub_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hsub_sat_bf16(const unsigned short a, const unsigned short b);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bfloat162 Arithmetic Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ unsigned int __ppumath_habs2_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_hadd2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hadd2_sat_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hfma2_2bf16(const unsigned int a, const unsigned int b, const unsigned int c);
__DEVICE__ unsigned int __ppumath_hfma2_relu_2bf16(const unsigned int a, const unsigned int b, const unsigned int c);
__DEVICE__ unsigned int __ppumath_hfma2_sat_2bf16(const unsigned int a, const unsigned int b, const unsigned int c);
__DEVICE__ unsigned int __ppumath_hmul2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hmul2_sat_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hneg2_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_hsub2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hsub2_sat_2bf16(const unsigned int a, const unsigned int b);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bfloat16 Comparison Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ bool __ppumath_heq_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hequ_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hge_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hgeu_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hgt_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hgtu_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ int __ppumath_hisinf_bf16(const unsigned short a);
__DEVICE__ bool __ppumath_hisnan_bf16(const unsigned short a);
__DEVICE__ bool __ppumath_hle_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hleu_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hlt_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hltu_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hmax_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hmax_nan_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hmin_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppumath_hmin_nan_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hne_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ bool __ppumath_hneu_bf16(const unsigned short a, const unsigned short b);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bfloat162 Comparison Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ bool __ppumath_hbeq2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hbequ2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hbge2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hbgeu2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hbgt2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hbgtu2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hble2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hbleu2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hblt2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hbltu2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hbne2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ bool __ppumath_hbneu2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_heq2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hequ2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hge2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hgeu2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hgt2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hgtu2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hisnan2_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_hle2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hleu2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hlt2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hltu2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hmax2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hmax2_nan_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hmin2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hmin2_nan_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hne2_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned int __ppumath_hneu2_2bf16(const unsigned int a, const unsigned int b);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bfloat16 Precision Conversion And Data Movement
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ float2 __ppukernel_bfloat1622float2_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppukernel_bfloat162bfloat162_bf16(const unsigned short a);
__DEVICE__ float __ppukernel_bfloat162float_bf16(const unsigned short a);
__DEVICE__ int __ppukernel_bfloat162int_rd_bf16(unsigned short h);
__DEVICE__ int __ppukernel_bfloat162int_rn_bf16(unsigned short h);
__DEVICE__ int __ppukernel_bfloat162int_ru_bf16(unsigned short h);
__DEVICE__ int __ppukernel_bfloat162int_rz_bf16(unsigned short h);
__DEVICE__ long long int __ppukernel_bfloat162ll_rd_bf16(unsigned short h);
__DEVICE__ long long int __ppukernel_bfloat162ll_rn_bf16(unsigned short h);
__DEVICE__ long long int __ppukernel_bfloat162ll_ru_bf16(unsigned short h);
__DEVICE__ long long int __ppukernel_bfloat162ll_rz_bf16(unsigned short h);
__DEVICE__ short int __ppukernel_bfloat162short_rd_bf16(unsigned short h);
__DEVICE__ short int __ppukernel_bfloat162short_rn_bf16(unsigned short h);
__DEVICE__ short int __ppukernel_bfloat162short_ru_bf16(unsigned short h);
__DEVICE__ short int __ppukernel_bfloat162short_rz_bf16(unsigned short h);
__DEVICE__ unsigned int __ppukernel_bfloat162uint_rd_bf16(unsigned short h);
__DEVICE__ unsigned int __ppukernel_bfloat162uint_rn_bf16(unsigned short h);
__DEVICE__ unsigned int __ppukernel_bfloat162uint_ru_bf16(unsigned short h);
__DEVICE__ unsigned int __ppukernel_bfloat162uint_rz_bf16(unsigned short h);
__DEVICE__ unsigned long long int __ppukernel_bfloat162ull_rd_bf16(unsigned short h);
__DEVICE__ unsigned long long int __ppukernel_bfloat162ull_rn_bf16(unsigned short h);
__DEVICE__ unsigned long long int __ppukernel_bfloat162ull_ru_bf16(unsigned short h);
__DEVICE__ unsigned long long int __ppukernel_bfloat162ull_rz_bf16(unsigned short h);
__DEVICE__ unsigned short int __ppukernel_bfloat162ushort_rd_bf16(unsigned short h);
__DEVICE__ unsigned short int __ppukernel_bfloat162ushort_rn_bf16(unsigned short h);
__DEVICE__ unsigned short int __ppukernel_bfloat162ushort_ru_bf16(unsigned short h);
__DEVICE__ unsigned short int __ppukernel_bfloat162ushort_rz_bf16(unsigned short h);
__DEVICE__ short int __ppukernel_bfloat16_as_short_bf16(const unsigned short h);
__DEVICE__ unsigned short int __ppukernel_bfloat16_as_ushort_bf16(const unsigned short h);
__DEVICE__ unsigned short __ppukernel_double2bfloat16_bf16(const double  a);
__DEVICE__ unsigned int __ppukernel_float22bfloat162_rn_2bf16(const float2 a);
__DEVICE__ unsigned short __ppukernel_float2bfloat16_bf16(const float  a);
__DEVICE__ unsigned int __ppukernel_float2bfloat162_rn_2bf16(const float  a);
__DEVICE__ unsigned short __ppukernel_float2bfloat16_rd_bf16(const float  a);
__DEVICE__ unsigned short __ppukernel_float2bfloat16_rn_bf16(const float  a);
__DEVICE__ unsigned short __ppukernel_float2bfloat16_ru_bf16(const float  a);
__DEVICE__ unsigned short __ppukernel_float2bfloat16_rz_bf16(const float  a);
__DEVICE__ unsigned short __ppukernel_float2bfloat16_rn_ctrl_bf16(const float  a, unsigned int ctrl);
__DEVICE__ unsigned short __ppukernel_float2bfloat16_rz_ctrl_bf16(const float  a, unsigned int ctrl);
__DEVICE__ unsigned int __ppukernel_floats2bfloat162_rn_2bf16(const float  a, const float  b);
__DEVICE__ unsigned int __ppukernel_floats2bfloat162_rz_2bf16(const float  a, const float  b);
__DEVICE__ unsigned int __ppukernel_floats2bfloat162_rn_ctrl_2bf16(const float  a, const float  b, unsigned int ctrl);
__DEVICE__ unsigned int __ppukernel_floats2bfloat162_rz_ctrl_2bf16(const float  a, const float  b, unsigned int ctrl);
__DEVICE__ unsigned int __ppukernel_halves2bfloat162_bf16(const unsigned short a, const unsigned short b);
__DEVICE__ unsigned short __ppukernel_high2bfloat16_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppukernel_high2bfloat162_2bf16(const unsigned int a);
__DEVICE__ float __ppukernel_high2float_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppukernel_highs2bfloat162_2bf16(const unsigned int a, const unsigned int b);
__DEVICE__ unsigned short __ppukernel_int2bfloat16_rd_bf16(int  i);
__DEVICE__ unsigned short __ppukernel_int2bfloat16_rn_bf16(int  i);
__DEVICE__ unsigned short __ppukernel_int2bfloat16_ru_bf16(int  i);
__DEVICE__ unsigned short __ppukernel_int2bfloat16_rz_bf16(int  i);
__DEVICE__ unsigned short __ppukernel_ldca_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ldca_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ldcg_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ldcg_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ldcs_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ldcs_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ldcv_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ldcv_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ldg_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ldg_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ld_smem_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ld_smem_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ldlu_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ldlu_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ldce_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ldce_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ldbl_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ldbl_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ldba_bf16(const unsigned short* ptr);
__DEVICE__ unsigned int __ppukernel_ldba_2bf16(const unsigned int* ptr);
__DEVICE__ unsigned short __ppukernel_ll2bfloat16_rd_bf16(long long int i);
__DEVICE__ unsigned short __ppukernel_ll2bfloat16_rn_bf16(long long int i);
__DEVICE__ unsigned short __ppukernel_ll2bfloat16_ru_bf16(long long int i);
__DEVICE__ unsigned short __ppukernel_ll2bfloat16_rz_bf16(long long int i);
__DEVICE__ unsigned short __ppukernel_low2bfloat16_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppukernel_low2bfloat162_2bf16(const unsigned int a);
__DEVICE__ float __ppukernel_low2float_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppukernel_lowhigh2highlow_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppukernel_lows2bfloat162_2bf16(const unsigned int a, const unsigned int b);

#if !defined warpSize && !defined __local_warpSize
#define warpSize    32
#define __local_warpSize
#endif

__DEVICE__ unsigned short __ppukernel_shfl_down_sync_bf16(unsigned mask, unsigned short var, unsigned int  delta, int  width = warpSize);
__DEVICE__ unsigned int __ppukernel_shfl_down_sync_2bf16(unsigned mask, unsigned int var, unsigned int  delta, int  width = warpSize);
__DEVICE__ unsigned short __ppukernel_shfl_sync_bf16(unsigned mask, unsigned short var, int  delta, int  width = warpSize);
__DEVICE__ unsigned int __ppukernel_shfl_sync_2bf16(unsigned mask, unsigned int var, int  delta, int  width = warpSize);
__DEVICE__ unsigned short __ppukernel_shfl_up_sync_bf16(unsigned mask, unsigned short var, unsigned int  delta, int  width = warpSize);
__DEVICE__ unsigned int __ppukernel_shfl_up_sync_2bf16(unsigned mask, unsigned int var, unsigned int  delta, int  width = warpSize);
__DEVICE__ unsigned short __ppukernel_shfl_xor_sync_bf16(unsigned mask, unsigned short var, int  delta, int  width = warpSize);
__DEVICE__ unsigned int __ppukernel_shfl_xor_sync_2bf16(unsigned mask, unsigned int var, int  delta, int  width = warpSize);

#if defined(__local_warpSize)
#undef warpSize
#undef __local_warpSize
#endif

__DEVICE__ unsigned short __ppukernel_short2bfloat16_rd_bf16(short int i);
__DEVICE__ unsigned short __ppukernel_short2bfloat16_rn_bf16(short int i);
__DEVICE__ unsigned short __ppukernel_short2bfloat16_ru_bf16(short int i);
__DEVICE__ unsigned short __ppukernel_short2bfloat16_rz_bf16(short int i);
__DEVICE__ unsigned short __ppukernel_short_as_bfloat16_bf16(const short int i);
__DEVICE__ void __ppukernel_stcg_bf16(unsigned short* ptr, unsigned short value);
__DEVICE__ void __ppukernel_stcg_2bf16(unsigned int* ptr, unsigned int value);
__DEVICE__ void __ppukernel_stcs_bf16(unsigned short* ptr, unsigned short value);
__DEVICE__ void __ppukernel_stcs_2bf16(unsigned int* ptr, unsigned int value);
__DEVICE__ void __ppukernel_stwb_bf16(unsigned short* ptr, unsigned short value);
__DEVICE__ void __ppukernel_stwb_2bf16(unsigned int* ptr, unsigned int value);
__DEVICE__ void __ppukernel_stwt_bf16(unsigned short* ptr, unsigned short value);
__DEVICE__ void __ppukernel_stwt_2bf16(unsigned int* ptr, unsigned int value);
__DEVICE__ void __ppukernel_stbl_bf16(unsigned short* ptr, unsigned short value);
__DEVICE__ void __ppukernel_stbl_2bf16(unsigned int* ptr, unsigned int value);
__DEVICE__ void __ppukernel_stba_bf16(unsigned short* ptr, unsigned short value);
__DEVICE__ void __ppukernel_stba_2bf16(unsigned int* ptr, unsigned int value);
__DEVICE__ unsigned short __ppukernel_uint2bfloat16_rd_bf16(unsigned int  i);
__DEVICE__ unsigned short __ppukernel_uint2bfloat16_rn_bf16(unsigned int  i);
__DEVICE__ unsigned short __ppukernel_uint2bfloat16_ru_bf16(unsigned int  i);
__DEVICE__ unsigned short __ppukernel_uint2bfloat16_rz_bf16(unsigned int  i);
__DEVICE__ unsigned short __ppukernel_ull2bfloat16_rd_bf16(unsigned long long int i);
__DEVICE__ unsigned short __ppukernel_ull2bfloat16_rn_bf16(unsigned long long int i);
__DEVICE__ unsigned short __ppukernel_ull2bfloat16_ru_bf16(unsigned long long int i);
__DEVICE__ unsigned short __ppukernel_ull2bfloat16_rz_bf16(unsigned long long int i);
__DEVICE__ unsigned short __ppukernel_ushort2bfloat16_rd_bf16(unsigned short int i);
__DEVICE__ unsigned short __ppukernel_ushort2bfloat16_rn_bf16(unsigned short int i);
__DEVICE__ unsigned short __ppukernel_ushort2bfloat16_ru_bf16(unsigned short int i);
__DEVICE__ unsigned short __ppukernel_ushort2bfloat16_rz_bf16(unsigned short int i);
__DEVICE__ unsigned short __ppukernel_ushort_as_bfloat16_bf16(const unsigned short int i);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bfloat16 Math Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ unsigned short __ppumath_ceil_bf16(const unsigned short h);
__DEVICE__ unsigned short __ppumath_cos_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_exp_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_exp10_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_exp2_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_floor_bf16(const unsigned short h);
__DEVICE__ unsigned short __ppumath_log_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_log10_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_log2_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_rcp_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_rint_bf16(const unsigned short h);
__DEVICE__ unsigned short __ppumath_rsqrt_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_sin_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_sqrt_bf16(const unsigned short a);
__DEVICE__ unsigned short __ppumath_trunc_bf16(const unsigned short h);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Bfloat162 Math Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ unsigned int __ppumath_ceil_2bf16(const unsigned int h);
__DEVICE__ unsigned int __ppumath_cos_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_exp_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_exp10_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_exp2_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_floor_2bf16(const unsigned int h);
__DEVICE__ unsigned int __ppumath_log_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_log10_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_log2_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_rcp_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_rint_2bf16(const unsigned int h);
__DEVICE__ unsigned int __ppumath_rsqrt_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_sin_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_sqrt_2bf16(const unsigned int a);
__DEVICE__ unsigned int __ppumath_trunc_2bf16(const unsigned int h);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Atomic op
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ unsigned int __ppukernel_atomicAdd_2bf16(unsigned int* address, unsigned int val);
__DEVICE__ unsigned short __ppukernel_atomicAdd_bf16(unsigned short* address, unsigned short val);

#undef __DEVICE__

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // ___HGGC_BF16_LIBDEVICE_DECLARES_H___

#if defined(__UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_BF16_LIBDEVICE_DECLARES_H__)
#undef __HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__
#undef __UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_BF16_LIBDEVICE_DECLARES_H__
#endif
