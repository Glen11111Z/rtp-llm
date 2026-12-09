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
#warning "hgrt/details/hggc_fp16_libdevice_declares.h is for internal use, always inlucde hggc_runtime.h"
#define __HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__
#define __UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_FP16_LIBDEVICE_DECLARES_H__
#endif

#ifndef ___HGGC_FP16_LIBDEVICE_DECLARES_H___
#define ___HGGC_FP16_LIBDEVICE_DECLARES_H___

#define __H_AS_US(var) ({ \
 __half __tmp = var; \
 unsigned short __ret = *(reinterpret_cast<unsigned short *>(&(__tmp))); \
 __ret; \
})
#define __H_AS_CUS(var) ({ \
  __half __tmp = var; \
  const unsigned short __ret = *(reinterpret_cast<const unsigned short *>(&(__tmp))); \
  __ret; \
})
#define __H2_AS_UI(var) ({ \
  __half2 __tmp = var; \
  unsigned int __ret = *(reinterpret_cast<unsigned int *>(&(__tmp))); \
  __ret; \
})
#define __H2_AS_CUI(var) ({ \
  __half2 __tmp = var; \
  const unsigned int __ret = *(reinterpret_cast<const unsigned int *>(&(__tmp))); \
  __ret; \
})

#define __PH_AS_PUS(var) reinterpret_cast<unsigned short *>(var)
#define __PH_AS_PCUS(var) reinterpret_cast<const unsigned short *>(var)
#define __PH2_AS_PUI(var) reinterpret_cast<unsigned int *>(var)
#define __PH2_AS_PCUI(var) reinterpret_cast<const unsigned int *>(var)

#define __US_AS_H(var) ({ \
  unsigned short __tmp = var; \
  __half __ret = *(reinterpret_cast<__half *>(&(__tmp))); \
  __ret; \
})
#define __US_AS_CH(var) ({ \
  unsigned short __tmp = var; \
  const __half __ret = *(reinterpret_cast<const __half *>(&(__tmp))); \
  __ret; \
})
#define __UI_AS_H2(var) ({ \
  unsigned int __tmp = var; \
  __half2 __ret = *(reinterpret_cast<__half2 *>(&(__tmp))); \
  __ret; \
})
#define __UI_AS_CH2(var) ({ \
  unsigned int __tmp = var; \
  const __half2 __ret = *(reinterpret_cast<const __half2 *>(&(var))); \
  __ret; \
})

#define __PUS_AS_PH(var) reinterpret_cast<__half *>(var)
#define __PUS_AS_PCH(var) reinterpret_cast<const __half *>(var)
#define __PUI_AS_PH2(var) reinterpret_cast<__half2 *>(var)
#define __PUI_AS_PCH2(var) reinterpret_cast<const __half2 *>(var)

#if defined(__cplusplus)
extern "C" {
#endif

#define __DEVICE__ __device__ __device_builtin__

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Half Arithmetic Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ __half __ppumath_abs_f16(const __half a);
__DEVICE__ __half __ppumath_add_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_add_sat_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_div_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_fma_f16(const __half a, const __half b, const __half c);
__DEVICE__ __half __ppumath_fma_relu_f16(const __half a, const __half b, const __half c);
__DEVICE__ __half __ppumath_fma_sat_f16(const __half a, const __half b, const __half c);
__DEVICE__ __half __ppumath_mul_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_mul_sat_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_neg_f16(const __half a);
__DEVICE__ __half __ppumath_sub_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_sub_sat_f16(const __half a, const __half b);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Half2 Arithmetic Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ __half2 __ppumath_div_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_abs_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_add_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_add_sat_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_fma_2f16(const __half2 a, const __half2 b, const __half2 c);
__DEVICE__ __half2 __ppumath_fma_relu_2f16(const __half2 a, const __half2 b, const __half2 c);
__DEVICE__ __half2 __ppumath_fma_sat_2f16(const __half2 a, const __half2 b, const __half2 c);
__DEVICE__ __half2 __ppumath_mul_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_mul_sat_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_neg_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_sub_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_sub_sat_2f16(const __half2 a, const __half2 b);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Half Comparison Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ bool __ppumath_eq_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_equ_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_ge_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_geu_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_gt_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_gtu_f16(const __half a, const __half b);
__DEVICE__ int __ppumath_isinf_f16(const __half a);
__DEVICE__ bool __ppumath_isnan_f16(const __half a);
__DEVICE__ bool __ppumath_le_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_leu_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_lt_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_ltu_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_max_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_max_nan_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_min_f16(const __half a, const __half b);
__DEVICE__ __half __ppumath_min_nan_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_ne_f16(const __half a, const __half b);
__DEVICE__ bool __ppumath_neu_f16(const __half a, const __half b);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Half2 Comparison Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ bool __ppumath_beq_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_bequ_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_bge_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_bgeu_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_bgt_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_bgtu_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_ble_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_bleu_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_blt_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_bltu_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_bne_2f16(const __half2 a, const __half2 b);
__DEVICE__ bool __ppumath_bneu_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_eq_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_equ_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_ge_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_geu_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_gt_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_gtu_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_isnan_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_le_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_leu_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_lt_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_ltu_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_max_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_max_nan_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_min_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_min_nan_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_ne_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half2 __ppumath_neu_2f16(const __half2 a, const __half2 b);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Half Precision Conversion And Data Movement
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ __half __ppukernel_double2half_f16(const double  a);
//__DEVICE__ __half2 __ppukernel_float22half2_rn_2f16(const float2 a);
__DEVICE__ __half __ppukernel_float2half_f16(const float  a);
__DEVICE__ __half2 __ppukernel_float2half2_rn_2f16(const float  a);
__DEVICE__ __half __ppukernel_float2half_rd_f16(const float  a);
__DEVICE__ __half __ppukernel_float2half_rn_f16(const float  a);
__DEVICE__ __half __ppukernel_float2half_ru_f16(const float  a);
__DEVICE__ __half __ppukernel_float2half_rz_f16(const float  a);
__DEVICE__ __half __ppukernel_float2half_rn_ctrl_f16(const float  a, unsigned int ctrl);
__DEVICE__ __half __ppukernel_float2half_rz_ctrl_f16(const float  a, unsigned int ctrl);
__DEVICE__ __half2 __ppukernel_floats2half2_rn_2f16(const float  a, const float  b);
__DEVICE__ __half2 __ppukernel_floats2half2_rn_ctrl_2f16(const float  a, const float  b, unsigned int ctrl);
__DEVICE__ __half2 __ppukernel_floats2half2_rz_ctrl_2f16(const float  a, const float  b, unsigned int ctrl);
__DEVICE__ float2 __ppukernel_half22float2_2f16(const __half2 a);
__DEVICE__ float __ppukernel_half2float_f16(const __half a);
__DEVICE__ __half2 __ppukernel_half2half2_2f16(const __half a);
__DEVICE__ int __ppukernel_half2int_rd_f16(__half h);
__DEVICE__ int __ppukernel_half2int_rn_f16(__half h);
__DEVICE__ int __ppukernel_half2int_ru_f16(__half h);
__DEVICE__ int __ppukernel_half2int_rz_f16(__half h);
__DEVICE__ long long int __ppukernel_half2ll_rd_f16(__half h);
__DEVICE__ long long int __ppukernel_half2ll_rn_f16(__half h);
__DEVICE__ long long int __ppukernel_half2ll_ru_f16(__half h);
__DEVICE__ long long int __ppukernel_half2ll_rz_f16(__half h);
__DEVICE__ short int __ppukernel_half2short_rd_f16(__half h);
__DEVICE__ short int __ppukernel_half2short_rn_f16(__half h);
__DEVICE__ short int __ppukernel_half2short_ru_f16(__half h);
__DEVICE__ short int __ppukernel_half2short_rz_f16(__half h);
__DEVICE__ unsigned int __ppukernel_half2uint_rd_f16(__half h);
__DEVICE__ unsigned int __ppukernel_half2uint_rn_f16(__half h);
__DEVICE__ unsigned int __ppukernel_half2uint_ru_f16(__half h);
__DEVICE__ unsigned int __ppukernel_half2uint_rz_f16(__half h);
__DEVICE__ unsigned long long int __ppukernel_half2ull_rd_f16(__half h);
__DEVICE__ unsigned long long int __ppukernel_half2ull_rn_f16(__half h);
__DEVICE__ unsigned long long int __ppukernel_half2ull_ru_f16(__half h);
__DEVICE__ unsigned long long int __ppukernel_half2ull_rz_f16(__half h);
__DEVICE__ unsigned short int __ppukernel_half2ushort_rd_f16(__half h);
__DEVICE__ unsigned short int __ppukernel_half2ushort_rn_f16(__half h);
__DEVICE__ unsigned short int __ppukernel_half2ushort_ru_f16(__half h);
__DEVICE__ unsigned short int __ppukernel_half2ushort_rz_f16(__half h);
__DEVICE__ unsigned char __ppukernel_half2uchar_rtn_u8( __half x );
__DEVICE__ unsigned char __ppukernel_half2uchar_rte_u8( __half x );
__DEVICE__ unsigned char __ppukernel_half2uchar_rtp_u8( __half x );
__DEVICE__ unsigned char __ppukernel_half2uchar_rtz_u8( __half x );
__DEVICE__ char __ppukernel_half2char_rtn_i8( __half x );
__DEVICE__ char __ppukernel_half2char_rte_i8( __half x );
__DEVICE__ char __ppukernel_half2char_rtp_i8( __half x );
__DEVICE__ char __ppukernel_half2char_rtz_i8( __half x );
__DEVICE__ short int __ppukernel_half_as_short_f16(const __half h);
__DEVICE__ unsigned short int __ppukernel_half_as_ushort_f16(const __half h);
__DEVICE__ __half2 __ppukernel_halves2half2_2f16(const __half a, const __half b);
__DEVICE__ float __ppukernel_high2float_2f16(const __half2 a);
__DEVICE__ __half __ppukernel_high2half_2f16(const __half2 a);
__DEVICE__ __half2 __ppukernel_high2half2_2f16(const __half2 a);
__DEVICE__ __half2 __ppukernel_highs2half2_2f16(const __half2 a, const __half2 b);
__DEVICE__ __half __ppukernel_int2half_rd_f16(int  i);
__DEVICE__ __half __ppukernel_int2half_rn_f16(int  i);
__DEVICE__ __half __ppukernel_int2half_ru_f16(int  i);
__DEVICE__ __half __ppukernel_int2half_rz_f16(int  i);
__DEVICE__ __half __ppukernel_ldca_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ldca_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ldcg_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ldcg_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ldcs_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ldcs_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ldcv_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ldcv_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ldg_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ldg_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ld_smem_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ld_smem_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ldlu_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ldlu_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ldce_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ldce_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ldbl_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ldbl_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ldba_f16(const __half* ptr);
__DEVICE__ __half2 __ppukernel_ldba_2f16(const __half2* ptr);
__DEVICE__ __half __ppukernel_ll2half_rd_f16(long long int i);
__DEVICE__ __half __ppukernel_ll2half_rn_f16(long long int i);
__DEVICE__ __half __ppukernel_ll2half_ru_f16(long long int i);
__DEVICE__ __half __ppukernel_ll2half_rz_f16(long long int i);
__DEVICE__ float __ppukernel_low2float_2f16(const __half2 a);
__DEVICE__ __half __ppukernel_low2half_2f16(const __half2 a);
__DEVICE__ __half2 __ppukernel_low2half2_2f16(const __half2 a);
__DEVICE__ __half2 __ppukernel_lowhigh2highlow_2f16(const __half2 a);
__DEVICE__ __half2 __ppukernel_lows2half2_2f16(const __half2 a, const __half2 b);

#if !defined warpSize && !defined __local_warpSize
#define warpSize    32
#define __local_warpSize
#endif

__DEVICE__ __half __ppukernel_shfl_down_sync_f16(unsigned mask, __half var, unsigned int  delta, int  width = warpSize);
__DEVICE__ __half2 __ppukernel_shfl_down_sync_2f16(unsigned mask, __half2 var, unsigned int  delta, int  width = warpSize);
__DEVICE__ __half __ppukernel_shfl_sync_f16(unsigned mask, __half var, int  delta, int  width = warpSize);
__DEVICE__ __half2 __ppukernel_shfl_sync_2f16(unsigned mask, __half2 var, int  delta, int  width = warpSize);
__DEVICE__ __half __ppukernel_shfl_up_sync_f16(unsigned mask, __half var, unsigned int  delta, int  width = warpSize);
__DEVICE__ __half2 __ppukernel_shfl_up_sync_2f16(unsigned mask, __half2 var, unsigned int  delta, int  width = warpSize);
__DEVICE__ __half __ppukernel_shfl_xor_sync_f16(unsigned mask, __half var, int  delta, int  width = warpSize);
__DEVICE__ __half2 __ppukernel_shfl_xor_sync_2f16(unsigned mask, __half2 var, int  delta, int  width = warpSize);

#if defined(__local_warpSize)
#undef warpSize
#undef __local_warpSize
#endif

__DEVICE__ __half __ppukernel_short2half_rd_f16(short int i);
__DEVICE__ __half __ppukernel_short2half_rn_f16(short int i);
__DEVICE__ __half __ppukernel_short2half_ru_f16(short int i);
__DEVICE__ __half __ppukernel_short2half_rz_f16(short int i);
__DEVICE__ __half __ppukernel_short_as_half_f16(const short int i);
__DEVICE__ void __ppukernel_stcg_f16(__half* ptr, __half value);
__DEVICE__ void __ppukernel_stcg_2f16(__half2* ptr, __half2 value);
__DEVICE__ void __ppukernel_stcs_f16(__half* ptr, __half value);
__DEVICE__ void __ppukernel_stcs_2f16(__half2* ptr, __half2 value);
__DEVICE__ void __ppukernel_stwb_f16(__half* ptr, __half value);
__DEVICE__ void __ppukernel_stwb_2f16(__half2* ptr, __half2 value);
__DEVICE__ void __ppukernel_stwt_f16(__half* ptr, __half value);
__DEVICE__ void __ppukernel_stwt_2f16(__half2* ptr, __half2 value);
__DEVICE__ void __ppukernel_stbl_f16(__half* ptr, __half value);
__DEVICE__ void __ppukernel_stbl_2f16(__half2* ptr, __half2 value);
__DEVICE__ void __ppukernel_stba_f16(__half* ptr, __half value);
__DEVICE__ void __ppukernel_stba_2f16(__half2* ptr, __half2 value);
__DEVICE__ __half __ppukernel_uint2half_rd_f16(unsigned int  i);
__DEVICE__ __half __ppukernel_uint2half_rn_f16(unsigned int  i);
__DEVICE__ __half __ppukernel_uint2half_ru_f16(unsigned int  i);
__DEVICE__ __half __ppukernel_uint2half_rz_f16(unsigned int  i);
__DEVICE__ __half __ppukernel_ull2half_rd_f16(unsigned long long int i);
__DEVICE__ __half __ppukernel_ull2half_rn_f16(unsigned long long int i);
__DEVICE__ __half __ppukernel_ull2half_ru_f16(unsigned long long int i);
__DEVICE__ __half __ppukernel_ull2half_rz_f16(unsigned long long int i);
__DEVICE__ __half __ppukernel_ushort2half_rd_f16(unsigned short int i);
__DEVICE__ __half __ppukernel_ushort2half_rn_f16(unsigned short int i);
__DEVICE__ __half __ppukernel_ushort2half_ru_f16(unsigned short int i);
__DEVICE__ __half __ppukernel_ushort2half_rz_f16(unsigned short int i);
__DEVICE__ __half __ppukernel_ushort_as_half_f16(const unsigned short int i);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Half Math Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ __half __ppumath_ceil_f16(const __half h);
__DEVICE__ __half __ppumath_cos_f16(const __half a);
__DEVICE__ __half __ppumath_exp_f16(const __half a);
__DEVICE__ __half __ppumath_exp10_f16(const __half a);
__DEVICE__ __half __ppumath_exp2_f16(const __half a);
__DEVICE__ __half __ppumath_floor_f16(const __half h);
__DEVICE__ __half __ppumath_log_f16(const __half a);
__DEVICE__ __half __ppumath_log10_f16(const __half a);
__DEVICE__ __half __ppumath_log2_f16(const __half a);
__DEVICE__ __half __ppumath_rcp_f16(const __half a);
__DEVICE__ __half __ppumath_rint_f16(const __half h);
__DEVICE__ __half __ppumath_rsqrt_f16(const __half a);
__DEVICE__ __half __ppumath_sin_f16(const __half a);
__DEVICE__ __half __ppumath_sqrt_f16(const __half a);
__DEVICE__ __half __ppumath_trunc_f16(const __half h);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Half2 Math Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ __half2 __ppumath_ceil_2f16(const __half2 h);
__DEVICE__ __half2 __ppumath_cos_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_exp_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_exp10_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_exp2_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_floor_2f16(const __half2 h);
__DEVICE__ __half2 __ppumath_log_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_log10_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_log2_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_rcp_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_rint_2f16(const __half2 h);
__DEVICE__ __half2 __ppumath_rsqrt_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_sin_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_sqrt_2f16(const __half2 a);
__DEVICE__ __half2 __ppumath_trunc_2f16(const __half2 h);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// float Math Functions
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ float __ppumath_tanh_f32(const float h);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Atomic op
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
__DEVICE__ unsigned int __ppukernel_atomicAdd_2f16(unsigned int* address, unsigned int val);
__DEVICE__ unsigned short __ppukernel_atomicAdd_f16(unsigned short* address, unsigned short val);

#undef __DEVICE__

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // ___HGGC_FP16_LIBDEVICE_DECLARES_H___

#if defined(__UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_FP16_LIBDEVICE_DECLARES_H__)
#undef __HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__
#undef __UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_FP16_LIBDEVICE_DECLARES_H__
#endif
