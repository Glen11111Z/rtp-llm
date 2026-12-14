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
#ifndef __HGGC_BF16_H__
#define __HGGC_BF16_H__

#ifndef __BF16_DEFINED__
#define __BF16_DEFINED__

#if !defined(__HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__)
#define __HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__
#define __UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_BF16_H__
#endif

#include "hggc_fp16.h"

#define ___HGGC_BF16_STRINGIFY_INNERMOST(x) #x
#define __HGGC_BF16_STRINGIFY(x) ___HGGC_BF16_STRINGIFY_INNERMOST(x)

#if defined(__cplusplus)

#if defined(__HGGCCC_RTC__)
#define __HGGC_BF16_DECL__ __device__
#define __HGGC_HOSTDEVICE_BF16_DECL__ __device__
#define __HGGC_HOSTDEVICE__ __device__
#elif defined(__HGGCCC__)
#define __HGGC_BF16_DECL__ static __device__ __inline__
#define __HGGC_HOSTDEVICE_BF16_DECL__ static __host__ __device__ __inline__
#define __HGGC_HOSTDEVICE__ __host__ __device__
#else /* defined(__HGGCCC__) */
#if defined(__GNUC__)
#define __HGGC_HOSTDEVICE_BF16_DECL__ static __attribute__ ((unused))
#else
#define __HGGC_HOSTDEVICE_BF16_DECL__ static
#endif /* defined(__GNUC__) */
#define __HGGC_HOSTDEVICE__
#endif /* defined(__HGGCCC_RTC__) */

#define __HGGC_BF16_TYPES_EXIST__

struct __ppu_bfloat16;
struct __ppu_bfloat162;

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __double2bfloat16(const double a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16(const float a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rn(const float a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rz(const float a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rd(const float a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_ru(const float a);
__HGGC_HOSTDEVICE_BF16_DECL__ float __bfloat162float(const __ppu_bfloat16 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __float2bfloat162_rn(const float a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __floats2bfloat162_rn(const float a, const float b);
__HGGC_HOSTDEVICE_BF16_DECL__ float __low2float(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ float __high2float(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __float22bfloat162_rn(const float2 a);
__HGGC_HOSTDEVICE_BF16_DECL__ float2 __bfloat1622float2(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ signed char __bfloat162char_rz(const __ppu_bfloat16 h);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned char __bfloat162uchar_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ int __bfloat162int_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ int __bfloat162int_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ int __bfloat162int_rd(const __ppu_bfloat16 h);
__HGGC_BF16_DECL__ int __bfloat162int_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_rn(const int i);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_rz(const int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_rd(const int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_ru(const int i);

__HGGC_BF16_DECL__ short int __bfloat162short_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ short int __bfloat162short_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ short int __bfloat162short_rd(const __ppu_bfloat16 h);
__HGGC_BF16_DECL__ short int __bfloat162short_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_rn(const short int i);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_rz(const short int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_rd(const short int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_ru(const short int i);
__HGGC_BF16_DECL__ unsigned int __bfloat162uint_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __bfloat162uint_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ unsigned int __bfloat162uint_rd(const __ppu_bfloat16 h);
__HGGC_BF16_DECL__ unsigned int __bfloat162uint_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_rn(const unsigned int i);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_rz(const unsigned int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_rd(const unsigned int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_ru(const unsigned int i);

__HGGC_BF16_DECL__ unsigned short int __bfloat162ushort_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

__HGGC_HOSTDEVICE_BF16_DECL__ unsigned short int __bfloat162ushort_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ unsigned short int __bfloat162ushort_rd(const __ppu_bfloat16 h);
__HGGC_BF16_DECL__ unsigned short int __bfloat162ushort_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_rn(const unsigned short int i);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_rz(const unsigned short int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_rd(const unsigned short int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_ru(const unsigned short int i);
__HGGC_BF16_DECL__ unsigned long long int __bfloat162ull_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

__HGGC_HOSTDEVICE_BF16_DECL__ unsigned long long int __bfloat162ull_rz(const __ppu_bfloat16 h);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 make_bfloat162(const __ppu_bfloat16 x, const __ppu_bfloat16 y);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ unsigned long long int __bfloat162ull_rd(const __ppu_bfloat16 h);
__HGGC_BF16_DECL__ unsigned long long int __bfloat162ull_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_rn(const unsigned long long int i);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_rz(const unsigned long long int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_rd(const unsigned long long int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_ru(const unsigned long long int i);
__HGGC_BF16_DECL__ long long int __bfloat162ll_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ long long int __bfloat162ll_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ long long int __bfloat162ll_rd(const __ppu_bfloat16 h);
__HGGC_BF16_DECL__ long long int __bfloat162ll_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_rn(const long long int i);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_rz(const long long int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_rd(const long long int i);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_ru(const long long int i);

__HGGC_BF16_DECL__ __ppu_bfloat16 htrunc(const __ppu_bfloat16 h);
__HGGC_BF16_DECL__ __ppu_bfloat16 hceil(const __ppu_bfloat16 h);
__HGGC_BF16_DECL__ __ppu_bfloat16 hfloor(const __ppu_bfloat16 h);
__HGGC_BF16_DECL__ __ppu_bfloat16 hrint(const __ppu_bfloat16 h);

__HGGC_BF16_DECL__ __ppu_bfloat162 h2trunc(const __ppu_bfloat162 h);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2ceil(const __ppu_bfloat162 h);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2floor(const __ppu_bfloat162 h);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2rint(const __ppu_bfloat162 h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __bfloat162bfloat162(const __ppu_bfloat16 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __lowhigh2highlow(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __lows2bfloat162(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __highs2bfloat162(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __high2bfloat16(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __low2bfloat16(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ int __hisinf(const __ppu_bfloat16 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __halves2bfloat162(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __low2bfloat162(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __high2bfloat162(const __ppu_bfloat162 a);

__HGGC_HOSTDEVICE_BF16_DECL__ short int __bfloat16_as_short(const __ppu_bfloat16 h);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned short int __bfloat16_as_ushort(const __ppu_bfloat16 h);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __short_as_bfloat16(const short int i);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ushort_as_bfloat16(const unsigned short int i);

#if defined(__HGGCCC__)

#if !defined warpSize && !defined __local_warpSize
#define warpSize    32
#define __local_warpSize
#endif

__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_sync(const unsigned mask, const __ppu_bfloat162 var, const int delta, const int width = warpSize);
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_up_sync(const unsigned mask, const __ppu_bfloat162 var, const unsigned int delta, const int width = warpSize);
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_down_sync(const unsigned mask, const __ppu_bfloat162 var, const unsigned int delta, const int width = warpSize);
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_xor_sync(const unsigned mask, const __ppu_bfloat162 var, const int delta, const int width = warpSize);
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_sync(const unsigned mask, const __ppu_bfloat16 var, const int delta, const int width = warpSize);
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_up_sync(const unsigned mask, const __ppu_bfloat16 var, const unsigned int delta, const int width = warpSize);
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_down_sync(const unsigned mask, const __ppu_bfloat16 var, const unsigned int delta, const int width = warpSize);
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_xor_sync(const unsigned mask, const __ppu_bfloat16 var, const int delta, const int width = warpSize);
#endif /* defined(__HGGCCC__) */

#if defined(__HGGCCC__)
#if defined(__local_warpSize)
#undef warpSize
#undef __local_warpSize
#endif
__HGGC_BF16_DECL__ __ppu_bfloat162 __ld_smem(const  __ppu_bfloat162 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ld_smem(const  __ppu_bfloat16 *const ptr);

__HGGC_BF16_DECL__ __ppu_bfloat162 __ldg(const  __ppu_bfloat162 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldg(const __ppu_bfloat16 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldcg(const  __ppu_bfloat162 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldcg(const __ppu_bfloat16 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldca(const  __ppu_bfloat162 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldca(const __ppu_bfloat16 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldcs(const  __ppu_bfloat162 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldcs(const __ppu_bfloat16 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldlu(const  __ppu_bfloat162 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldlu(const __ppu_bfloat16 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldcv(const  __ppu_bfloat162 *const ptr);
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldcv(const __ppu_bfloat16 *const ptr);

__HGGC_BF16_DECL__ void __stwb(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value);
__HGGC_BF16_DECL__ void __stwb(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value);
__HGGC_BF16_DECL__ void __stcg(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value);
__HGGC_BF16_DECL__ void __stcg(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value);
__HGGC_BF16_DECL__ void __stcs(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value);
__HGGC_BF16_DECL__ void __stcs(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value);
__HGGC_BF16_DECL__ void __stwt(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value);
__HGGC_BF16_DECL__ void __stwt(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value);

#endif /* defined(__HGGCCC__) */

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __heq2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hne2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hle2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hge2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hlt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hgt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hequ2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hneu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hleu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hgeu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hltu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hgtu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __heq2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hne2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hle2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hge2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hlt2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hgt2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hequ2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hneu2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hleu2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hgeu2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hltu2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __hgtu2_mask(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hisnan2(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hadd2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hsub2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmul2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hadd2_rn(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hsub2_rn(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmul2_rn(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __h2div(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __habs2(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hadd2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hsub2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmul2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat162 __hfma2(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c);
__HGGC_BF16_DECL__ __ppu_bfloat162 __hfma2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hneg2(const __ppu_bfloat162 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __habs(const __ppu_bfloat16 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hadd(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hsub(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmul(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hadd_rn(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hsub_rn(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmul_rn(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__  __ppu_bfloat16 __hdiv(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hadd_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hsub_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmul_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __hfma(const __ppu_bfloat16 a, const __ppu_bfloat16 b, const __ppu_bfloat16 c);
__HGGC_BF16_DECL__ __ppu_bfloat16 __hfma_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b, const __ppu_bfloat16 c);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hneg(const __ppu_bfloat16 a);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbeq2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbne2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hble2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbge2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hblt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbgt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbequ2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbneu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbleu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbgeu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbltu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbgtu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __heq(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hne(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hle(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hge(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hlt(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hgt(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hequ(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hneu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hleu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hgeu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hltu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hgtu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hisnan(const __ppu_bfloat16 a);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmax(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmin(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmax_nan(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmin_nan(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __hfma_relu(const __ppu_bfloat16 a, const __ppu_bfloat16 b, const __ppu_bfloat16 c);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmax2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmin2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmax2_nan(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmin2_nan(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat162 __hfma2_relu(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c);
__HGGC_BF16_DECL__ __ppu_bfloat162 __hcmadd(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c);
__HGGC_BF16_DECL__ __ppu_bfloat16 hsqrt(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hrsqrt(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hrcp(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hlog(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hlog2(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hlog10(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hexp(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 htanh_approx(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2tanh_approx(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 htanh(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2tanh(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hexp2(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hexp10(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hcos(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat16 hsin(const __ppu_bfloat16 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2sqrt(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2rsqrt(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2rcp(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2log(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2log2(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2log10(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2exp(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2exp2(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2exp10(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2cos(const __ppu_bfloat162 a);
__HGGC_BF16_DECL__ __ppu_bfloat162 h2sin(const __ppu_bfloat162 a);

__HGGC_BF16_DECL__ __ppu_bfloat162 atomicAdd(__ppu_bfloat162 *const address, const __ppu_bfloat162 val);
__HGGC_BF16_DECL__ __ppu_bfloat16 atomicAdd(__ppu_bfloat16 *const address, const __ppu_bfloat16 val);

#endif /* defined(__HGGCCC__) */

#endif /* defined(__cplusplus) */

#if __cplusplus >= 201103L && !defined(__LIBPPUDEVICE_INTERNAL__)
#   define __CPP_VERSION_AT_LEAST_11_BF16
#endif

#if defined(__CPP_VERSION_AT_LEAST_11_BF16) && !defined(__HGGCCC_RTC__)
#include <utility>
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) && !defined(__HGGCCC_RTC__) */

#if defined(__cplusplus) && !defined(__HGGCCC__)
#include <cstring>
#endif /* defined(__cplusplus) && !defined(__HGGCCC__) */

#if defined(__HGGCCC_RTC__)
#define __HGGC_BF16_INLINE__
#define __HGGC_BF16_FORCEINLINE__
#else
#define __HGGC_BF16_INLINE__ inline
#define __HGGC_BF16_FORCEINLINE__ __forceinline__
#endif /* defined(__HGGCCC_RTC__) */

#if defined(__HGGCCC__)
#define __HGGC_ALIGN__(align) __align__(align)
#else
#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
#define __HGGC_ALIGN__(n) alignas(n)    /* C++11 kindly gives us a keyword for this */
#else /* defined(__CPP_VERSION_AT_LEAST_11_BF16)*/
#if defined(__GNUC__)
#define __HGGC_ALIGN__(n) __attribute__ ((aligned(n)))
#else
#define __HGGC_ALIGN__(n)
#endif /* defined(__GNUC__) */
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */
#endif /* defined(__HGGCCC__) */

#if (defined __CPP_VERSION_AT_LEAST_11_BF16)
#define __HGGC_BF16_CONSTEXPR__   constexpr
#else
#define __HGGC_BF16_CONSTEXPR__
#endif

typedef struct __HGGC_ALIGN__(2) {
    unsigned short x;
} __ppu_bfloat16_raw;

typedef struct __HGGC_ALIGN__(4) {
    unsigned short x;
    unsigned short y;
} __ppu_bfloat162_raw;

#if defined(__cplusplus)

#if defined(__GNUC__)
#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#pragma GCC diagnostic ignored "-Weffc++"
#endif /* __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6) */
#endif /* defined(__GNUC__) */

struct __HGGC_ALIGN__(2) __ppu_bfloat16 {
protected:
    unsigned short __x;

public:

#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
    __ppu_bfloat16() = default;
#else
    __HGGC_HOSTDEVICE__ __ppu_bfloat16();
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */

    __HGGC_HOSTDEVICE__ __HGGC_BF16_CONSTEXPR__ __ppu_bfloat16(const __ppu_bfloat16_raw &hr) : __x(hr.x) { }
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(const __ppu_bfloat16_raw &hr);
    __HGGC_HOSTDEVICE__ volatile __ppu_bfloat16 &operator=(const __ppu_bfloat16_raw &hr) volatile;
    __HGGC_HOSTDEVICE__ volatile __ppu_bfloat16 &operator=(const volatile __ppu_bfloat16_raw &hr) volatile;
    __HGGC_HOSTDEVICE__ operator __ppu_bfloat16_raw() const;
    __HGGC_HOSTDEVICE__ operator __ppu_bfloat16_raw() const volatile;

#if !defined(__HGGC_NO_BFLOAT16_CONVERSIONS__)
#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
    explicit __HGGC_HOSTDEVICE__ __ppu_bfloat16(const __half f);
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */

    __HGGC_HOSTDEVICE__ __ppu_bfloat16(const float f);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(const double f);
    __HGGC_HOSTDEVICE__ operator float() const;
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(const float f);

    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(const double f);

#if !(defined __HGGC_BF16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__)

    __HGGC_HOSTDEVICE__ __ppu_bfloat16(short val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(unsigned short val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(int val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(unsigned int val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(const long val);

    __HGGC_HOSTDEVICE__ __ppu_bfloat16(const unsigned long val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(long long val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(unsigned long long val);


    __HGGC_HOSTDEVICE__ operator signed char() const;
    __HGGC_HOSTDEVICE__ operator unsigned char() const;
    __HGGC_HOSTDEVICE__ operator char() const;
    __HGGC_HOSTDEVICE__ operator short() const;
    __HGGC_HOSTDEVICE__ operator unsigned short() const;
    __HGGC_HOSTDEVICE__ operator int() const;
    __HGGC_HOSTDEVICE__ operator unsigned int() const;
    __HGGC_HOSTDEVICE__ operator long() const;
    __HGGC_HOSTDEVICE__ operator unsigned long() const;
    __HGGC_HOSTDEVICE__ operator long long() const;
    __HGGC_HOSTDEVICE__ operator unsigned long long() const;
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(short val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(unsigned short val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(int val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(unsigned int val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(long long val);
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(unsigned long long val);
    __HGGC_HOSTDEVICE__ __HGGC_BF16_CONSTEXPR__ operator bool() const { return (__x & 0x7FFFU) > 0U; }
#endif /* #if !(defined __HGGC_BF16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__) */
#endif /* !defined(__HGGC_NO_BFLOAT16_CONVERSIONS__) */
};

#if !defined(__HGGC_NO_BFLOAT16_OPERATORS__)
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator+(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator-(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator*(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator/(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);

__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator+=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator-=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator*=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator/=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);

__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator++(__ppu_bfloat16 &h);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator--(__ppu_bfloat16 &h);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16  operator++(__ppu_bfloat16 &h, const int ignored);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16  operator--(__ppu_bfloat16 &h, const int ignored);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator+(const __ppu_bfloat16 &h);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator-(const __ppu_bfloat16 &h);

__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator==(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator!=(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator> (const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator< (const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator>=(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator<=(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
#endif /* !defined(__HGGC_NO_BFLOAT16_OPERATORS__) */

struct __HGGC_ALIGN__(4) __ppu_bfloat162 {
    __ppu_bfloat16 x;
    __ppu_bfloat16 y;

public:
#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
    __ppu_bfloat162() = default;
    __HGGC_HOSTDEVICE__ __ppu_bfloat162(__ppu_bfloat162 &&src);
    __HGGC_HOSTDEVICE__ __ppu_bfloat162 &operator=(__ppu_bfloat162 &&src);
#else
    __HGGC_HOSTDEVICE__ __ppu_bfloat162();
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */

    __HGGC_HOSTDEVICE__ __HGGC_BF16_CONSTEXPR__ __ppu_bfloat162(const __ppu_bfloat16 &a, const __ppu_bfloat16 &b) : x(a), y(b) { }
    __HGGC_HOSTDEVICE__ __ppu_bfloat162(const __ppu_bfloat162 &src);
    __HGGC_HOSTDEVICE__ __ppu_bfloat162 &operator=(const __ppu_bfloat162 &src);

    __HGGC_HOSTDEVICE__ __ppu_bfloat162(const __ppu_bfloat162_raw &h2r );
    __HGGC_HOSTDEVICE__ __ppu_bfloat162 &operator=(const __ppu_bfloat162_raw &h2r);
    __HGGC_HOSTDEVICE__ operator __ppu_bfloat162_raw() const;
};

#if !defined(__HGGC_NO_BFLOAT162_OPERATORS__)
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator+(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator-(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator*(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator/(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator+=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator-=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator*=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator/=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 &operator++(__ppu_bfloat162 &h);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 &operator--(__ppu_bfloat162 &h);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162  operator++(__ppu_bfloat162 &h, const int ignored);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162  operator--(__ppu_bfloat162 &h, const int ignored);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator+(const __ppu_bfloat162 &h);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator-(const __ppu_bfloat162 &h);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator==(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator!=(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator>(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator<(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator>=(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator<=(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);

#endif /* !defined(__HGGC_NO_BFLOAT162_OPERATORS__) */

#endif /* defined(__cplusplus) */

#if (defined(__FORCE_INCLUDE_HGGC_BF16_HPP_FROM_BF16_H__) || \
    !defined(__HGGCCC_RTC__))
// The .hpp header is included to provide the definitions for the
// ppu_bfloat16 and ppu_bfloat162 built-in functions.
// In the HGRTC workflow, these built-ins are compiled during the library build
// phase and exposed via the HGRTC built-ins library for linking.
#include "hggc_bf16.hpp"
#endif /* (defined(__FORCE_INCLUDE_HGGC_BF16_HPP_FROM_BF16_H__) || \
          !defined(__HGGCCC_RTC__)) */

#if defined(__cplusplus) && !defined(HGGC_NO_BFLOAT16)

typedef __ppu_bfloat16  ppu_bfloat16;

typedef __ppu_bfloat162 ppu_bfloat162;

typedef __ppu_bfloat16  bfloat16;

typedef __ppu_bfloat162 bfloat162;

#endif /* defined(__cplusplus) && !defined(HGGC_NO_BFLOAT16) */

#undef __HGGC_BF16_DECL__
#undef __HGGC_HOSTDEVICE_BF16_DECL__
#undef __HGGC_HOSTDEVICE__
#undef __HGGC_BF16_INLINE__
#undef __HGGC_BF16_FORCEINLINE__

#undef ___HGGC_BF16_STRINGIFY_INNERMOST
#undef __HGGC_BF16_STRINGIFY

#if defined(__UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_BF16_H__)
#undef __HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__
#undef __UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_BF16_H__
#endif

#endif //__BF16_DEFINED__
#endif /* end of include guard: __HGGC_BF16_H__ */
