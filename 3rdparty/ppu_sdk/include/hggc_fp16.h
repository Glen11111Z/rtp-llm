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

#ifndef __HGGC_FP16_H__
#define __HGGC_FP16_H__

#ifndef __FP16_DEFINED__
#define __FP16_DEFINED__

#if !defined(__HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__)
#define __HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__
#define __UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_FP16_H__
#endif

#define ___HGGC_FP16_STRINGIFY_INNERMOST(x) #x
#define __HGGC_FP16_STRINGIFY(x) ___HGGC_FP16_STRINGIFY_INNERMOST(x)

#if __has_include("vector_functions.h")
    #include "vector_functions.h"
#elif  __has_include("hggcrt_vector_functions.h")
    #include "hggcrt_vector_functions.h"
#endif

#if !defined(__HGGCCC__)
#ifdef __host__
    #undef  __host__
    #define __host__
#else
    #define __host__
#endif
#ifdef __device__
    #undef  __device__
    #define __device__
#else
    #define __device__
#endif
#ifdef __device_builtin__
    #undef  __device_builtin__
    #define __device_builtin__
#else
    #define __device_builtin__
#endif
#ifdef __align__
    #undef  __align__
    #define __align__(n) __attribute__((aligned(n)))
#else
    #define __align__(n) __attribute__((aligned(n)))
#endif
#ifdef __builtin_align__
    #undef  __builtin_align__
    #define __builtin_align__(a) __align__(a)
#else
    #define __builtin_align__(a) __align__(a)
#endif
#endif

#if defined(__cplusplus)

#if defined(__HGGCCC_RTC__)
#define __HGGC_FP16_DECL__ __device__
#define __HGGC_HOSTDEVICE_FP16_DECL__ __device__
#define __HGGC_HOSTDEVICE__ __device__
#elif defined(__HGGCCC__)
#define __HGGC_FP16_DECL__ static __device__ __inline__
#define __HGGC_HOSTDEVICE_FP16_DECL__ static __host__ __device__ __inline__
#define __HGGC_HOSTDEVICE__ __host__ __device__
#else /* !defined(__HGGCCC__) */
#if defined(__GNUC__)
#define __HGGC_HOSTDEVICE_FP16_DECL__ static __attribute__ ((unused))
#else
#define __HGGC_HOSTDEVICE_FP16_DECL__ static
#endif /* defined(__GNUC__) */
#define __HGGC_HOSTDEVICE__
#endif /* defined(__HGGCCC_RTC__) */

#define __HGGC_FP16_TYPES_EXIST__

struct __half;
struct __half2;

__HGGC_HOSTDEVICE_FP16_DECL__ __half __double2half(const double a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half(const float a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_rn(const float a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_rz(const float a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_rd(const float a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_ru(const float a);
__HGGC_HOSTDEVICE_FP16_DECL__ float __half2float(const __half a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __float2half2_rn(const float a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __floats2half2_rn(const float a, const float b);
__HGGC_HOSTDEVICE_FP16_DECL__ float __low2float(const __half2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ float __high2float(const __half2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ signed char __half2char_rz(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned char __half2uchar_rz(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ short int __half2short_rz(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned short int __half2ushort_rz(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ int __half2int_rz(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __half2uint_rz(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ long long int __half2ll_rz(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned long long int __half2ull_rz(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 make_half2(const __half x, const __half y);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __float22half2_rn(const float2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ float2 __half22float2(const __half2 a);
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ int __half2int_rn(const __half h);
__HGGC_FP16_DECL__ int __half2int_rd(const __half h);
__HGGC_FP16_DECL__ int __half2int_ru(const __half h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __int2half_rn(const int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __int2half_rz(const int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __int2half_rd(const int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __int2half_ru(const int i);
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ short int __half2short_rn(const __half h);
__HGGC_FP16_DECL__ short int __half2short_rd(const __half h);
__HGGC_FP16_DECL__ short int __half2short_ru(const __half h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short2half_rn(const short int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short2half_rz(const short int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short2half_rd(const short int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short2half_ru(const short int i);
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ unsigned int __half2uint_rn(const __half h);
__HGGC_FP16_DECL__ unsigned int __half2uint_rd(const __half h);
__HGGC_FP16_DECL__ unsigned int __half2uint_ru(const __half h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __uint2half_rn(const unsigned int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __uint2half_rz(const unsigned int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __uint2half_rd(const unsigned int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __uint2half_ru(const unsigned int i);
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ unsigned short int __half2ushort_rn(const __half h);
__HGGC_FP16_DECL__ unsigned short int __half2ushort_rd(const __half h);
__HGGC_FP16_DECL__ unsigned short int __half2ushort_ru(const __half h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort2half_rn(const unsigned short int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort2half_rz(const unsigned short int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort2half_rd(const unsigned short int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort2half_ru(const unsigned short int i);
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ unsigned long long int __half2ull_rn(const __half h);
__HGGC_FP16_DECL__ unsigned long long int __half2ull_rd(const __half h);
__HGGC_FP16_DECL__ unsigned long long int __half2ull_ru(const __half h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ull2half_rn(const unsigned long long int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ull2half_rz(const unsigned long long int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ull2half_rd(const unsigned long long int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ull2half_ru(const unsigned long long int i);
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ long long int __half2ll_rn(const __half h);
__HGGC_FP16_DECL__ long long int __half2ll_rd(const __half h);
__HGGC_FP16_DECL__ long long int __half2ll_ru(const __half h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ll2half_rn(const long long int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ll2half_rz(const long long int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ll2half_rd(const long long int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ll2half_ru(const long long int i);
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ __half htrunc(const __half h);
__HGGC_FP16_DECL__ __half hceil(const __half h);
__HGGC_FP16_DECL__ __half hfloor(const __half h);
__HGGC_FP16_DECL__ __half hrint(const __half h);

__HGGC_FP16_DECL__ __half2 h2trunc(const __half2 h);
__HGGC_FP16_DECL__ __half2 h2ceil(const __half2 h);
__HGGC_FP16_DECL__ __half2 h2floor(const __half2 h);
__HGGC_FP16_DECL__ __half2 h2rint(const __half2 h);
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __half2half2(const __half a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __lowhigh2highlow(const __half2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __lows2half2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __highs2half2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __high2half(const __half2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __low2half(const __half2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ int __hisinf(const __half a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __halves2half2(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __low2half2(const __half2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __high2half2(const __half2 a);

__HGGC_HOSTDEVICE_FP16_DECL__ short int __half_as_short(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned short int __half_as_ushort(const __half h);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short_as_half(const short int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort_as_half(const unsigned short int i);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmax(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmin(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmax2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmin2(const __half2 a, const __half2 b);

#if defined(__HGGCCC__)
#if !defined warpSize && !defined __local_warpSize
#define warpSize    32
#define __local_warpSize
#endif

#if (defined(__GNUC__) && (__GNUC__ < 4 || (__GNUC__ == 4 && __GNUC_MINOR__ < 5 && !defined(__clang__))))
# define __DEPRECATED__(msg) __attribute__((deprecated))
#else
# define __DEPRECATED__(msg) __attribute__((deprecated(msg)))
#endif

__HGGC_FP16_DECL__ __half2 __shfl_sync(const unsigned mask, const __half2 var, const int delta, const int width = warpSize);
__HGGC_FP16_DECL__ __half2 __shfl_up_sync(const unsigned mask, const __half2 var, const unsigned int delta, const int width = warpSize);
__HGGC_FP16_DECL__ __half2 __shfl_down_sync(const unsigned mask, const __half2 var, const unsigned int delta, const int width = warpSize);
__HGGC_FP16_DECL__ __half2 __shfl_xor_sync(const unsigned mask, const __half2 var, const int delta, const int width = warpSize);
__HGGC_FP16_DECL__ __half __shfl_sync(const unsigned mask, const __half var, const int delta, const int width = warpSize);
__HGGC_FP16_DECL__ __half __shfl_up_sync(const unsigned mask, const __half var, const unsigned int delta, const int width = warpSize);
__HGGC_FP16_DECL__ __half __shfl_down_sync(const unsigned mask, const __half var, const unsigned int delta, const int width = warpSize);
__HGGC_FP16_DECL__ __half __shfl_xor_sync(const unsigned mask, const __half var, const int delta, const int width = warpSize);

#if defined(__local_warpSize)
#undef warpSize
#undef __local_warpSize
#endif

#if defined(__cplusplus)
__HGGC_FP16_DECL__ __half2 __ld_smem(const  __half2 *const ptr);
__HGGC_FP16_DECL__ __half __ld_smem(const __half *const ptr);

__HGGC_FP16_DECL__ __half2 __ldg(const  __half2 *const ptr);
__HGGC_FP16_DECL__ __half __ldg(const __half *const ptr);
__HGGC_FP16_DECL__ __half2 __ldcg(const  __half2 *const ptr);
__HGGC_FP16_DECL__ __half __ldcg(const __half *const ptr);
__HGGC_FP16_DECL__ __half2 __ldca(const  __half2 *const ptr);
__HGGC_FP16_DECL__ __half __ldca(const __half *const ptr);
__HGGC_FP16_DECL__ __half2 __ldcs(const  __half2 *const ptr);
__HGGC_FP16_DECL__ __half __ldcs(const __half *const ptr);
__HGGC_FP16_DECL__ __half2 __ldlu(const  __half2 *const ptr);
__HGGC_FP16_DECL__ __half __ldlu(const __half *const ptr);
__HGGC_FP16_DECL__ __half2 __ldcv(const  __half2 *const ptr);
__HGGC_FP16_DECL__ __half __ldcv(const __half *const ptr);
__HGGC_FP16_DECL__ void __stwb(__half2 *const ptr, const __half2 value);
__HGGC_FP16_DECL__ void __stwb(__half *const ptr, const __half value);
__HGGC_FP16_DECL__ void __stcg(__half2 *const ptr, const __half2 value);
__HGGC_FP16_DECL__ void __stcg(__half *const ptr, const __half value);
__HGGC_FP16_DECL__ void __stcs(__half2 *const ptr, const __half2 value);
__HGGC_FP16_DECL__ void __stcs(__half *const ptr, const __half value);
__HGGC_FP16_DECL__ void __stwt(__half2 *const ptr, const __half2 value);
__HGGC_FP16_DECL__ void __stwt(__half *const ptr, const __half value);
#endif /* defined(__cplusplus) */
#endif /* defined(__HGGCCC__) */

__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __heq2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hne2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hle2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hge2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hlt2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hgt2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hequ2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hneu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hleu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hgeu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hltu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hgtu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __heq2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hne2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hle2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hge2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hlt2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hgt2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hequ2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hneu2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hleu2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hgeu2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hltu2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hgtu2_mask(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hisnan2(const __half2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hadd2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hsub2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmul2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hadd2_rn(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hsub2_rn(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmul2_rn(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __h2div(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __habs2(const __half2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hadd2_sat(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hsub2_sat(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmul2_sat(const __half2 a, const __half2 b);

#if defined(__HGGCCC__) 
__HGGC_FP16_DECL__ __half2 __hfma2(const __half2 a, const __half2 b, const __half2 c);
__HGGC_FP16_DECL__ __half2 __hfma2_sat(const __half2 a, const __half2 b, const __half2 c);
#endif /* defined(__HGGCCC__)  */
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hneg2(const __half2 a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __habs(const __half a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hadd(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hsub(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmul(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hadd_rn(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hsub_rn(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmul_rn(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__  __half __hdiv(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hadd_sat(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hsub_sat(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmul_sat(const __half a, const __half b);

#if defined(__HGGCCC__) 
__HGGC_FP16_DECL__ __half __hfma(const __half a, const __half b, const __half c);
__HGGC_FP16_DECL__ __half __hfma_sat(const __half a, const __half b, const __half c);
#endif /* defined(__HGGCCC__)  */

__HGGC_HOSTDEVICE_FP16_DECL__ __half __hneg(const __half a);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbeq2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbne2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hble2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbge2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hblt2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbgt2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbequ2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbneu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbleu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbgeu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbltu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbgtu2(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __heq(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hne(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hle(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hge(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hlt(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hgt(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hequ(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hneu(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hleu(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hgeu(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hltu(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hgtu(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hisnan(const __half a);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmax_nan(const __half a, const __half b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmin_nan(const __half a, const __half b);
#if defined(__HGGCCC__) 
__HGGC_FP16_DECL__ __half __hfma_relu(const __half a, const __half b, const __half c);
#endif /* defined(__HGGCCC__)  */
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmax2_nan(const __half2 a, const __half2 b);
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmin2_nan(const __half2 a, const __half2 b);
#if defined(__HGGCCC__) 
__HGGC_FP16_DECL__ __half2 __hfma2_relu(const __half2 a, const __half2 b, const __half2 c);

__HGGC_FP16_DECL__ __half2 __hcmadd(const __half2 a, const __half2 b, const __half2 c);
#endif /* defined(__HGGCCC__)  */
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ __half hsqrt(const __half a);
__HGGC_FP16_DECL__ __half hrsqrt(const __half a);
__HGGC_FP16_DECL__ __half hrcp(const __half a);
#if defined(__HGGCCC__) 
__HGGC_FP16_DECL__ __half hlog(const __half a);
__HGGC_FP16_DECL__ __half hlog2(const __half a);
__HGGC_FP16_DECL__ __half hlog10(const __half a);
__HGGC_FP16_DECL__ __half hexp(const __half a);
__HGGC_FP16_DECL__ __half htanh_approx(const __half a);
__HGGC_FP16_DECL__ __half2 h2tanh_approx(const __half2 a);
__HGGC_FP16_DECL__ __half htanh(const __half a);
__HGGC_FP16_DECL__ __half2 h2tanh(const __half2 a);
#endif /* defined(__HGGCCC__)  */
__HGGC_FP16_DECL__ __half hexp2(const __half a);
#if defined(__HGGCCC__) 
__HGGC_FP16_DECL__ __half hexp10(const __half a);
__HGGC_FP16_DECL__ __half hcos(const __half a);
__HGGC_FP16_DECL__ __half hsin(const __half a);
#endif /* defined(__HGGCCC__)  */
__HGGC_FP16_DECL__ __half2 h2sqrt(const __half2 a);
__HGGC_FP16_DECL__ __half2 h2rsqrt(const __half2 a);
__HGGC_FP16_DECL__ __half2 h2rcp(const __half2 a);
#if defined(__HGGCCC__) 
__HGGC_FP16_DECL__ __half2 h2log(const __half2 a);
__HGGC_FP16_DECL__ __half2 h2log2(const __half2 a);
__HGGC_FP16_DECL__ __half2 h2log10(const __half2 a);
__HGGC_FP16_DECL__ __half2 h2exp(const __half2 a);
#endif /* defined(__HGGCCC__)  */
__HGGC_FP16_DECL__ __half2 h2exp2(const __half2 a);
#if defined(__HGGCCC__) 
__HGGC_FP16_DECL__ __half2 h2exp10(const __half2 a);
__HGGC_FP16_DECL__ __half2 h2cos(const __half2 a);
__HGGC_FP16_DECL__ __half2 h2sin(const __half2 a);
#endif /* defined(__HGGCCC__)  */

__HGGC_FP16_DECL__ __half2 atomicAdd(__half2 *const address, const __half2 val);

#if defined(__HGGCCC__) 
__HGGC_FP16_DECL__ __half atomicAdd(__half *const address, const __half val);
#endif /* (defined(__HGGCCC__)  */

#endif /*defined(__HGGCCC__)*/

#endif /* defined(__cplusplus) */

#if __cplusplus >= 201103L && !defined(__LIBPPUDEVICE_INTERNAL__)
#   define __CPP_VERSION_AT_LEAST_11_FP16
#endif

#if defined(__CPP_VERSION_AT_LEAST_11_FP16) && !defined(__HGGCCC_RTC__)
#include <utility>
#endif /* __cplusplus >= 201103L && !defined(__HGGCCC_RTC__) */

#if defined(__cplusplus) && !defined(__HGGCCC__)
#include <cstring>
#endif /* defined(__cplusplus) && !defined(__HGGCCC__) */

#if defined(__HGGCCC_RTC__)
#define __HGGC_FP16_INLINE__
#define __HGGC_FP16_FORCEINLINE__
#else
#define __HGGC_FP16_INLINE__ inline
#define __HGGC_FP16_FORCEINLINE__ __forceinline__
#endif /* defined(__HGGCCC_RTC__) */

#if defined(__HGGCCC__)
#define __HGGC_ALIGN__(align) __align__(align)
#else
#if __cplusplus >= 201103L
#define __HGGC_ALIGN__(n) alignas(n)
#else /* !defined(__CPP_VERSION_AT_LEAST_11_FP16)*/
#if defined(__GNUC__)
#define __HGGC_ALIGN__(n) __attribute__ ((aligned(n)))
#elif defined(_MSC_VER)
#define __HGGC_ALIGN__(n) __declspec(align(n))
#else
#define __HGGC_ALIGN__(n)
#endif /* defined(__GNUC__) */
#endif /* defined(__CPP_VERSION_AT_LEAST_11_FP16) */
#endif /* defined(__HGGCCC__) */

#if (defined __CPP_VERSION_AT_LEAST_11_FP16)
#define __HGGC_FP16_CONSTEXPR__   constexpr
#else
#define __HGGC_FP16_CONSTEXPR__
#endif

typedef struct __HGGC_ALIGN__(2) {
    unsigned short x;
} __half_raw;

typedef struct __HGGC_ALIGN__(4) {
    unsigned short x;
    unsigned short y;
} __half2_raw;

#if defined(__cplusplus)

#if defined(__GNUC__)
#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#pragma GCC diagnostic ignored "-Weffc++"
#endif /* __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6) */
#endif /* defined(__GNUC__) */

struct __ppu_bfloat16;

struct __HGGC_ALIGN__(2) __half {
protected:
    unsigned short __x;

public:
#if defined(__CPP_VERSION_AT_LEAST_11_FP16)
    __half() = default;
#else
    __HGGC_HOSTDEVICE__ __half();
#endif /* defined(__CPP_VERSION_AT_LEAST_11_FP16) */

    __HGGC_HOSTDEVICE__ __HGGC_FP16_CONSTEXPR__ __half(const __half_raw &hr) : __x(hr.x) { }
    __HGGC_HOSTDEVICE__ __half &operator=(const __half_raw &hr);
    __HGGC_HOSTDEVICE__ volatile __half &operator=(const __half_raw &hr) volatile;
    __HGGC_HOSTDEVICE__ volatile __half &operator=(const volatile __half_raw &hr) volatile;
    __HGGC_HOSTDEVICE__ operator __half_raw() const;
    __HGGC_HOSTDEVICE__ operator __half_raw() const volatile;
#if !defined(__HGGC_NO_HALF_CONVERSIONS__)
#if defined(__CPP_VERSION_AT_LEAST_11_FP16)
    explicit __HGGC_HOSTDEVICE__ __half(const __ppu_bfloat16 f); //forward declaration only, implemented in hggc_bf16.hpp
#endif /* #if defined(__CPP_VERSION_AT_LEAST_11_FP16) */
    __HGGC_HOSTDEVICE__ __half(const float f);
    __HGGC_HOSTDEVICE__ __half(const double f);
    __HGGC_HOSTDEVICE__ operator float() const;
    __HGGC_HOSTDEVICE__ __half &operator=(const float f);

    __HGGC_HOSTDEVICE__ __half &operator=(const double f);

#if !(defined __HGGC_FP16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__)
    __HGGC_HOSTDEVICE__ __half(const short val);
    __HGGC_HOSTDEVICE__ __half(const unsigned short val);
    __HGGC_HOSTDEVICE__ __half(const int val);
    __HGGC_HOSTDEVICE__ __half(const unsigned int val);
    __HGGC_HOSTDEVICE__ __half(const long val);
    __HGGC_HOSTDEVICE__ __half(const unsigned long val);

    __HGGC_HOSTDEVICE__ __half(const long long val);
    __HGGC_HOSTDEVICE__ __half(const unsigned long long val);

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
    __HGGC_HOSTDEVICE__ __half &operator=(const short val);
    __HGGC_HOSTDEVICE__ __half &operator=(const unsigned short val);
    __HGGC_HOSTDEVICE__ __half &operator=(const int val);
    __HGGC_HOSTDEVICE__ __half &operator=(const unsigned int val);
    __HGGC_HOSTDEVICE__ __half &operator=(const long long val);
    __HGGC_HOSTDEVICE__ __half &operator=(const unsigned long long val);
    __HGGC_HOSTDEVICE__ __HGGC_FP16_CONSTEXPR__ operator bool() const { return (__x & 0x7FFFU) > 0U; }
#endif /* #if !(defined __HGGC_FP16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__) */
#endif /* !defined(__HGGC_NO_HALF_CONVERSIONS__) */
};

#if !defined(__HGGC_NO_HALF_OPERATORS__)

__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator+(const __half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator-(const __half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator*(const __half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator/(const __half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator+=(__half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator-=(__half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator*=(__half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator/=(__half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator++(__half &h);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator--(__half &h);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half  operator++(__half &h, const int ignored);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half  operator--(__half &h, const int ignored);

__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator+(const __half &h);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator-(const __half &h);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator==(const __half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator!=(const __half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator> (const __half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator< (const __half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator>=(const __half &lh, const __half &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator<=(const __half &lh, const __half &rh);
#endif /* !defined(__HGGC_NO_HALF_OPERATORS__) */

struct __HGGC_ALIGN__(4) __half2 {
    __half x;
    __half y;

public:
#if defined(__CPP_VERSION_AT_LEAST_11_FP16)
    __half2() = default;
    __HGGC_HOSTDEVICE__ __half2(const __half2 &&src);
    __HGGC_HOSTDEVICE__ __half2 &operator=(const __half2 &&src);
#else
    __HGGC_HOSTDEVICE__ __half2();
#endif /* defined(__CPP_VERSION_AT_LEAST_11_FP16) */

    __HGGC_HOSTDEVICE__ __HGGC_FP16_CONSTEXPR__ __half2(const __half &a, const __half &b) : x(a), y(b) { }
    __HGGC_HOSTDEVICE__ __half2(const __half2 &src);
    __HGGC_HOSTDEVICE__ __half2 &operator=(const __half2 &src);

    __HGGC_HOSTDEVICE__ __half2(const __half2_raw &h2r );
    __HGGC_HOSTDEVICE__ __half2 &operator=(const __half2_raw &h2r);
    __HGGC_HOSTDEVICE__ operator __half2_raw() const;
};

#if !defined(__HGGC_NO_HALF2_OPERATORS__)
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator+(const __half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator-(const __half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator*(const __half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator/(const __half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator+=(__half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator-=(__half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator*=(__half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator/=(__half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 &operator++(__half2 &h);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 &operator--(__half2 &h);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2  operator++(__half2 &h, const int ignored);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2  operator--(__half2 &h, const int ignored);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator+(const __half2 &h);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator-(const __half2 &h);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator==(const __half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator!=(const __half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator>(const __half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator<(const __half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator>=(const __half2 &lh, const __half2 &rh);
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator<=(const __half2 &lh, const __half2 &rh);

#endif /* !defined(__HGGC_NO_HALF2_OPERATORS__) */

#endif /* defined(__cplusplus) */

#if (defined(__FORCE_INCLUDE_HGGC_FP16_HPP_FROM_FP16_H__) || \
    !defined(__HGGCCC_RTC__))
// The .hpp header is included to define the half and half2 built-in functions.
// In HGRTC, these built-ins are compiled into the library during
// the build phase and linked via the HGRTC built-ins library at link time.
#include "hggc_fp16.hpp"
#endif /* (defined(__FORCE_INCLUDE_HGGC_FP16_HPP_FROM_FP16_H__) || \
          !defined(__HGGCCC_RTC__)) */

#if defined(__cplusplus) && !defined(HGGC_NO_HALF)
typedef __half half;

typedef __half2 half2;
// for consistency with __ppu_bfloat16

typedef __half      __ppu_half;
typedef __half2     __ppu_half2;
typedef __half_raw  __ppu_half_raw;
typedef __half2_raw __ppu_half2_raw;
typedef __half        ppu_half;
typedef __half2       ppu_half2;
#endif /* defined(__cplusplus) && !defined(HGGC_NO_HALF) */

#undef __HGGC_FP16_DECL__
#undef __HGGC_HOSTDEVICE_FP16_DECL__
#undef __HGGC_HOSTDEVICE__
#undef __HGGC_FP16_INLINE__
#undef __HGGC_FP16_FORCEINLINE__

#undef ___HGGC_FP16_STRINGIFY_INNERMOST
#undef __HGGC_FP16_STRINGIFY

#if defined(__UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_FP16_H__)
#undef __HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__
#undef __UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_FP16_H__
#endif

#endif //__FP16_DEFINED__
#endif /* end of include guard: __HGGC_FP16_H__ */

