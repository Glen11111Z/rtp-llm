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

#ifndef __VECTOR_FUNCTIONS_H__
#define __VECTOR_FUNCTIONS_H__

#include "vector_types.h"

#ifndef __HGGCCC__ // For gcc compile

#ifdef __host__
  #pragma push_macro("__host__")
  #undef  __host__
  #define __host__
  #define __NEED_RESTORE_HOST_DEF__
#else
  #define __host__
#endif
#ifdef __device__
  #pragma push_macro("__device__")
  #undef  __device__
  #define __device__
  #define __NEED_RESTORE_DEVICE_DEF__
#else
  #define __device__
#endif
#ifdef __device_builtin__
  #pragma push_macro("__device_builtin__")
  #undef  __device_builtin__
  #define __device_builtin__
  #define __NEED_RESTORE_DEVICE_BUILTIN_DEF__
#else
  #define __device_builtin__
#endif
#ifdef __align__
  #pragma push_macro("__align__")
  #undef  __align__
  #define __align__(n) __attribute__((aligned(n)))
  #define __NEED_RESTORE_ALIGN_DEF__
#else
  #define __align__(n) __attribute__((aligned(n)))
#endif
#ifdef __builtin_align__
  #pragma push_macro("__builtin_align__")
  #undef  __builtin_align__
  #define __builtin_align__(a) __align__(a)
  #define __NEED_RESTORE_BUILTIN_ALIGN_DEF__
#else
  #define __builtin_align__(a) __align__(a)
#endif

#endif /* __HGGCCC__ */

#undef __PPU_VEC_FN_DECL__
#define __PPU_VEC_FN_DECL__ static __inline__ __host__ __device__

/* 1-component vector constructors */

__PPU_VEC_FN_DECL__ char1 make_char1(signed char x);

__PPU_VEC_FN_DECL__ uchar1 make_uchar1(unsigned char x);

__PPU_VEC_FN_DECL__ short1 make_short1(short x);

__PPU_VEC_FN_DECL__ ushort1 make_ushort1(unsigned short x);

__PPU_VEC_FN_DECL__ int1 make_int1(int x);

__PPU_VEC_FN_DECL__ uint1 make_uint1(unsigned int x);

__PPU_VEC_FN_DECL__ long1 make_long1(long int x);

__PPU_VEC_FN_DECL__ ulong1 make_ulong1(unsigned long int x);

__PPU_VEC_FN_DECL__ float1 make_float1(float x);

__PPU_VEC_FN_DECL__ longlong1 make_longlong1(long long int x);

__PPU_VEC_FN_DECL__ ulonglong1 make_ulonglong1(unsigned long long int x);

__PPU_VEC_FN_DECL__ double1 make_double1(double x);

/* 2-component vector constructors */

__PPU_VEC_FN_DECL__ char2 make_char2(signed char x, signed char y);

__PPU_VEC_FN_DECL__ uchar2 make_uchar2(unsigned char x, unsigned char y);

__PPU_VEC_FN_DECL__ short2 make_short2(short x, short y);

__PPU_VEC_FN_DECL__ ushort2 make_ushort2(unsigned short x, unsigned short y);

__PPU_VEC_FN_DECL__ int2 make_int2(int x, int y);

__PPU_VEC_FN_DECL__ uint2 make_uint2(unsigned int x, unsigned int y);

__PPU_VEC_FN_DECL__ long2 make_long2(long int x, long int y);

__PPU_VEC_FN_DECL__ ulong2 make_ulong2(unsigned long int x, unsigned long int y);

__PPU_VEC_FN_DECL__ float2 make_float2(float x, float y);

__PPU_VEC_FN_DECL__ longlong2 make_longlong2(long long int x, long long int y);

__PPU_VEC_FN_DECL__ ulonglong2 make_ulonglong2(unsigned long long int x, unsigned long long int y);

__PPU_VEC_FN_DECL__ double2 make_double2(double x, double y);

/* 3-component vector constructors */

__PPU_VEC_FN_DECL__ char3 make_char3(signed char x, signed char y, signed char z);

__PPU_VEC_FN_DECL__ uchar3 make_uchar3(unsigned char x, unsigned char y, unsigned char z);

__PPU_VEC_FN_DECL__ short3 make_short3(short x, short y, short z);

__PPU_VEC_FN_DECL__ ushort3 make_ushort3(unsigned short x, unsigned short y, unsigned short z);

__PPU_VEC_FN_DECL__ int3 make_int3(int x, int y, int z);

__PPU_VEC_FN_DECL__ uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z);

__PPU_VEC_FN_DECL__ long3 make_long3(long int x, long int y, long int z);

__PPU_VEC_FN_DECL__ ulong3 make_ulong3(unsigned long int x, unsigned long int y, unsigned long int z);

__PPU_VEC_FN_DECL__ float3 make_float3(float x, float y, float z);

__PPU_VEC_FN_DECL__ longlong3 make_longlong3(long long int x, long long int y, long long int z);

__PPU_VEC_FN_DECL__ ulonglong3 make_ulonglong3(unsigned long long int x, unsigned long long int y, unsigned long long int z);

__PPU_VEC_FN_DECL__ double3 make_double3(double x, double y, double z);

/* 4-component vector constructors */

__PPU_VEC_FN_DECL__ char4 make_char4(signed char x, signed char y, signed char z, signed char w);

__PPU_VEC_FN_DECL__ uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w);

__PPU_VEC_FN_DECL__ short4 make_short4(short x, short y, short z, short w);

__PPU_VEC_FN_DECL__ ushort4 make_ushort4(unsigned short x, unsigned short y, unsigned short z, unsigned short w);

__PPU_VEC_FN_DECL__ int4 make_int4(int x, int y, int z, int w);

__PPU_VEC_FN_DECL__ uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w);

__PPU_VEC_FN_DECL__ long4 make_long4(long int x, long int y, long int z, long int w);

__PPU_VEC_FN_DECL__ long4_16a make_long4_16a(long int x, long int y, long int z, long int w);

__PPU_VEC_FN_DECL__ long4_32a make_long4_32a(long int x, long int y, long int z, long int w);

__PPU_VEC_FN_DECL__ ulong4 make_ulong4(unsigned long int x, unsigned long int y, unsigned long int z, unsigned long int w);

__PPU_VEC_FN_DECL__ ulong4_16a make_ulong4_16a(unsigned long int x, unsigned long int y, unsigned long int z, unsigned long int w);

__PPU_VEC_FN_DECL__ ulong4_32a make_ulong4_32a(unsigned long int x, unsigned long int y, unsigned long int z, unsigned long int w);

__PPU_VEC_FN_DECL__ float4 make_float4(float x, float y, float z, float w);

__PPU_VEC_FN_DECL__ longlong4 make_longlong4(long long int x, long long int y, long long int z, long long int w);

__PPU_VEC_FN_DECL__ longlong4_16a make_longlong4_16a(long long int x, long long int y, long long int z, long long int w);

__PPU_VEC_FN_DECL__ longlong4_32a make_longlong4_32a(long long int x, long long int y, long long int z, long long int w);

__PPU_VEC_FN_DECL__ ulonglong4 make_ulonglong4(unsigned long long int x, unsigned long long int y, unsigned long long int z, unsigned long long int w);

__PPU_VEC_FN_DECL__ ulonglong4_16a make_ulonglong4_16a(unsigned long long int x, unsigned long long int y, unsigned long long int z, unsigned long long int w);

__PPU_VEC_FN_DECL__ ulonglong4_32a make_ulonglong4_32a(unsigned long long int x, unsigned long long int y, unsigned long long int z, unsigned long long int w);

__PPU_VEC_FN_DECL__ double4 make_double4(double x, double y, double z, double w);

__PPU_VEC_FN_DECL__ double4_16a make_double4_16a(double x, double y, double z, double w);

__PPU_VEC_FN_DECL__ double4_32a make_double4_32a(double x, double y, double z, double w);

#undef __PPU_VEC_FN_DECL__

#include "vector_functions.hpp"

#ifndef __HGGCCC__

#ifdef __NEED_RESTORE_HOST_DEF__
  #pragma pop_macro("__host__")
#else
  #undef __host__
#endif
#ifdef __NEED_RESTORE_DEVICE_DEF__
  #pragma pop_macro("__device__")
#else
  #undef __device__
#endif
#ifdef __NEED_RESTORE_DEVICE_BUILTIN_DEF__
  #pragma pop_macro("__device_builtin__")
#else
  #undef __device_builtin__
#endif
#ifdef __NEED_RESTORE_ALIGN_DEF__
  #pragma pop_macro("__align__")
#else
  #undef __align__
#endif
#ifdef __NEED_RESTORE_BUILTIN_ALIGN_DEF__
  #pragma pop_macro("__builtin_align__")
#else
  #undef __builtin_align__
#endif

#endif /* __HGGCCC__ */

#endif /* __VECTOR_FUNCTIONS_H__ */
