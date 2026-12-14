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

#ifndef __VECTOR_TYPES_H__
#define __VECTOR_TYPES_H__

#include "host_defines.h"

#ifndef __HGGCCC__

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

/*
 * Macro for defining 8-byte aligned vector structs.
 */
#define __hggc_builtin_vector_align8(tag, members)  \
  struct __device_builtin__ __align__(8) tag { members }

/* ===================================================================
 *  Scalar vector types (1-component)
 * =================================================================== */

struct __device_builtin__ char1 {
    signed char x;
};
typedef __device_builtin__ struct char1 char1;

struct __device_builtin__ uchar1 {
    unsigned char x;
};
typedef __device_builtin__ struct uchar1 uchar1;

struct __device_builtin__ short1 {
    short x;
};
typedef __device_builtin__ struct short1 short1;

struct __device_builtin__ ushort1 {
    unsigned short x;
};
typedef __device_builtin__ struct ushort1 ushort1;

struct __device_builtin__ int1 {
    int x;
};
typedef __device_builtin__ struct int1 int1;

struct __device_builtin__ uint1 {
    unsigned int x;
};
typedef __device_builtin__ struct uint1 uint1;

struct __device_builtin__ long1 {
    long int x;
};
typedef __device_builtin__ struct long1 long1;

struct __device_builtin__ ulong1 {
    unsigned long x;
};
typedef __device_builtin__ struct ulong1 ulong1;

struct __device_builtin__ float1 {
    float x;
};
typedef __device_builtin__ struct float1 float1;

struct __device_builtin__ longlong1 {
    long long int x;
};
typedef __device_builtin__ struct longlong1 longlong1;

struct __device_builtin__ ulonglong1 {
    unsigned long long int x;
};
typedef __device_builtin__ struct ulonglong1 ulonglong1;

struct __device_builtin__ double1 {
    double x;
};
typedef __device_builtin__ struct double1 double1;

/* ===================================================================
 *  Two-component vector types
 * =================================================================== */

struct __device_builtin__ __align__(2) char2 {
    signed char x;
    signed char y;
};
typedef __device_builtin__ struct char2 char2;

struct __device_builtin__ __align__(2) uchar2 {
    unsigned char x;
    unsigned char y;
};
typedef __device_builtin__ struct uchar2 uchar2;

struct __device_builtin__ __align__(4) short2 {
    short x;
    short y;
};
typedef __device_builtin__ struct short2 short2;

struct __device_builtin__ __align__(4) ushort2 {
    unsigned short x;
    unsigned short y;
};
typedef __device_builtin__ struct ushort2 ushort2;

__hggc_builtin_vector_align8(int2, int x; int y;);
typedef __device_builtin__ struct int2 int2;

__hggc_builtin_vector_align8(uint2, unsigned int x; unsigned int y;);
typedef __device_builtin__ struct uint2 uint2;

struct __device_builtin__ __align__(2*sizeof(long int)) long2 {
    long int x;
    long int y;
};
typedef __device_builtin__ struct long2 long2;

struct __device_builtin__ __align__(2*sizeof(unsigned long int)) ulong2 {
    unsigned long int x;
    unsigned long int y;
};
typedef __device_builtin__ struct ulong2 ulong2;

__hggc_builtin_vector_align8(float2, float x; float y;);
typedef __device_builtin__ struct float2 float2;

struct __device_builtin__ __builtin_align__(16) longlong2 {
    long long int x;
    long long int y;
};
typedef __device_builtin__ struct longlong2 longlong2;

struct __device_builtin__ __builtin_align__(16) ulonglong2 {
    unsigned long long int x;
    unsigned long long int y;
};
typedef __device_builtin__ struct ulonglong2 ulonglong2;

struct __device_builtin__ __builtin_align__(16) double2 {
    double x;
    double y;
};
typedef __device_builtin__ struct double2 double2;

/* ===================================================================
 *  Three-component vector types
 * =================================================================== */

struct __device_builtin__ char3 {
    signed char x;
    signed char y;
    signed char z;
};
typedef __device_builtin__ struct char3 char3;

struct __device_builtin__ uchar3 {
    unsigned char x;
    unsigned char y;
    unsigned char z;
};
typedef __device_builtin__ struct uchar3 uchar3;

struct __device_builtin__ short3 {
    short x;
    short y;
    short z;
};
typedef __device_builtin__ struct short3 short3;

struct __device_builtin__ ushort3 {
    unsigned short x;
    unsigned short y;
    unsigned short z;
};
typedef __device_builtin__ struct ushort3 ushort3;

struct __device_builtin__ int3 {
    int x;
    int y;
    int z;
};
typedef __device_builtin__ struct int3 int3;

struct __device_builtin__ uint3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
};
typedef __device_builtin__ struct uint3 uint3;

struct __device_builtin__ long3 {
    long int x;
    long int y;
    long int z;
};
typedef __device_builtin__ struct long3 long3;

struct __device_builtin__ ulong3 {
    unsigned long int x;
    unsigned long int y;
    unsigned long int z;
};
typedef __device_builtin__ struct ulong3 ulong3;

struct __device_builtin__ float3 {
    float x;
    float y;
    float z;
};
typedef __device_builtin__ struct float3 float3;

struct __device_builtin__ longlong3 {
    long long int x;
    long long int y;
    long long int z;
};
typedef __device_builtin__ struct longlong3 longlong3;

struct __device_builtin__ ulonglong3 {
    unsigned long long int x;
    unsigned long long int y;
    unsigned long long int z;
};
typedef __device_builtin__ struct ulonglong3 ulonglong3;

struct __device_builtin__ double3 {
    double x;
    double y;
    double z;
};
typedef __device_builtin__ struct double3 double3;

/* ===================================================================
 *  Four-component vector types
 * =================================================================== */

struct __device_builtin__ __align__(4) char4 {
    signed char x;
    signed char y;
    signed char z;
    signed char w;
};
typedef __device_builtin__ struct char4 char4;

struct __device_builtin__ __align__(4) uchar4 {
    unsigned char x;
    unsigned char y;
    unsigned char z;
    unsigned char w;
};
typedef __device_builtin__ struct uchar4 uchar4;

__hggc_builtin_vector_align8(short4, short x; short y; short z; short w;);
typedef __device_builtin__ struct short4 short4;

__hggc_builtin_vector_align8(ushort4,
    unsigned short x; unsigned short y;
    unsigned short z; unsigned short w;);
typedef __device_builtin__ struct ushort4 ushort4;

struct __device_builtin__ __builtin_align__(16) int4 {
    int x;
    int y;
    int z;
    int w;
};
typedef __device_builtin__ struct int4 int4;

struct __device_builtin__ __builtin_align__(16) uint4 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
    unsigned int w;
};
typedef __device_builtin__ struct uint4 uint4;

struct __device_builtin__ __builtin_align__(16) long4 {
    long int x;
    long int y;
    long int z;
    long int w;
};
typedef __device_builtin__ struct long4 long4;

struct __device_builtin__ __builtin_align__(16) ulong4 {
    unsigned long int x;
    unsigned long int y;
    unsigned long int z;
    unsigned long int w;
};
typedef __device_builtin__ struct ulong4 ulong4;

struct __device_builtin__ __builtin_align__(16) long4_16a {
    long int x;
    long int y;
    long int z;
    long int w;
};
typedef __device_builtin__ struct long4_16a long4_16a;


struct __device_builtin__ __builtin_align__(16) ulong4_16a {
    unsigned long int x;
    unsigned long int y;
    unsigned long int z;
    unsigned long int w;
};
typedef __device_builtin__ struct ulong4_16a ulong4_16a;

struct __device_builtin__ __builtin_align__(32) long4_32a {
    long int x;
    long int y;
    long int z;
    long int w;
};
typedef __device_builtin__ struct long4_32a long4_32a;

struct __device_builtin__ __builtin_align__(32) ulong4_32a {
    unsigned long int x;
    unsigned long int y;
    unsigned long int z;
    unsigned long int w;
};
typedef __device_builtin__ struct ulong4_32a ulong4_32a;

struct __device_builtin__ __builtin_align__(16) float4 {
    float x;
    float y;
    float z;
    float w;
};
typedef __device_builtin__ struct float4 float4;

struct __device_builtin__ __builtin_align__(16) longlong4 {
    long long int x;
    long long int y;
    long long int z;
    long long int w;
};
typedef __device_builtin__ struct longlong4 longlong4;

struct __device_builtin__ __builtin_align__(16) ulonglong4 {
    unsigned long long int x;
    unsigned long long int y;
    unsigned long long int z;
    unsigned long long int w;
};
typedef __device_builtin__ struct ulonglong4 ulonglong4;

struct __device_builtin__ __builtin_align__(16) longlong4_16a {
    long long int x;
    long long int y;
    long long int z;
    long long int w;
};
typedef __device_builtin__ struct longlong4_16a longlong4_16a;

struct __device_builtin__ __builtin_align__(16) ulonglong4_16a {
    unsigned long long int x;
    unsigned long long int y;
    unsigned long long int z;
    unsigned long long int w;
};
typedef __device_builtin__ struct ulonglong4_16a ulonglong4_16a;

struct __device_builtin__ __builtin_align__(32) longlong4_32a {
    long long int x;
    long long int y;
    long long int z;
    long long int w;
};
typedef __device_builtin__ struct longlong4_32a longlong4_32a;

struct __device_builtin__ __builtin_align__(32) ulonglong4_32a {
    unsigned long long int x;
    unsigned long long int y;
    unsigned long long int z;
    unsigned long long int w;
};
typedef __device_builtin__ struct ulonglong4_32a ulonglong4_32a;

struct __device_builtin__ __builtin_align__(16) double4 {
    double x;
    double y;
    double z;
    double w;
};
typedef __device_builtin__ struct double4 double4;

struct __device_builtin__ __builtin_align__(16) double4_16a {
    double x;
    double y;
    double z;
    double w;
};
typedef __device_builtin__ struct double4_16a double4_16a;

struct __device_builtin__ __builtin_align__(32) double4_32a {
    double x;
    double y;
    double z;
    double w;
};
typedef __device_builtin__ struct double4_32a double4_32a;

/* ===================================================================
 *  dim3 — grid/block dimension descriptor
 * =================================================================== */

struct __device_builtin__ dim3 {
    unsigned int x, y, z;
#if defined(__cplusplus)
#if __cplusplus >= 201103L
    __host__ __device__ constexpr dim3(unsigned int nx = 1,
                                       unsigned int ny = 1,
                                       unsigned int nz = 1)
        : x(nx), y(ny), z(nz) {}

    __host__ __device__ constexpr dim3(uint3 dims)
        : x(dims.x), y(dims.y), z(dims.z) {}

    __host__ __device__ constexpr operator uint3(void) const {
        return uint3{x, y, z};
    }
#else
    __host__ __device__ dim3(unsigned int nx = 1,
                             unsigned int ny = 1,
                             unsigned int nz = 1)
        : x(nx), y(ny), z(nz) {}

    __host__ __device__ dim3(uint3 dims)
        : x(dims.x), y(dims.y), z(dims.z) {}

    __host__ __device__ operator uint3(void) const {
        uint3 vec;
        vec.x = x;
        vec.y = y;
        vec.z = z;
        return vec;
    }
#endif
#endif /* __cplusplus */
};
typedef __device_builtin__ struct dim3 dim3;

/* ===================================================================
 *  Restore macro definitions
 * =================================================================== */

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

#endif /* __VECTOR_TYPES_H__ */
