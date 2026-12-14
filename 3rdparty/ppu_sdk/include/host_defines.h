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

#if !defined(__HGGCRT_HOST_DEFINES_H__)
#define __HGGCRT_HOST_DEFINES_H__

#if defined(__HGGCCC_RTC__)
#define __volatile__ volatile
#endif

#define __no_return__ \
        __attribute__((noreturn))

#if defined(__HGGCCC__) || defined(__HGGC_ARCH__) || defined(__HGGC_LIBDEVICE__)

#define __noinline__ \
        __attribute__((noinline))
#endif

#define __forceinline__ \
        __inline__ __attribute__((always_inline))
#define __align__(n) \
        __attribute__((aligned(n)))
#define __thread__ \
        __thread
#define __import__
#define __export__
#define __cdecl

#if !defined(__annotate__)
#define __annotate__(a) \
        __attribute__((a))
#endif

#define __location__(a) \
        __annotate__(a)
#define HGGCRTAPI

#if defined(__GNUC__) && (__GNUC__ < 4 || (__GNUC__ == 4 && __GNUC_MINOR__ < 3 && !defined(__clang__)))

#define __specialization_static \
        static

#else

#define __specialization_static

#endif

#if !defined(__HGGCCC__) && !defined(__HGGC_LIBDEVICE__)

#undef __annotate__
#define __annotate__(a)

#else

#define __launch_bounds__(...) \
        __annotate__(launch_bounds(__VA_ARGS__))

#endif

#if defined(__HGGCCC__) || defined(__HGGC_LIBDEVICE__) || defined(__GNUC__)

#define __builtin_align__(a) \
        __align__(a)

#else

#define __builtin_align__(a)

#endif

#if defined(__HGGCCC__) || !defined(__host__)
#ifndef __host__
#define __host__ \
        __location__(host)
#endif
#endif
#if defined(__HGGCCC__) || !defined(__device__)
#ifndef __device__
#define __device__ \
        __location__(device)
#endif
#endif
#if defined(__HGGCCC__) || !defined(__global__)
#ifndef __global__
#define __global__ \
        __location__(global)
#endif
#endif
#if defined(__HGGCCC__) || !defined(__shared__)
#ifndef __shared__
#define __shared__ \
        __location__(shared)
#endif
#endif
#if defined(__HGGCCC__) || !defined(__constant__)
#ifndef __constant__
#define __constant__ \
        __location__(constant)
#endif
#endif
#if defined(__HGGCCC__) || !defined(__managed__)
#ifndef __managed__
#define __managed__ \
        __location__(managed)
#endif
#endif

#if !defined(__HGGCCC__)
#ifndef __device_builtin__
#define __device_builtin__
#endif
#ifndef __hggcrt_builtin__
#define __hggcrt_builtin__
#endif
#else
#ifndef __device_builtin__
#define __device_builtin__ \
        __location__(device_builtin)
#endif
#ifndef __hggcrt_builtin__
#define __hggcrt_builtin__
#endif
#endif

#endif