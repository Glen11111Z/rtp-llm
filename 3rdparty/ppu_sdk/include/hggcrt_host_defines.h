#if !defined(__HGGCRT_HOST_DEFINES_H__)
#define __HGGCRT_HOST_DEFINES_H__

#if defined(__HGGCCC_RTC__)
#define __volatile__ volatile
#endif /* __HGGCCC_RTC__ */

#define __no_return__ \
        __attribute__((noreturn))

#if defined(__HGGCCC__) || defined(__HGGC_ARCH__) || defined(__HGGC_LIBDEVICE__)
/* gcc allows users to define attributes with underscores, 
   e.g., __attribute__((__noinline__)).
   Consider a non-HGGC source file (e.g. .cpp) that has the 
   above attribute specification, and includes this header file. In that case,
   defining __noinline__ as below  would cause a gcc compilation error.
   Hence, only define __noinline__ when the code is being processed
   by a  HGGC compiler component.
*/
#define __noinline__ \
        __attribute__((noinline))
#endif /* __HGGCCC__  || __HGGC_ARCH__ || __HGGC_LIBDEVICE__ */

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

#else /* defined(__GNUC__) && (__GNUC__ < 4 || (__GNUC__ == 4 && __GNUC_MINOR__ < 3 && !defined(__clang__))) */

#define __specialization_static

#endif /* defined(__GNUC__) && (__GNUC__ < 4 || (__GNUC__ == 4 && __GNUC_MINOR__ < 3 && !defined(__clang__))) */

#if !defined(__HGGCCC__) && !defined(__HGGC_LIBDEVICE__)

#undef __annotate__
#define __annotate__(a)

#else /* !__HGGCCC__ && !__HGGC_LIBDEVICE__ */

#define __launch_bounds__(...) \
        __annotate__(launch_bounds(__VA_ARGS__))

#endif /* !__HGGCCC__ && !__HGGC_LIBDEVICE__ */

#if defined(__HGGCCC__) || defined(__HGGC_LIBDEVICE__) || defined(__GNUC__)

#define __builtin_align__(a) \
        __align__(a)

#else /* __HGGCCC__ || __HGGC_LIBDEVICE__ || __GNUC__ */

#define __builtin_align__(a)

#endif /* __HGGCCC__ || __HGGC_LIBDEVICE__ || __GNUC__ */

#if defined(__HGGCCC__) || !defined(__host__)
#ifndef __host__
#define __host__ \
        __location__(host)
#endif
#endif /* defined(__HGGCCC__) || !defined(__host__) */
#if defined(__HGGCCC__) || !defined(__device__)
#ifndef __device__
#define __device__ \
        __location__(device)
#endif
#endif /* defined(__HGGCCC__) || !defined(__device__) */
#if defined(__HGGCCC__) || !defined(__global__)
#ifndef __global__
#define __global__ \
        __location__(global)
#endif
#endif /* defined(__HGGCCC__) || !defined(__global__) */
#if defined(__HGGCCC__) || !defined(__shared__)
#ifndef __shared__
#define __shared__ \
        __location__(shared)
#endif
#endif /* defined(__HGGCCC__) || !defined(__shared__) */
#if defined(__HGGCCC__) || !defined(__constant__)
#ifndef __constant__
#define __constant__ \
        __location__(constant)
#endif
#endif /* defined(__HGGCCC__) || !defined(__constant__) */
#if defined(__HGGCCC__) || !defined(__managed__)
#ifndef __managed__
#define __managed__ \
        __location__(managed)
#endif
#endif /* defined(__HGGCCC__) || !defined(__managed__) */

#if !defined(__HGGCCC__)
#ifndef __device_builtin__
#define __device_builtin__
#endif
#ifndef __hggcrt_builtin__
#define __hggcrt_builtin__
#endif
#else /* defined(__HGGCCC__) */
#ifndef __device_builtin__
#define __device_builtin__ \
        __location__(device_builtin)
#endif
#ifndef __hggcrt_builtin__
#define __hggcrt_builtin__
#endif
#endif /* !defined(__HGGCCC__) */

#endif /* !__HOST_DEFINES_H__ */
