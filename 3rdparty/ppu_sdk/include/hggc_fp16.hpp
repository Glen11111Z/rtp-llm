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

#if !defined(__HGGC_FP16_HPP__)
#define __HGGC_FP16_HPP__

#if !defined(__HGGC_FP16_H__)
#error "Do not include this file directly. Instead, include hggc_fp16.h."
#endif

#if defined(__HGGCCC__)
#include "hgrt/details/hggc_fp16_libdevice_declares.h"
#endif /* defined(__HGGCCC__) */

#define __FP162_AS_UI(var) *(reinterpret_cast<unsigned int *>(&(var)))
#define __FP162_AS_CUI(var) *(reinterpret_cast<const unsigned int *>(&(var)))
#define __FP16_AS_US(var) *(reinterpret_cast<unsigned short *>(&(var)))
#define __FP16_AS_CUS(var) *(reinterpret_cast<const unsigned short *>(&(var)))

#if defined(__cplusplus)

#define HGGCRT_INF_FP16            __ushort_as_half((unsigned short)0x7C00U)

#define HGGCRT_NAN_FP16            __ushort_as_half((unsigned short)0x7FFFU)

#define HGGCRT_MIN_DENORM_FP16     __ushort_as_half((unsigned short)0x0001U)

#define HGGCRT_MAX_NORMAL_FP16     __ushort_as_half((unsigned short)0x7BFFU)

#define HGGCRT_NEG_ZERO_FP16       __ushort_as_half((unsigned short)0x8000U)

#define HGGCRT_ZERO_FP16           __ushort_as_half((unsigned short)0x0000U)

#define HGGCRT_ONE_FP16            __ushort_as_half((unsigned short)0x3C00U)

#if defined(__CPP_VERSION_AT_LEAST_11_FP16)
#else
    __HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half() { }
#endif /* defined(__CPP_VERSION_AT_LEAST_11_FP16) */
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half &__half::operator=(const __half_raw &hr) { __x = hr.x; return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ volatile __half &__half::operator=(const __half_raw &hr) volatile { __x = hr.x; return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ volatile __half &__half::operator=(const volatile __half_raw &hr) volatile { __x = hr.x; return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator __half_raw() const { __half_raw raw_out; raw_out.x = __x; return raw_out; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator __half_raw() const volatile { __half_raw raw_out; raw_out.x = __x; return raw_out; }
#if !defined(__HGGC_NO_HALF_CONVERSIONS__)
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const float f) { __x = __float2half(f).__x;  }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const double f) { __x = __double2half(f).__x;  }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator float() const { return __half2float(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half &__half::operator=(const float f) { __x = __float2half(f).__x; return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half &__half::operator=(const double f) { __x = __double2half(f).__x; return *this; }
#if !(defined __HGGC_FP16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__)
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const short val) { __x = __short2half_rn(val).__x;  }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const unsigned short val) { __x = __ushort2half_rn(val).__x;  }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const int val) { __x = __int2half_rn(val).__x;  }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const unsigned int val) { __x = __uint2half_rn(val).__x;  }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const long val) {
    if (sizeof(long) == sizeof(long long))
    {
        __x = __ll2half_rn(static_cast<long long>(val)).__x;
    } else {
        __x = __int2half_rn(static_cast<int>(val)).__x;
    }
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const unsigned long val) {
    if (sizeof(unsigned long) == sizeof(unsigned long long))
    {
        __x = __ull2half_rn(static_cast<unsigned long long>(val)).__x;
    } else {
        __x = __uint2half_rn(static_cast<unsigned int>(val)).__x;
    }
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const long long val) { __x = __ll2half_rn(val).__x;  }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::__half(const unsigned long long val) { __x = __ull2half_rn(val).__x; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator signed char() const { return __half2char_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator unsigned char() const { return __half2uchar_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator char() const {
    if (((char)-1) < (char)0) {
        return static_cast<char>(__half2char_rz(*this));
    }
    return static_cast<char>(__half2uchar_rz(*this));
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator short() const { return __half2short_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator unsigned short() const { return __half2ushort_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator int() const { return __half2int_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator unsigned int() const { return __half2uint_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator long() const {
    if (sizeof(long) == sizeof(long long)) {
        return static_cast<long>(__half2ll_rz(*this));
    }
    return static_cast<long>(__half2int_rz(*this));
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator unsigned long() const {
    if (sizeof(unsigned long) == sizeof(unsigned long long)) {
        return static_cast<unsigned long>(__half2ull_rz(*this));
    }
    return static_cast<unsigned long>(__half2uint_rz(*this));
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator long long() const { return __half2ll_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator unsigned long long() const { return __half2ull_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half &__half::operator=(const short val) { __x = __short2half_rn(val).__x; return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half &__half::operator=(const unsigned short val) { __x = __ushort2half_rn(val).__x; return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half &__half::operator=(const int val) { __x = __int2half_rn(val).__x; return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half &__half::operator=(const unsigned int val) { __x = __uint2half_rn(val).__x; return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half &__half::operator=(const long long val) { __x = __ll2half_rn(val).__x; return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half &__half::operator=(const unsigned long long val) { __x = __ull2half_rn(val).__x; return *this; }
#endif /* #if !(defined __HGGC_FP16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__) */
#endif /* !defined(__HGGC_NO_HALF_CONVERSIONS__) */
#if !defined(__HGGC_NO_HALF_OPERATORS__)
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator+(const __half &lh, const __half &rh) { return __hadd(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator-(const __half &lh, const __half &rh) { return __hsub(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator*(const __half &lh, const __half &rh) { return __hmul(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator/(const __half &lh, const __half &rh) { return __hdiv(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator+=(__half &lh, const __half &rh) { lh = __hadd(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator-=(__half &lh, const __half &rh) { lh = __hsub(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator*=(__half &lh, const __half &rh) { lh = __hmul(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator/=(__half &lh, const __half &rh) { lh = __hdiv(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator++(__half &h)      { __half_raw one_raw; one_raw.x = 0x3C00U; h += one_raw; return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator--(__half &h)      { __half_raw one_raw; one_raw.x = 0x3C00U; h -= one_raw; return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half  operator++(__half &h, const int ignored)
{
    static_cast<void>(ignored);
    const __half before = h;
    __half_raw one_raw;
    one_raw.x = 0x3C00U;
    h += one_raw;
    return before;
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half  operator--(__half &h, const int ignored)
{
    static_cast<void>(ignored);
    const __half before = h;
    __half_raw one_raw;
    one_raw.x = 0x3C00U;
    h -= one_raw;
    return before;
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator+(const __half &h) { return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator-(const __half &h) { return __hneg(h); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator==(const __half &lh, const __half &rh) { return __heq(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator!=(const __half &lh, const __half &rh) { return __hneu(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator> (const __half &lh, const __half &rh) { return __hgt(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator< (const __half &lh, const __half &rh) { return __hlt(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator>=(const __half &lh, const __half &rh) { return __hge(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator<=(const __half &lh, const __half &rh) { return __hle(lh, rh); }
#endif /* !defined(__HGGC_NO_HALF_OPERATORS__) */
#if defined(__CPP_VERSION_AT_LEAST_11_FP16)
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::__half2(const __half2 &&src) { __FP162_AS_UI(*this) = std::move(__FP162_AS_CUI(src)); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2 &__half2::operator=(const __half2 &&src) { __FP162_AS_UI(*this) = std::move(__FP162_AS_CUI(src)); return *this; }    
#else
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::__half2() {}
#endif /* defined(__CPP_VERSION_AT_LEAST_11_FP16) */
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::__half2(const __half2 &src) { __FP162_AS_UI(*this) = __FP162_AS_CUI(src); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2 &__half2::operator=(const __half2 &src) { __FP162_AS_UI(*this) = __FP162_AS_CUI(src); return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::__half2(const __half2_raw &h2r ) { __FP162_AS_UI(*this) = __FP162_AS_CUI(h2r); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2 &__half2::operator=(const __half2_raw &h2r) { __FP162_AS_UI(*this) = __FP162_AS_CUI(h2r); return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::operator __half2_raw() const { __half2_raw raw_out = {}; __FP162_AS_UI(raw_out) = __FP162_AS_CUI(*this); return raw_out; }
#if !defined(__HGGC_NO_HALF2_OPERATORS__)
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator+(const __half2 &lh, const __half2 &rh) { return __hadd2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator-(const __half2 &lh, const __half2 &rh) { return __hsub2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator*(const __half2 &lh, const __half2 &rh) { return __hmul2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator/(const __half2 &lh, const __half2 &rh) { return __h2div(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator+=(__half2 &lh, const __half2 &rh) { lh = __hadd2(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator-=(__half2 &lh, const __half2 &rh) { lh = __hsub2(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator*=(__half2 &lh, const __half2 &rh) { lh = __hmul2(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator/=(__half2 &lh, const __half2 &rh) { lh = __h2div(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 &operator++(__half2 &h)      { __half2_raw ones; ones.x = 0x3C00U; ones.y = 0x3C00U; h = __hadd2(h, ones); return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 &operator--(__half2 &h)      { __half2_raw ones; ones.x = 0x3C00U; ones.y = 0x3C00U; h = __hsub2(h, ones); return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2  operator++(__half2 &h, const int ignored)
{
    static_cast<void>(ignored);
    const __half2 before = h;
    __half2_raw ones;
    ones.x = 0x3C00U;
    ones.y = 0x3C00U;
    h = __hadd2(h, ones);
    return before;
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2  operator--(__half2 &h, const int ignored)
{
    static_cast<void>(ignored);
    const __half2 before = h;
    __half2_raw ones;
    ones.x = 0x3C00U;
    ones.y = 0x3C00U;
    h = __hsub2(h, ones);
    return before;
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator+(const __half2 &h) { return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator-(const __half2 &h) { return __hneg2(h); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator==(const __half2 &lh, const __half2 &rh) { return __hbeq2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator!=(const __half2 &lh, const __half2 &rh) { return __hbneu2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator>(const __half2 &lh, const __half2 &rh) { return __hbgt2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator<(const __half2 &lh, const __half2 &rh) { return __hblt2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator>=(const __half2 &lh, const __half2 &rh) { return __hbge2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ bool operator<=(const __half2 &lh, const __half2 &rh) { return __hble2(lh, rh); }
#endif /* !defined(__HGGC_NO_HALF2_OPERATORS__) */

#if defined(__GNUC__)
#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6)
#pragma GCC diagnostic pop
#endif /* __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6) */
#endif /* defined(__GNUC__) */

#undef __HGGC_HOSTDEVICE__
#undef __HGGC_ALIGN__


__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __lows2half2(const __half2 a, const __half2 b)
{
    __half2 val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_lows2half2_2f16(a, b);
#else
    val.x = a.x;
    val.y = b.x;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __highs2half2(const __half2 a, const __half2 b)
{
    __half2 val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_highs2half2_2f16(a, b);
#else
    val.x = a.y;
    val.y = b.y;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __low2half(const __half2 a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_low2half_2f16(a);
#else
    val = a.x;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ int __hisinf(const __half a)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_isinf_f16(a);
#else
    const unsigned short raw_val = __half_raw(a).x;
    if (raw_val == 0xFC00U) {
        return -1;
    }
    if (raw_val == 0x7C00U) {
        return 1;
    }
    return 0;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __low2half2(const __half2 a)
{
    __half2 val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_low2half2_2f16(a);
#else
    val.x = a.x;
    val.y = a.x;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __high2half2(const __half2 a)
{
    __half2 val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_high2half2_2f16(a);
#else
    val.x = a.y;
    val.y = a.y;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __high2half(const __half2 a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_high2half_2f16(a);
#else
    val = a.y;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __halves2half2(const __half a, const __half b)
{
    __half2 val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_halves2half2_2f16(a, b);
#else
    val.x = a;
    val.y = b;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __half2half2(const __half a)
{
    __half2 val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_half2half2_2f16(a);
#else
    val.x = a;
    val.y = a;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __lowhigh2highlow(const __half2 a)
{
    __half2 val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_lowhigh2highlow_2f16(a);
#else
    val.x = a.y;
    val.y = a.x;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ short int __half_as_short(const __half h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_half_as_short_f16(h);
#else
    return static_cast<short int>(__half_raw(h).x);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned short int __half_as_ushort(const __half h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_half_as_ushort_f16(h);
#else
    return __half_raw(h).x;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short_as_half(const short int i)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_short_as_half_f16(i);
#else
    __half_raw hr;
    hr.x = static_cast<unsigned short int>(i);
    return __half(hr);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort_as_half(const unsigned short int i)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_ushort_as_half_f16(i);
#else
    __half_raw hr;
    hr.x = i;
    return __half(hr);
#endif
}

#if !defined(__HGGCCC_RTC__) && !defined(__LIBPPUDEVICE_INTERNAL__)
static inline unsigned short __internal_float2half(const float f, unsigned int &sign, unsigned int &trailing_bits)
{
    unsigned int bit_pattern;
#if defined(__HGGCCC__)
    (void)memcpy(&bit_pattern, &f, sizeof(f));
#else
    (void)std::memcpy(&bit_pattern, &f, sizeof(f));
#endif
    sign = (bit_pattern >> 16U) & 0x8000U;
    const unsigned int magnitude = bit_pattern & 0x7fffffffU;
    unsigned int half_bits;

    if (magnitude < 0x33000001U) {
        trailing_bits = magnitude;
        half_bits = sign;
    } else if (magnitude < 0x38800000U) {
        const unsigned int biased_exp = magnitude >> 23U;
        const unsigned int displacement = 0x7eU - biased_exp;
        unsigned int significand = (magnitude & 0x7fffffU) | 0x800000U;
        trailing_bits = significand << (32U - displacement);
        half_bits = sign | (significand >> displacement);
        half_bits &= 0x0000FFFFU;
    } else if (magnitude <= 0x477fefffU) {
        trailing_bits = magnitude << 19U;
        half_bits = sign | ((magnitude - 0x38000000U) >> 13U);
    } else if (magnitude < 0x7f800000U) {
        trailing_bits = 0x80000000U;
        half_bits = sign | 0x7bffU;
    } else {
        trailing_bits = 0U;
        const bool is_nan = (magnitude != 0x7f800000U);
        half_bits = is_nan ? 0x7fffU : (sign | 0x7c00U);
    }
    return static_cast<unsigned short>(half_bits);
}
#endif  /* !defined(__HGGCCC_RTC__) && !defined(__LIBPPUDEVICE_INTERNAL__) */

__HGGC_HOSTDEVICE_FP16_DECL__ __half __double2half(const double a)
{
#if defined(__HGGC_ARCH__)
    __half val;
    val = __ppukernel_double2half_f16(a);
    return val;
#else
    unsigned long long int dbl_bits;
    #if defined(__HGGCCC__)
        (void)memcpy(&dbl_bits, &a, sizeof(a));
    #else
        (void)std::memcpy(&dbl_bits, &a, sizeof(a));
    #endif
    const unsigned long long int abs_dbl = dbl_bits & 0x7fffffffffffffffULL;

    const bool out_of_precision_range =
        (abs_dbl >= 0x40f0000000000000ULL) || (abs_dbl <= 0x3e60000000000000ULL);
    if (out_of_precision_range)
    {
        return __float2half(static_cast<float>(a));
    }

    const bool is_normal_half_range = (abs_dbl >= 0x3f10000000000000ULL);
    unsigned long long shifter_bits = is_normal_half_range
        ? ((dbl_bits & 0x7ff0000000000000ULL) + 0x02A0000000000000ULL)
        : 0x41B0000000000000ULL;
    shifter_bits |= 0x0008000000000000ULL;

    double shifter_val;
    #if defined(__HGGCCC__)
        (void)memcpy(&shifter_val, &shifter_bits, sizeof(shifter_bits));
    #else
        (void)std::memcpy(&shifter_val, &shifter_bits, sizeof(shifter_bits));
    #endif

    double biased = a + shifter_val;
    unsigned long long int biased_bits;
    #if defined(__HGGCCC__)
        (void)memcpy(&biased_bits, &biased, sizeof(biased));
    #else
        (void)std::memcpy(&biased_bits, &biased, sizeof(biased));
    #endif
    biased_bits &= 0x7fffffffffffffffULL;
    #if defined(__HGGCCC__)
        (void)memcpy(&biased, &biased_bits, sizeof(biased));
    #else
        (void)std::memcpy(&biased, &biased_bits, sizeof(biased));
    #endif

    const float narrowed = static_cast<float>(biased - shifter_val);
    return __float2half(narrowed);
#endif
}

__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_f16(a);
#else
    __half_raw hr;
    unsigned int sgn = 0U;
    unsigned int tail = 0U;
    hr.x = __internal_float2half(a, sgn, tail);
    const unsigned int midpoint = 0x80000000U;
    const bool is_tie = (tail == midpoint);
    const bool above_mid = (tail > midpoint);
    const bool lsb_set = ((hr.x & 0x1U) != 0U);
    hr.x += (above_mid || (is_tie && lsb_set)) ? 1U : 0U;
    val = hr;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_rn(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_rn_f16(a);
#else
    __half_raw hr;
    unsigned int sgn = 0U;
    unsigned int tail = 0U;
    hr.x = __internal_float2half(a, sgn, tail);
    const unsigned int halfway = 0x80000000U;
    const bool past_halfway = (tail > halfway);
    const bool exactly_halfway = (tail == halfway);
    const bool odd_result = ((hr.x & 0x1U) != 0U);
    if (past_halfway || (exactly_halfway && odd_result)) {
        hr.x++;
    }
    val = hr;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_rz(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_rz_f16(a);
#else
    unsigned int sgn = 0U;
    unsigned int tail = 0U;
    __half_raw hr;
    hr.x = __internal_float2half(a, sgn, tail);
    val = hr;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_rd(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_rd_f16(a);
#else
    unsigned int sgn = 0U;
    unsigned int tail = 0U;
    __half_raw hr;
    hr.x = __internal_float2half(a, sgn, tail);
    const bool has_tail = (tail != 0U);
    const bool is_negative = (sgn != 0U);
    hr.x += (has_tail && is_negative) ? 1U : 0U;
    val = hr;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_ru(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_ru_f16(a);
#else
    unsigned int sgn = 0U;
    unsigned int tail = 0U;
    __half_raw hr;
    hr.x = __internal_float2half(a, sgn, tail);
    const bool has_tail = (tail != 0U);
    const bool is_positive = (sgn == 0U);
    hr.x += (has_tail && is_positive) ? 1U : 0U;
    val = hr;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __float2half2_rn(const float a)
{
    __half2 val;
#if defined(__HGGC_ARCH__)
	val = __ppukernel_float2half2_rn_2f16(a);
#else
    val = __half2(__float2half_rn(a), __float2half_rn(a));
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __floats2half2_rn(const float a, const float b)
{
    __half2 val;
#if defined(__HGGC_ARCH__)
	val = __ppukernel_floats2half2_rn_2f16(a, b);
#else
    val = __half2(__float2half_rn(a), __float2half_rn(b));
#endif
    return val;
}

#if !defined(__HGGCCC_RTC__) && !defined(__LIBPPUDEVICE_INTERNAL__)
static inline float __internal_half2float(const unsigned short h)
{
    unsigned int polarity = (static_cast<unsigned int>(h) >> 15U) & 1U;
    unsigned int biased_exp = (static_cast<unsigned int>(h) >> 10U) & 0x1fU;
    unsigned int significand = (static_cast<unsigned int>(h) & 0x3ffU) << 13U;
    float output;

    if ((biased_exp == 0U) && (significand != 0U)) {
        unsigned int norm_shift = 0U;
        unsigned int probe = significand;
        while ((probe & 0x800000U) == 0U) {
            probe <<= 1U;
            norm_shift++;
        }
        significand = probe & 0x7fffffU;
        biased_exp = 0x71U - norm_shift;
    } else if (biased_exp == 0x1fU) {
        const bool nan_detected = (significand != 0U);
        polarity = nan_detected ? 0U : polarity;
        significand = nan_detected ? 0x7fffffU : 0U;
        biased_exp = 0xffU;
    } else if (biased_exp != 0U) {
        biased_exp += 0x70U;
    }

    const unsigned int assembled = (polarity << 31U) | (biased_exp << 23U) | significand;
#if defined(__HGGCCC__)
    (void)memcpy(&output, &assembled, sizeof(assembled));
#else
    (void)std::memcpy(&output, &assembled, sizeof(assembled));
#endif
    return output;
}
#endif  /* !defined(__HGGCCC_RTC__) && !defined(__LIBPPUDEVICE_INTERNAL__) */

__HGGC_HOSTDEVICE_FP16_DECL__ float __half2float(const __half a)
{
    float val;
#if defined(__HGGC_ARCH__)
	val = __ppukernel_half2float_f16(a);
#else
    val = __internal_half2float(static_cast<__half_raw>(a).x);
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ float __low2float(const __half2 a)
{
    float val;
#if defined(__HGGC_ARCH__)
	val = __ppukernel_low2float_2f16(a);
#else
    val = __internal_half2float(static_cast<__half2_raw>(a).x);
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ float __high2float(const __half2 a)
{
    float val;
#if defined(__HGGC_ARCH__)
	val = __ppukernel_high2float_2f16(a);
#else
    val = __internal_half2float(static_cast<__half2_raw>(a).y);
#endif
    return val;
}

__HGGC_HOSTDEVICE_FP16_DECL__ signed char __half2char_rz(const __half h)
{
    const float fv = __half2float(h);
    const unsigned short raw_x2 = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    const bool is_nan = (raw_x2 > (unsigned short)0xF800U);
    if (fv > 127.0f) {
        return is_nan ? static_cast<signed char>(0) : static_cast<signed char>(0x7f);
    }
    if (fv < -128.0f) {
        return static_cast<signed char>(0x80);
    }
    return is_nan ? static_cast<signed char>(0) : static_cast<signed char>(fv);
}

__HGGC_HOSTDEVICE_FP16_DECL__ unsigned char __half2uchar_rz(const __half h)
{
    const float fv = __half2float(h);
    const unsigned short raw_x2 = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    const bool is_nan = (raw_x2 > (unsigned short)0xF800U);
    if (is_nan || (fv < 0.0f)) {
        return 0U;
    }
    if (fv > 255.0f) {
        return 0xffU;
    }
    return static_cast<unsigned char>(fv);
}

__HGGC_HOSTDEVICE_FP16_DECL__ short int __half2short_rz(const __half h)
{
    short int result;
#if defined(__HGGC_ARCH__)
    result = __ppukernel_half2short_rz_f16(h);
#else
    const float fv = __half2float(h);
    const unsigned short raw_x2 = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    const bool is_nan = (raw_x2 > (unsigned short)0xF800U);
    if (is_nan) {
        result = 0;
    } else if (fv < static_cast<float>((short int)0x8000U)) {
        result = (short int)0x8000U;
    } else if (fv > static_cast<float>((short int)0x7fffU)) {
        result = (short int)0x7fffU;
    } else {
        result = static_cast<short int>(fv);
    }
#endif
    return result;
}

__HGGC_HOSTDEVICE_FP16_DECL__ unsigned short int __half2ushort_rz(const __half h)
{
    unsigned short int result;
#if defined(__HGGC_ARCH__)
    result = __ppukernel_half2ushort_rz_f16(h);
#else
    const float fv = __half2float(h);
    const unsigned short raw_x2 = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    const bool is_nan = (raw_x2 > (unsigned short)0xF800U);
    if (is_nan || (fv < 0.0f)) {
        result = 0U;
    } else if (fv > 65535.0f) {
        result = 0xffffU;
    } else {
        result = static_cast<unsigned short int>(fv);
    }
#endif
    return result;
}

__HGGC_HOSTDEVICE_FP16_DECL__ int __half2int_rz(const __half h)
{
    int result;
#if defined(__HGGC_ARCH__)
    result = __ppukernel_half2int_rz_f16(h);
#else
    const float fv = __half2float(h);
    const unsigned short raw_x2 = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    const bool is_nan = (raw_x2 > (unsigned short)0xF800U);
    if (is_nan) {
        result = 0;
    } else if (fv < static_cast<float>((int)0x80000000U)) {
        result = (int)0x80000000U;
    } else if (fv > static_cast<float>((int)0x7fffffffU)) {
        result = (int)0x7fffffffU;
    } else {
        result = static_cast<int>(fv);
    }
#endif
    return result;
}

__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __half2uint_rz(const __half h)
{
    unsigned int result;
#if defined(__HGGC_ARCH__)
    result = __ppukernel_half2uint_rz_f16(h);
#else
    const float fv = __half2float(h);
    const unsigned short raw_x2 = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    const bool is_nan = (raw_x2 > (unsigned short)0xF800U);
    if (is_nan || (fv < 0.0f)) {
        result = 0U;
    } else if (fv > static_cast<float>(0xffffffffU)) {
        result = 0xffffffffU;
    } else {
        result = static_cast<unsigned int>(fv);
    }
#endif
    return result;
}

__HGGC_HOSTDEVICE_FP16_DECL__ long long int __half2ll_rz(const __half h)
{
    long long int result;
#if defined(__HGGC_ARCH__)
    result = __ppukernel_half2ll_rz_f16(h);
#else
    const float fv = __half2float(h);
    const unsigned short raw_x2 = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    const bool is_nan = (raw_x2 > (unsigned short)0xF800U);
    const long long int sat_min = (long long int)0x8000000000000000ULL;
    const long long int sat_max = (long long int)0x7fffffffffffffffULL;
    if (is_nan) {
        result = sat_min;
    } else if (fv >= static_cast<float>(sat_max)) {
        result = sat_max;
    } else if (fv <= static_cast<float>(sat_min)) {
        result = sat_min;
    } else {
        result = static_cast<long long int>(fv);
    }
#endif
    return result;
}

__HGGC_HOSTDEVICE_FP16_DECL__ unsigned long long int __half2ull_rz(const __half h)
{
    unsigned long long int result;
#if defined(__HGGC_ARCH__)
    result = __ppukernel_half2ull_rz_f16(h);
#else
    const float fv = __half2float(h);
    const unsigned short raw_x2 = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    const bool is_nan = (raw_x2 > (unsigned short)0xF800U);
    if (is_nan) {
        result = 0x8000000000000000ULL;
    } else if (fv < 0.0) {
        result = 0ULL;
    } else if (fv > static_cast<float>(0xffffffffffffffffULL)) {
        result = 0xffffffffffffffffULL;
    } else {
        result = static_cast<unsigned long long int>(fv);
    }
#endif
    return result;
}

__HGGC_HOSTDEVICE_FP16_DECL__ __half2 make_half2(const __half x, const __half y)
{
    __half2 t; t.x = x; t.y = y; return t;
}

__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __float22half2_rn(const float2 a)
{
    const __half2 val = __floats2half2_rn(a.x, a.y);
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ float2 __half22float2(const __half2 a)
{
#if defined(__HGGC_ARCH__)
	float2 pair = __ppukernel_half22float2_2f16(a);
	return make_float2(pair.x, pair.y);
#else
    const float lo_val = __internal_half2float(((__half2_raw)a).x);
    const float hi_val = __internal_half2float(((__half2_raw)a).y);
    return make_float2(lo_val, hi_val);
#endif
}

#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ int __half2int_rn(const __half h)
{
    int i;
    i = __ppukernel_half2int_rn_f16(h);
    return i;
}
__HGGC_FP16_DECL__ int __half2int_rd(const __half h)
{
    int i;
    i = __ppukernel_half2int_rd_f16(h);
    return i;
}
__HGGC_FP16_DECL__ int __half2int_ru(const __half h)
{
    int i;
    i = __ppukernel_half2int_ru_f16(h);
    return i;
}
#endif /* __HGGCCC__ */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __int2half_rn(const int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_int2half_rn_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rn(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __int2half_rz(const int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_int2half_rz_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rz(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __int2half_rd(const int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_int2half_rd_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rd(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __int2half_ru(const int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_int2half_ru_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_ru(f);
#endif
    return h;
}
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ short int __half2short_rn(const __half h)
{
    short int i;
    i = __ppukernel_half2short_rn_f16(h);
    return i;
}
__HGGC_FP16_DECL__ short int __half2short_rd(const __half h)
{
    short int i;
    i = __ppukernel_half2short_rd_f16(h);
    return i;
}
__HGGC_FP16_DECL__ short int __half2short_ru(const __half h)
{
    short int i;
    i = __ppukernel_half2short_ru_f16(h);
    return i;
}
#endif
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short2half_rn(const short int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_short2half_rn_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rn(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short2half_rz(const short int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_short2half_rz_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rz(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short2half_rd(const short int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_short2half_rd_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rd(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __short2half_ru(const short int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_short2half_ru_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_ru(f);
#endif
    return h;
}
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ unsigned int __half2uint_rn(const __half h)
{
    unsigned int i;
    i = __ppukernel_half2uint_rn_f16(h);
    return i;
}
__HGGC_FP16_DECL__ unsigned int __half2uint_rd(const __half h)
{
    unsigned int i;
    i = __ppukernel_half2uint_rd_f16(h);
    return i;
}
__HGGC_FP16_DECL__ unsigned int __half2uint_ru(const __half h)
{
    unsigned int i;
    i = __ppukernel_half2uint_ru_f16(h);
    return i;
}
#endif /* __HGGCCC__*/
__HGGC_HOSTDEVICE_FP16_DECL__ __half __uint2half_rn(const unsigned int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_uint2half_rn_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rn(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __uint2half_rz(const unsigned int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_uint2half_rz_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rz(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __uint2half_rd(const unsigned int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_uint2half_rd_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rd(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __uint2half_ru(const unsigned int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_uint2half_ru_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_ru(f);
#endif
    return h;
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ unsigned short int __half2ushort_rn(const __half h)
{
    unsigned short int i;
    i = __ppukernel_half2ushort_rn_f16(h);
    return i;
}
__HGGC_FP16_DECL__ unsigned short int __half2ushort_rd(const __half h)
{
    unsigned short int i;
    i = __ppukernel_half2ushort_rd_f16(h);
    return i;
}
__HGGC_FP16_DECL__ unsigned short int __half2ushort_ru(const __half h)
{
    unsigned short int i;
    i = __ppukernel_half2ushort_ru_f16(h);
    return i;
}
#endif
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort2half_rn(const unsigned short int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ushort2half_rn_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rn(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort2half_rz(const unsigned short int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ushort2half_rz_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rz(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort2half_rd(const unsigned short int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ushort2half_rd_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rd(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ushort2half_ru(const unsigned short int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ushort2half_ru_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_ru(f);
#endif
    return h;
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ unsigned long long int __half2ull_rn(const __half h)
{
    unsigned long long int i;
    i = __ppukernel_half2ull_rn_f16(h);
    return i;
}
__HGGC_FP16_DECL__ unsigned long long int __half2ull_rd(const __half h)
{
    unsigned long long int i;
    i = __ppukernel_half2ull_rd_f16(h);
    return i;
}
__HGGC_FP16_DECL__ unsigned long long int __half2ull_ru(const __half h)
{
    unsigned long long int i;
    i = __ppukernel_half2ull_ru_f16(h);
    return i;
}
#endif /* __HGGCCC__ */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ull2half_rn(const unsigned long long int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ull2half_rn_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rn(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ull2half_rz(const unsigned long long int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ull2half_rz_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rz(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ull2half_rd(const unsigned long long int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ull2half_rd_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rd(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ull2half_ru(const unsigned long long int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ull2half_ru_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_ru(f);
#endif
    return h;
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ long long int __half2ll_rn(const __half h)
{
    long long int i;
    i = __ppukernel_half2ll_rn_f16(h);
    return i;
}
__HGGC_FP16_DECL__ long long int __half2ll_rd(const __half h)
{
    long long int i;
    i = __ppukernel_half2ll_rd_f16(h);
    return i;
}
__HGGC_FP16_DECL__ long long int __half2ll_ru(const __half h)
{
    long long int i;
    i = __ppukernel_half2ll_ru_f16(h);
    return i;
}
#endif /* __HGGCCC__ */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ll2half_rn(const long long int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ll2half_rn_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rn(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ll2half_rz(const long long int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ll2half_rz_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rz(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ll2half_rd(const long long int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ll2half_rd_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_rd(f);
#endif
    return h;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __ll2half_ru(const long long int i)
{
    __half h;
#if defined(__HGGC_ARCH__)
    h = __ppukernel_ll2half_ru_f16(i);
#else
    const float  f = static_cast<float>(i);
                 h = __float2half_ru(f);
#endif
    return h;
}
#if defined(__HGGCCC__)
__HGGC_FP16_DECL__ __half htrunc(const __half h)
{
    __half r;
    r = __ppumath_trunc_f16(h);
    return r;
}
__HGGC_FP16_DECL__ __half hceil(const __half h)
{
    __half r;
    r = __ppumath_ceil_f16(h);
    return r;
}
__HGGC_FP16_DECL__ __half hfloor(const __half h)
{
    __half r;
    r = __ppumath_floor_f16(h);
    return r;
}
__HGGC_FP16_DECL__ __half hrint(const __half h)
{
    __half r;
    r = __ppumath_rint_f16(h);
    return r;
}

__HGGC_FP16_DECL__ __half2 h2trunc(const __half2 h)
{
    __half2 val;
    val = __ppumath_trunc_2f16(h);
    return val;
}
__HGGC_FP16_DECL__ __half2 h2ceil(const __half2 h)
{
    __half2 val;
    val = __ppumath_ceil_2f16(h);
    return val;
}
__HGGC_FP16_DECL__ __half2 h2floor(const __half2 h)
{
    __half2 val;
    val = __ppumath_floor_2f16(h);
    return val;
}
__HGGC_FP16_DECL__ __half2 h2rint(const __half2 h)
{
    __half2 val;
    val = __ppumath_rint_2f16(h);
    return val;
}
#endif /* __HGGCCC__ */

__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmax(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_max_f16(a, b);
#else
    if (__hisnan(a)) {
        return __hisnan(b) ? HGGCRT_NAN_FP16 : b;
    }
    if (__hisnan(b)) {
        return a;
    }
    if (__heq(a, b)) {
        const __half_raw bits_a = __half_raw(a);
        const __half_raw bits_b = __half_raw(b);
        return (bits_a.x > bits_b.x) ? b : a;
    }
    return __hge(a, b) ? a : b;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmin(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_min_f16(a, b);
#else
    if (__hisnan(a)) {
        return __hisnan(b) ? HGGCRT_NAN_FP16 : b;
    }
    if (__hisnan(b)) {
        return a;
    }
    if (__heq(a, b)) {
        const __half_raw bits_a = __half_raw(a);
        const __half_raw bits_b = __half_raw(b);
        return (bits_a.x > bits_b.x) ? a : b;
    }
    return __hle(a, b) ? a : b;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmax_nan(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_max_nan_f16(a, b);
#else
    if (__hisnan(a) || __hisnan(b)) {
        return HGGCRT_NAN_FP16;
    }
    return __hmax(a, b);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmin_nan(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_min_nan_f16(a, b);
#else
    if (__hisnan(a) || __hisnan(b)) {
        return HGGCRT_NAN_FP16;
    }
    return __hmin(a, b);
#endif
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half __hfma_relu(const __half a, const __half b, const __half c)
{
    return __ppumath_fma_relu_f16(a, b, c);
}
#endif
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmax2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_max_2f16(a, b);
#else
    __half2 val;
    val.x = __hmax(a.x, b.x);
    val.y = __hmax(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmin2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_min_2f16(a, b);
#else
    __half2 val;
    val.x = __hmin(a.x, b.x);
    val.y = __hmin(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmax2_nan(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_max_nan_2f16(a, b);
#else
    __half2 output = __hmax2(a, b);
    if (__hisnan(a.x) || __hisnan(b.x))
    {
        output.x = HGGCRT_NAN_FP16;
    }
    if (__hisnan(a.y) || __hisnan(b.y))
    {
        output.y = HGGCRT_NAN_FP16;
    }
    return output;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmin2_nan(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_min_nan_2f16(a, b);
#else
    __half2 output = __hmin2(a, b);
    if (__hisnan(a.x) || __hisnan(b.x))
    {
        output.x = HGGCRT_NAN_FP16;
    }
    if (__hisnan(a.y) || __hisnan(b.y))
    {
        output.y = HGGCRT_NAN_FP16;
    }
    return output;
#endif
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half2 __hfma2_relu(const __half2 a, const __half2 b, const __half2 c)
{
    return __ppumath_fma_relu_2f16(a, b, c);
}
#endif
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half2 __shfl(const __half2 var, const int delta, const int width)
{
    return __shfl_sync(0xffffffffU, var, delta, width);
}
__HGGC_FP16_DECL__ __half2 __shfl_up(const __half2 var, const unsigned int delta, const int width)
{
    return __shfl_up_sync(0xffffffffU, var, delta, width);
}
__HGGC_FP16_DECL__ __half2 __shfl_down(const __half2 var, const unsigned int delta, const int width)
{
    return __shfl_down_sync(0xffffffffU, var, delta, width);
}
__HGGC_FP16_DECL__ __half2 __shfl_xor(const __half2 var, const int delta, const int width)
{
    return __shfl_xor_sync(0xffffffffU, var, delta, width);
}

__HGGC_FP16_DECL__ __half2 __shfl_sync(const unsigned mask, const __half2 var, const int delta, const int width)
{
    return __ppukernel_shfl_sync_2f16(mask, var, delta, width);
}
__HGGC_FP16_DECL__ __half2 __shfl_up_sync(const unsigned mask, const __half2 var, const unsigned int delta, const int width)
{
    return __ppukernel_shfl_up_sync_2f16(mask, var, delta, width);
}
__HGGC_FP16_DECL__ __half2 __shfl_down_sync(const unsigned mask, const __half2 var, const unsigned int delta, const int width)
{
    return __ppukernel_shfl_down_sync_2f16(mask, var, delta, width);
}
__HGGC_FP16_DECL__ __half2 __shfl_xor_sync(const unsigned mask, const __half2 var, const int delta, const int width)
{
    return __ppukernel_shfl_xor_sync_2f16(mask, var, delta, width);
}

__HGGC_FP16_DECL__ __half __shfl(const __half var, const int delta, const int width)
{
    return __shfl_sync(0xffffffffU, var, delta, width);
}
__HGGC_FP16_DECL__ __half __shfl_up(const __half var, const unsigned int delta, const int width)
{
    return __shfl_up_sync(0xffffffffU, var, delta, width);
}
__HGGC_FP16_DECL__ __half __shfl_down(const __half var, const unsigned int delta, const int width)
{
    return __shfl_down_sync(0xffffffffU, var, delta, width);
}
__HGGC_FP16_DECL__ __half __shfl_xor(const __half var, const int delta, const int width)
{
    return __shfl_xor_sync(0xffffffffU, var, delta, width);
}

__HGGC_FP16_DECL__ __half __shfl_sync(const unsigned mask, const __half var, const int delta, const int width)
{
    return __ppukernel_shfl_sync_f16(mask, var, delta, width);
}
__HGGC_FP16_DECL__ __half __shfl_up_sync(const unsigned mask, const __half var, const unsigned int delta, const int width)
{
    return __ppukernel_shfl_up_sync_f16(mask, var, delta, width);
}
__HGGC_FP16_DECL__ __half __shfl_down_sync(const unsigned mask, const __half var, const unsigned int delta, const int width)
{
    return __ppukernel_shfl_down_sync_f16(mask, var, delta, width);
}
__HGGC_FP16_DECL__ __half __shfl_xor_sync(const unsigned mask, const __half var, const int delta, const int width)
{
    return __ppukernel_shfl_xor_sync_f16(mask, var, delta, width);
}
#endif /* __HGGCCC__ */

#if defined(__cplusplus) && defined (__HGGCCC__)

__HGGC_FP16_DECL__ __half2 __ld_smem(const  __half2 *const ptr)
{
    __half2 loaded;
    loaded = __ppukernel_ld_smem_2f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half __ld_smem(const __half *const ptr)
{
    __half loaded;
    loaded = __ppukernel_ld_smem_f16(ptr);
    return loaded;
}

__HGGC_FP16_DECL__ __half2 __ldg(const  __half2 *const ptr)
{
    __half2 loaded;
    loaded = __ppukernel_ldg_2f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half __ldg(const __half *const ptr)
{
    __half loaded;
    loaded = __ppukernel_ldg_f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half2 __ldcg(const  __half2 *const ptr)
{
    __half2 loaded;
    loaded = __ppukernel_ldcg_2f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half __ldcg(const __half *const ptr)
{
    __half loaded;
    loaded = __ppukernel_ldcg_f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half2 __ldca(const  __half2 *const ptr)
{
    __half2 loaded;
    loaded = __ppukernel_ldca_2f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half __ldca(const __half *const ptr)
{
    __half loaded;
    loaded = __ppukernel_ldca_f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half2 __ldcs(const  __half2 *const ptr)
{
    __half2 loaded;
    loaded = __ppukernel_ldcs_2f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half __ldcs(const __half *const ptr)
{
    __half loaded;
    loaded = __ppukernel_ldcs_f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half2 __ldlu(const  __half2 *const ptr)
{
    __half2 loaded;
    loaded = __ppukernel_ldlu_2f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half __ldlu(const __half *const ptr)
{
    __half loaded;
    loaded = __ppukernel_ldlu_f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half2 __ldcv(const  __half2 *const ptr)
{
    __half2 loaded;
    loaded = __ppukernel_ldcv_2f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ __half __ldcv(const __half *const ptr)
{
    __half loaded;
    loaded = __ppukernel_ldcv_f16(ptr);
    return loaded;
}
__HGGC_FP16_DECL__ void __stwb(__half2 *const ptr, const __half2 value)
{
    return __ppukernel_stwb_2f16(ptr, value);
}
__HGGC_FP16_DECL__ void __stwb(__half *const ptr, const __half value)
{
    return __ppukernel_stwb_f16(ptr, value);
}
__HGGC_FP16_DECL__ void __stcg(__half2 *const ptr, const __half2 value)
{
    return __ppukernel_stcg_2f16(ptr, value);
}
__HGGC_FP16_DECL__ void __stcg(__half *const ptr, const __half value)
{
    return __ppukernel_stcg_f16(ptr, value);
}
__HGGC_FP16_DECL__ void __stcs(__half2 *const ptr, const __half2 value)
{
    return __ppukernel_stcs_2f16(ptr, value);
}
__HGGC_FP16_DECL__ void __stcs(__half *const ptr, const __half value)
{
    return __ppukernel_stcs_f16(ptr, value);
}
__HGGC_FP16_DECL__ void __stwt(__half2 *const ptr, const __half2 value)
{
    return __ppukernel_stwt_2f16(ptr, value);
}
__HGGC_FP16_DECL__ void __stwt(__half *const ptr, const __half value)
{
    return __ppukernel_stwt_f16(ptr, value);
}
#endif /* defined(__cplusplus) && defined (__HGGCCC__) */
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hadd2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_add_2f16(a, b);
#else
    __half2 val;
    val.x = __hadd(a.x, b.x);
    val.y = __hadd(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hsub2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_sub_2f16(a, b);
#else
    __half2 val;
    val.x = __hsub(a.x, b.x);
    val.y = __hsub(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmul2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_mul_2f16(a, b);
#else
    __half2 val;
    val.x = __hmul(a.x, b.x);
    val.y = __hmul(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hadd2_sat(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_add_sat_2f16(a, b);
#else
    __half2 val;
    val.x = __hadd_sat(a.x, b.x);
    val.y = __hadd_sat(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hsub2_sat(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_sub_sat_2f16(a, b);
#else
    __half2 val;
    val.x = __hsub_sat(a.x, b.x);
    val.y = __hsub_sat(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmul2_sat(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_mul_sat_2f16(a, b);
#else
    __half2 val;
    val.x = __hmul_sat(a.x, b.x);
    val.y = __hmul_sat(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hadd2_rn(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_add_2f16(a, b);
#else
    __half2 val;
    val.x = __hadd_rn(a.x, b.x);
    val.y = __hadd_rn(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hsub2_rn(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_sub_2f16(a, b);
#else
    __half2 val;
    val.x = __hsub_rn(a.x, b.x);
    val.y = __hsub_rn(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmul2_rn(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_mul_2f16(a, b);
#else
    __half2 val;
    val.x = __hmul_rn(a.x, b.x);
    val.y = __hmul_rn(a.y, b.y);
    return val;
#endif
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half2 __hfma2(const __half2 a, const __half2 b, const __half2 c)
{
    return __ppumath_fma_2f16(a, b, c);
}
__HGGC_FP16_DECL__ __half2 __hfma2_sat(const __half2 a, const __half2 b, const __half2 c)
{
    return __ppumath_fma_sat_2f16(a, b, c);
}
#endif /* __HGGCCC__ */
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __h2div(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_div_2f16(a, b);
#else
    const __half lo_result = __hdiv(__low2half(a), __low2half(b));
    const __half hi_result = __hdiv(__high2half(a), __high2half(b));
    return __halves2half2(lo_result, hi_result);
#endif
}

__HGGC_HOSTDEVICE_FP16_DECL__ __half __hadd(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_add_f16(a, b);
#else
    return __float2half(__half2float(a) + __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hsub(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_sub_f16(a, b);
#else
    return __float2half(__half2float(a) - __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmul(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_mul_f16(a, b);
#else
    return __float2half(__half2float(a) * __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hadd_sat(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_add_sat_f16(a, b);
#else
    return __hmin(__hmax(__hadd(a, b), HGGCRT_ZERO_FP16), HGGCRT_ONE_FP16);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hsub_sat(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_sub_sat_f16(a, b);
#else
    return __hmin(__hmax(__hsub(a, b), HGGCRT_ZERO_FP16), HGGCRT_ONE_FP16);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmul_sat(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_mul_sat_f16(a, b);
#else
    return __hmin(__hmax(__hmul(a, b), HGGCRT_ZERO_FP16), HGGCRT_ONE_FP16);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hadd_rn(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_add_f16(a, b);
#else
    return __float2half(__half2float(a) + __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hsub_rn(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_sub_f16(a, b);
#else
    return __float2half(__half2float(a) - __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmul_rn(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_mul_f16(a, b);
#else
    return __float2half(__half2float(a) * __half2float(b));
#endif
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half __hfma(const __half a, const __half b, const __half c)
{
    return __ppumath_fma_f16(a, b, c);
}
__HGGC_FP16_DECL__ __half __hfma_sat(const __half a, const __half b, const __half c)
{
    return __ppumath_fma_sat_f16(a, b, c);
}
#endif /* __HGGCCC__ */
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hdiv(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_div_f16(a, b);
#else
    return __float2half(__half2float(a) / __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hisnan2(const __half2 a)
{
    __half2 r;
#if defined(__HGGC_ARCH__)
    r = __ppumath_isnan_2f16(a);
#else
    __half2_raw val;
    val.x = __hisnan(a.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hisnan(a.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    r = __half2(val);
#endif
    return r;
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hisnan(const __half a)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_isnan_f16(a);
#else
    const unsigned short raw_val = static_cast<__half_raw>(a).x;
    return ((raw_val & (unsigned short)0x7FFFU) > (unsigned short)0x7C00U);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hneg2(const __half2 a)
{
    __half2 r;
#if defined(__HGGC_ARCH__)
    r = __ppumath_neg_2f16(a);
#else
    r.x = __hneg(a.x);
    r.y = __hneg(a.y);
#endif
    return r;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hneg(const __half a)
{
#if defined(__HGGC_ARCH__)
    __half r;
    r = __ppumath_neg_f16(a);
    return r;
#else
    return __float2half(-__half2float(a));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __habs2(const __half2 a)
{
    __half2 r;
#if defined(__HGGC_ARCH__)
    r = __ppumath_abs_2f16(a);
#else
    r.x = __habs(a.x);
    r.y = __habs(a.y);
#endif
    return r;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __habs(const __half a)
{
#if defined(__HGGC_ARCH__)
    __half r;
    r = __ppumath_abs_f16(a);
    return r;
#else
    __half_raw magnitude = static_cast<__half_raw>(a);
    magnitude.x &= (unsigned short)0x7FFFU;
    const bool is_nan = (magnitude.x > (unsigned short)0x7C00U);
    magnitude.x = is_nan ? (unsigned short)0x7FFFU : magnitude.x;
    return static_cast<__half>(magnitude);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __heq2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_eq_2f16(a, b);
#else
    __half2_raw val;
    val.x = __heq(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __heq(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif

}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hne2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ne_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hne(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hne(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hle2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_le_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hle(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hle(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hge2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ge_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hge(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hge(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hlt2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_lt_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hlt(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hlt(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hgt2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_gt_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hgt(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hgt(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hequ2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_equ_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hequ(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hequ(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hneu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_neu_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hneu(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hneu(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hleu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_leu_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hleu(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hleu(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hgeu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_geu_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hgeu(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hgeu(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hltu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ltu_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hltu(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hltu(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hgtu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_gtu_2f16(a, b);
#else
    __half2_raw val;
    val.x = __hgtu(a.x, b.x) ? (unsigned short)0x3C00U : (unsigned short)0U;
    val.y = __hgtu(a.y, b.y) ? (unsigned short)0x3C00U : (unsigned short)0U;
    return __half2(val);
#endif
}
#define __COMPARISON_OP_HALF2_MACRO_MASK(name) /* do */ {\
   unsigned val; \
   asm( "{ " __HGGC_FP16_STRINGIFY(name) ".u32.f16x2 %0,%1,%2;\n}" \
        :"=r"(__FP162_AS_UI(val)) : "r"(__FP162_AS_CUI(a)),"r"(__FP162_AS_CUI(b))); \
   return val; \
} /* while(0) */
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __heq2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.eq)
#else
    const unsigned short px = __heq(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __heq(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hne2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.ne)
#else
    const unsigned short px = __hne(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hne(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hle2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.le)
#else
    const unsigned short px = __hle(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hle(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hge2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.ge)
#else
    const unsigned short px = __hge(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hge(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hlt2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.lt)
#else
    const unsigned short px = __hlt(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hlt(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hgt2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.gt)
#else
    const unsigned short px = __hgt(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hgt(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hequ2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.equ)
#else
    const unsigned short px = __hequ(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hequ(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hneu2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.neu)
#else
    const unsigned short px = __hneu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hneu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hleu2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.leu)
#else
    const unsigned short px = __hleu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hleu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hgeu2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.geu)
#else
    const unsigned short px = __hgeu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hgeu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hltu2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.ltu)
#else
    const unsigned short px = __hltu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hltu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __hgtu2_mask(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    __COMPARISON_OP_HALF2_MACRO_MASK(ppu.cmp.gtu)
#else
    const unsigned short px = __hgtu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hgtu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur;
#endif
}
#undef __COMPARISON_OP_HALF2_MACRO_MASK

__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbeq2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_beq_2f16(a, b);
#else
    return __heq(a.x, b.x) && __heq(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbne2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bne_2f16(a, b);
#else
    return __hne(a.x, b.x) && __hne(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hble2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ble_2f16(a, b);
#else
    return __hle(a.x, b.x) && __hle(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbge2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bge_2f16(a, b);
#else
    return __hge(a.x, b.x) && __hge(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hblt2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_blt_2f16(a, b);
#else
    return __hlt(a.x, b.x) && __hlt(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbgt2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bgt_2f16(a, b);
#else
    return __hgt(a.x, b.x) && __hgt(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbequ2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bequ_2f16(a, b);
#else
    return __hequ(a.x, b.x) && __hequ(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbneu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bneu_2f16(a, b);
#else
    return __hneu(a.x, b.x) && __hneu(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbleu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bleu_2f16(a, b);
#else
    return __hleu(a.x, b.x) && __hleu(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbgeu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bgeu_2f16(a, b);
#else
    return __hgeu(a.x, b.x) && __hgeu(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbltu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bltu_2f16(a, b);
#else
    return __hltu(a.x, b.x) && __hltu(a.y, b.y);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbgtu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bgtu_2f16(a, b);
#else
    return __hgtu(a.x, b.x) && __hgtu(a.y, b.y);
#endif
}

__HGGC_HOSTDEVICE_FP16_DECL__ bool __heq(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_eq_f16(a, b);
#else
    return (__half2float(a) == __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hne(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ne_f16(a, b);
#else
    return (__half2float(a) != __half2float(b)) && (!__hisnan(a)) && (!__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hle(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_le_f16(a, b);
#else
    return (__half2float(a) <= __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hge(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ge_f16(a, b);
#else
    return (__half2float(a) >= __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hlt(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_lt_f16(a, b);
#else
    return (__half2float(a) < __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hgt(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_gt_f16(a, b);
#else
    return (__half2float(a) > __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hequ(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_equ_f16(a, b);
#else
    return (__half2float(a) == __half2float(b)) || __hisnan(a) || __hisnan(b);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hneu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_neu_f16(a, b);
#else
    return (__half2float(a) != __half2float(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hleu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_leu_f16(a, b);
#else
    return (__half2float(a) <= __half2float(b)) || __hisnan(a) || __hisnan(b);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hgeu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_geu_f16(a, b);
#else
    return (__half2float(a) >= __half2float(b)) || __hisnan(a) || __hisnan(b);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hltu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ltu_f16(a, b);
#else
    return (__half2float(a) < __half2float(b)) || __hisnan(a) || __hisnan(b);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hgtu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_gtu_f16(a, b);
#else
    return (__half2float(a) > __half2float(b)) || __hisnan(a) || __hisnan(b);
#endif
}

#if !defined(__LIBPPUDEVICE_INTERNAL__) && defined (__HGGCCC__)
static __device__ __forceinline__ float __float_simpl_sinf(float a);
static __device__ __forceinline__ float __float_simpl_cosf(float a);
__HGGC_FP16_DECL__ __half2 __uint_as_half2(const unsigned int i)
{
    __half2 h;
    __FP162_AS_UI(h) = i;
    return h;
}
#define __SPEC_CASE2_C(i,r, spc, ulp) \
   {\
        unsigned p = (i == spc);\
        r = __hadd2(__hmul2(__uint_as_half2(p), __uint_as_half2(ulp)), r);\
   }
#define __SPEC_CASE_C(i,r, spc, ulp) \
   {\
        unsigned short p = (i == spc);\
        r = __hadd(__hmul(__ushort_as_half(p), __ushort_as_half(ulp)), r);\
   }
__HGGC_FP16_DECL__ __half hsin(const __half a) {
    const float sin_val = __float_simpl_sinf(__half2float(a));
    __half result = __float2half_rn(sin_val);
    unsigned short half_bits = __FP16_AS_US(result);
    const unsigned short sign_mask = half_bits & 0x8000U;
    const unsigned short abs_input = __FP16_AS_CUS(__habs(a));
    result = __habs(result);
    __SPEC_CASE_C(abs_input, result, 0X32B3U, 0x0800U)
    __SPEC_CASE_C(abs_input, result, 0X5CB0U, 0x9000U)
    half_bits = __FP16_AS_US(result) | sign_mask;
    return __ushort_as_half(half_bits);
}
__HGGC_FP16_DECL__ __half2 h2sin(const __half2 a) {
    const float sin_lo = __float_simpl_sinf(__half2float(a.x));
    const float sin_hi = __float_simpl_sinf(__half2float(a.y));
    __half2 result = __floats2half2_rn(sin_lo, sin_hi);

    unsigned int pair_bits = __FP162_AS_CUI(result);
    const unsigned sign_bits = pair_bits & 0x80008000U;

    result = __habs2(result);
    const unsigned abs_input = __FP162_AS_UI(__habs2(a));
    __SPEC_CASE2_C(abs_input, result, 0X32B332B3U, 0x08000800U)
    __SPEC_CASE2_C(abs_input, result, 0X5CB05CB0U, 0x90009000U)
    pair_bits = __FP162_AS_UI(result) | sign_bits;
    return __uint_as_half2(pair_bits);
}
__HGGC_FP16_DECL__ __half hcos(const __half a) {
    const float cos_val = __float_simpl_cosf(__half2float(a));
    __half result = __float2half_rn(cos_val);
    const unsigned short abs_input = __FP16_AS_CUS(__habs(a));
    __SPEC_CASE_C(abs_input, result, 0X2B7CU, 0x1000U)
    return result;
}
__HGGC_FP16_DECL__ __half2 h2cos(const __half2 a) {
    const float cos_lo = __float_simpl_cosf(__half2float(a.x));
    const float cos_hi = __float_simpl_cosf(__half2float(a.y));
    __half2 result = __floats2half2_rn(cos_lo, cos_hi);
    const unsigned abs_input = __FP162_AS_CUI(__habs2(a));
    __SPEC_CASE2_C(abs_input, result, 0X2B7C2B7CU, 0x10001000U)
    return result;
}
static __device__ __forceinline__ float __internal_trig_reduction_kernel(const float a, unsigned int *const quadrant)
{
    const float two_over_pi = 0.636619772F;
    const float rounding_bias = 12582912.0F;
    const float biased_sum = __fmaf_rn(a, two_over_pi, rounding_bias);
    *quadrant = __float_as_uint(biased_sum);
    const float quad_float = __fsub_rn(biased_sum, rounding_bias);
    float residual = __fmaf_rn(quad_float, -1.5707962512969971e+000F, a);
    residual = __fmaf_rn(quad_float, -7.5497894158615964e-008F, residual);
    return residual;
}
static __device__ __forceinline__ float __internal_sin_cos_kernel(const float x, const unsigned int i)
{
    const float x_sq = x * x;
    float approx;

    if ((i & 1U) != 0U) {
        float acc = __fmaf_rn(2.44331571e-5F, x_sq, -1.38873163e-3F);
        acc = __fmaf_rn(acc, x_sq, 4.16666457e-2F);
        acc = __fmaf_rn(acc, x_sq, -5.00000000e-1F);
        approx = __fmaf_rn(acc, x_sq, 1.0F);
    } else {
        float acc = __fmaf_rn(-1.95152959e-4F, x_sq, 8.33216087e-3F);
        acc = __fmaf_rn(acc, x_sq, -1.66666546e-1F);
        approx = __fmaf_rn(acc, x_sq * x, x);
    }

    const bool negate = ((i & 2U) != 0U);
    return negate ? -approx : approx;
}
static __device__ __forceinline__ float __float_simpl_sinf(float a)
{
    unsigned int q_idx;
    float arg = __internal_trig_reduction_kernel(a, &q_idx);
    return __internal_sin_cos_kernel(arg, q_idx);
}
static __device__ __forceinline__ float __float_simpl_cosf(float a)
{
    unsigned int q_idx;
    float arg = __internal_trig_reduction_kernel(a, &q_idx);
    return __internal_sin_cos_kernel(arg, (q_idx & 0x3U) + 1U);
}
#endif //!defined(__LIBPPUDEVICE_INTERNAL__) && defined (__HGGCCC__)
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half hexp(const __half a) {
    return __ppumath_exp_f16(a);
}
__HGGC_FP16_DECL__ __half htanh(const __half a) {
    float f = __half2float(a);
    f = __ppumath_tanh_f32(f);
    __half h = __float2half_rn(f);
    return h;
}
__HGGC_FP16_DECL__ __half2 h2tanh(const __half2 a) {
    float2 f = __half22float2(a);
    f.x = __ppumath_tanh_f32(f.x);
    f.y = __ppumath_tanh_f32(f.y);
    __half2 h = __float22half2_rn(f);
    return h;
}

__HGGC_FP16_DECL__ __half htanh_approx(const __half a) {
    __half r;
    __half_raw hr = (__half_raw)a;
    asm("ppu.tanh.approx.f16 %0, %0;" : "+h"(hr.x));
    r = (__half)hr;
    return r;
}
__HGGC_FP16_DECL__ __half2 h2tanh_approx(const __half2 a) {
    __half2 res;
    asm("ppu.tanh.approx.f16x2 %0, %1;" : "=r"(__FP162_AS_UI(res)) : "r"(__FP162_AS_CUI(a)));
    return res;
}
__HGGC_FP16_DECL__ __half2 h2exp(const __half2 a) {
    return __ppumath_exp_2f16(a);
}
__HGGC_FP16_DECL__ __half hexp2(const __half a) {
    return __ppumath_exp2_f16(a);
}
__HGGC_FP16_DECL__ __half2 h2exp2(const __half2 a) {
    return __ppumath_exp2_2f16(a);
}
__HGGC_FP16_DECL__ __half hexp10(const __half a) {
    return __ppumath_exp10_f16(a);
}
__HGGC_FP16_DECL__ __half2 h2exp10(const __half2 a) {
    return __ppumath_exp10_2f16(a);
}
__HGGC_FP16_DECL__ __half hlog2(const __half a) {
    return __ppumath_log2_f16(a);
}
__HGGC_FP16_DECL__ __half2 h2log2(const __half2 a) {
    return __ppumath_log2_2f16(a);
}
__HGGC_FP16_DECL__ __half hlog(const __half a) {
    return __ppumath_log_f16(a);
}
__HGGC_FP16_DECL__ __half2 h2log(const __half2 a) {
    return __ppumath_log_2f16(a);
}
__HGGC_FP16_DECL__ __half hlog10(const __half a) {
    return __ppumath_log10_f16(a);
}
__HGGC_FP16_DECL__ __half2 h2log10(const __half2 a) {
    return __ppumath_log10_2f16(a);
}
__HGGC_FP16_DECL__ __half2 h2rcp(const __half2 a) {
    return __ppumath_rcp_2f16(a);
}
__HGGC_FP16_DECL__ __half hrcp(const __half a) {
    return __ppumath_rcp_f16(a);
}
__HGGC_FP16_DECL__ __half2 h2rsqrt(const __half2 a) {
    return __ppumath_rsqrt_2f16(a);
}
__HGGC_FP16_DECL__ __half hrsqrt(const __half a) {
    return __ppumath_rsqrt_f16(a);
}
__HGGC_FP16_DECL__ __half2 h2sqrt(const __half2 a) {
    return __ppumath_sqrt_2f16(a);
}
__HGGC_FP16_DECL__ __half hsqrt(const __half a) {
    return __ppumath_sqrt_f16(a);
}
#endif /* __HGGCCC__ */
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half2 __hcmadd(const __half2 a, const __half2 b, const __half2 c)
{
    const __half neg_ai = __hneg(a.y);
    __half real_acc = __hfma(a.x, b.x, c.x);
    __half imag_acc  = __hfma(a.x, b.y, c.y);
    real_acc = __hfma(neg_ai, b.y, real_acc);
    imag_acc  = __hfma(a.y, b.x, imag_acc);
    return make_half2(real_acc, imag_acc);
}
__HGGC_FP16_DECL__  __half2 atomicAdd(__half2 *const address, const __half2 val) {
    __half2 r;
    r = __UI_AS_H2(__ppukernel_atomicAdd_2f16(__PH2_AS_PUI(address), __H2_AS_UI(val)));
   return r;
}

__HGGC_FP16_DECL__  __half atomicAdd(__half *const address, const __half val) {
    __half r;
    r = __US_AS_H(__ppukernel_atomicAdd_f16(__PH_AS_PUS(address), __H_AS_US(val)));
   return r;
}
#include "hgrt/hggc_fp16_extend.h"
#endif /* __HGGCCC__*/ 

#undef __HGGC_FP16_DECL__
#endif /* defined(__cplusplus) */

#undef __HGGC_HOSTDEVICE_FP16_DECL__
#undef __HGGC_FP16_DECL__
#undef __FP16_AS_US
#undef __FP16_AS_CUS
#undef __FP162_AS_UI
#undef __FP162_AS_CUI
#undef __HGGC_FP16_CONSTEXPR__

#if defined(__CPP_VERSION_AT_LEAST_11_FP16)
#undef __CPP_VERSION_AT_LEAST_11_FP16
#endif /* defined(__CPP_VERSION_AT_LEAST_11_FP16) */

#endif /* end of include guard: __HGGC_FP16_HPP__ */
