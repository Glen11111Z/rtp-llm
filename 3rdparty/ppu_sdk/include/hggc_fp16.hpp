/*
* hggc_fp16.hpp
*/

#if !defined(__HGGC_FP16_HPP__)
#define __HGGC_FP16_HPP__

#if !defined(__HGGC_FP16_H__)
#error "Do not include this file directly. Instead, include hggc_fp16.h."
#endif

#if defined(__HGGCCC__)
#include "hgrt/details/hggc_fp16_libdevice_declares.h"
#endif /* defined(__HGGCCC__) */

#define __HALF2_TO_UI(var) *(reinterpret_cast<unsigned int *>(&(var)))
#define __HALF2_TO_CUI(var) *(reinterpret_cast<const unsigned int *>(&(var)))
#define __HALF_TO_US(var) *(reinterpret_cast<unsigned short *>(&(var)))
#define __HALF_TO_CUS(var) *(reinterpret_cast<const unsigned short *>(&(var)))

/* All other definitions in this file are only visible to C++ compilers */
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
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator __half_raw() const { __half_raw ret; ret.x = __x; return ret; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator __half_raw() const volatile { __half_raw ret; ret.x = __x; return ret; }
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
    char value;
    if (((char)-1) < (char)0)
    {
        value = static_cast<char>(__half2char_rz(*this));
    }
    else
    {
        value = static_cast<char>(__half2uchar_rz(*this));
    }
    return value;
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator short() const { return __half2short_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator unsigned short() const { return __half2ushort_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator int() const { return __half2int_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator unsigned int() const { return __half2uint_rz(*this); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator long() const {
    long retval;
    if (sizeof(long) == sizeof(long long))
    {
        retval = static_cast<long>(__half2ll_rz(*this));
    }
    else
    {
        retval = static_cast<long>(__half2int_rz(*this));
    }
    return retval;
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half::operator unsigned long() const {
    unsigned long retval;
    if (sizeof(unsigned long) == sizeof(unsigned long long))
    {
        retval = static_cast<unsigned long>(__half2ull_rz(*this));
    }
    else
    {
        retval = static_cast<unsigned long>(__half2uint_rz(*this));
    }
    return retval;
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
/* Some basic arithmetic operations expected of a builtin */
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator+(const __half &lh, const __half &rh) { return __hadd(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator-(const __half &lh, const __half &rh) { return __hsub(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator*(const __half &lh, const __half &rh) { return __hmul(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half operator/(const __half &lh, const __half &rh) { return __hdiv(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator+=(__half &lh, const __half &rh) { lh = __hadd(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator-=(__half &lh, const __half &rh) { lh = __hsub(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator*=(__half &lh, const __half &rh) { lh = __hmul(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator/=(__half &lh, const __half &rh) { lh = __hdiv(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator++(__half &h)      { __half_raw one; one.x = 0x3C00U; h += one; return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half &operator--(__half &h)      { __half_raw one; one.x = 0x3C00U; h -= one; return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half  operator++(__half &h, const int ignored)
{
    // ignored on purpose. Parameter only needed to distinguish the function declaration from other types of operators.
    static_cast<void>(ignored);

    const __half ret = h;
    __half_raw one;
    one.x = 0x3C00U;
    h += one;
    return ret;
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half  operator--(__half &h, const int ignored)
{
    // ignored on purpose. Parameter only needed to distinguish the function declaration from other types of operators.
    static_cast<void>(ignored);

    const __half ret = h;
    __half_raw one;
    one.x = 0x3C00U;
    h -= one;
    return ret;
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
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::__half2(const __half2 &&src) { __HALF2_TO_UI(*this) = std::move(__HALF2_TO_CUI(src)); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2 &__half2::operator=(const __half2 &&src) { __HALF2_TO_UI(*this) = std::move(__HALF2_TO_CUI(src)); return *this; }    
#else
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::__half2() {}
#endif /* defined(__CPP_VERSION_AT_LEAST_11_FP16) */
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::__half2(const __half2 &src) { __HALF2_TO_UI(*this) = __HALF2_TO_CUI(src); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2 &__half2::operator=(const __half2 &src) { __HALF2_TO_UI(*this) = __HALF2_TO_CUI(src); return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::__half2(const __half2_raw &h2r ) { __HALF2_TO_UI(*this) = __HALF2_TO_CUI(h2r); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2 &__half2::operator=(const __half2_raw &h2r) { __HALF2_TO_UI(*this) = __HALF2_TO_CUI(h2r); return *this; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_INLINE__ __half2::operator __half2_raw() const { __half2_raw ret; ret.x = 0U; ret.y = 0U; __HALF2_TO_UI(ret) = __HALF2_TO_CUI(*this); return ret; }
#if !defined(__HGGC_NO_HALF2_OPERATORS__)
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator+(const __half2 &lh, const __half2 &rh) { return __hadd2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator-(const __half2 &lh, const __half2 &rh) { return __hsub2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator*(const __half2 &lh, const __half2 &rh) { return __hmul2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 operator/(const __half2 &lh, const __half2 &rh) { return __h2div(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator+=(__half2 &lh, const __half2 &rh) { lh = __hadd2(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator-=(__half2 &lh, const __half2 &rh) { lh = __hsub2(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator*=(__half2 &lh, const __half2 &rh) { lh = __hmul2(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2& operator/=(__half2 &lh, const __half2 &rh) { lh = __h2div(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 &operator++(__half2 &h)      { __half2_raw one; one.x = 0x3C00U; one.y = 0x3C00U; h = __hadd2(h, one); return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2 &operator--(__half2 &h)      { __half2_raw one; one.x = 0x3C00U; one.y = 0x3C00U; h = __hsub2(h, one); return h; }
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2  operator++(__half2 &h, const int ignored)
{
    // ignored on purpose. Parameter only needed to distinguish the function declaration from other types of operators.
    static_cast<void>(ignored);

    const __half2 ret = h;
    __half2_raw one;
    one.x = 0x3C00U;
    one.y = 0x3C00U;
    h = __hadd2(h, one);
    return ret;
}
__HGGC_HOSTDEVICE__ __HGGC_FP16_FORCEINLINE__ __half2  operator--(__half2 &h, const int ignored)
{
    // ignored on purpose. Parameter only needed to distinguish the function declaration from other types of operators.
    static_cast<void>(ignored);

    const __half2 ret = h;
    __half2_raw one;
    one.x = 0x3C00U;
    one.y = 0x3C00U;
    h = __hsub2(h, one);
    return ret;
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

/* Restore -Weffc++ warnings from here on */
#if defined(__GNUC__)
#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6)
#pragma GCC diagnostic pop
#endif /* __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6) */
#endif /* defined(__GNUC__) */

#undef __HGGC_HOSTDEVICE__
#undef __HGGC_ALIGN__

#if !defined(__HGGCCC_RTC__) && !defined(__LIBPPUDEVICE_INTERNAL__) /* no host functions in HGRTC mode */
static inline unsigned short __internal_float2half(const float f, unsigned int &sign, unsigned int &remainder)
{
    unsigned int x;
    unsigned int u;
    unsigned int result;
#if defined(__HGGCCC__)
    (void)memcpy(&x, &f, sizeof(f));
#else
    (void)std::memcpy(&x, &f, sizeof(f));
#endif
    u = (x & 0x7fffffffU);
    sign = ((x >> 16U) & 0x8000U);
    // NaN/+Inf/-Inf
    if (u >= 0x7f800000U) {
        remainder = 0U;
        result = ((u == 0x7f800000U) ? (sign | 0x7c00U) : 0x7fffU);
    } else if (u > 0x477fefffU) { // Overflows
        remainder = 0x80000000U;
        result = (sign | 0x7bffU);
    } else if (u >= 0x38800000U) { // Normal numbers
        remainder = u << 19U;
        u -= 0x38000000U;
        result = (sign | (u >> 13U));
    } else if (u < 0x33000001U) { // +0/-0
        remainder = u;
        result = sign;
    } else { // Denormal numbers
        const unsigned int exponent = u >> 23U;
        const unsigned int shift = 0x7eU - exponent;
        unsigned int mantissa = (u & 0x7fffffU);
        mantissa |= 0x800000U;
        remainder = mantissa << (32U - shift);
        result = (sign | (mantissa >> shift));
        result &= 0x0000FFFFU;
    }
    return static_cast<unsigned short>(result);
}
#endif  /* !defined(__HGGCCC_RTC__) && !defined(__LIBPPUDEVICE_INTERNAL__) */

__HGGC_HOSTDEVICE_FP16_DECL__ __half __double2half(const double a)
{
#if defined(__HGGC_ARCH__)
    __half val;
    val = __ppukernel_double2half_f16(a);
    return val;
#else
    __half result;
    // Perform rounding to 11 bits of precision, convert value
    // to float and call existing float to half conversion.
    // By pre-rounding to 11 bits we avoid additional rounding
    // in float to half conversion.
    unsigned long long int absa;
    unsigned long long int ua;
    #if defined(__HGGCCC__)
        (void)memcpy(&ua, &a, sizeof(a));
    #else
        (void)std::memcpy(&ua, &a, sizeof(a));
    #endif
    absa = (ua & 0x7fffffffffffffffULL);
    if ((absa >= 0x40f0000000000000ULL) || (absa <= 0x3e60000000000000ULL))
    {
        // |a| >= 2^16 or NaN or |a| <= 2^(-25)
        // double-rounding is not a problem
        result = __float2half(static_cast<float>(a));
    }
    else
    {
        // here 2^(-25) < |a| < 2^16
        // prepare shifter value such that a + shifter
        // done in double precision performs round-to-nearest-even
        // and (a + shifter) - shifter results in a rounded to
        // 11 bits of precision. Shifter needs to have exponent of
        // a plus 53 - 11 = 42 and a leading bit in mantissa to guard
        // against negative values.
        // So need to have |a| capped to avoid overflow in exponent.
        // For inputs that are smaller than half precision minnorm
        // we prepare fixed shifter exponent.
        unsigned long long shifterBits;
        if (absa >= 0x3f10000000000000ULL)
        {   // Here if |a| >= 2^(-14)
            // add 42 to exponent bits
            shifterBits  = (ua & 0x7ff0000000000000ULL) + 0x02A0000000000000ULL;
        }
        else
        {   // 2^(-25) < |a| < 2^(-14), potentially results in denormal
            // set exponent bits to 42 - 14 + bias
            shifterBits = 0x41B0000000000000ULL;
        }
        // set leading mantissa bit to protect against negative inputs
        shifterBits |= 0x0008000000000000ULL;
        double shifter;
        #if defined(__HGGCCC__)
            (void)memcpy(&shifter, &shifterBits, sizeof(shifterBits));
        #else
            (void)std::memcpy(&shifter, &shifterBits, sizeof(shifterBits));
        #endif
        double aShiftRound = a + shifter;

        // Prevent the compiler from optimizing away a + shifter - shifter
        // by doing intermediate memcopy and harmless bitwize operation
        unsigned long long int aShiftRoundBits;
        #if defined(__HGGCCC__)
            (void)memcpy(&aShiftRoundBits, &aShiftRound, sizeof(aShiftRound));
        #else
            (void)std::memcpy(&aShiftRoundBits, &aShiftRound, sizeof(aShiftRound));
        #endif

        // the value is positive, so this operation doesn't change anything
        aShiftRoundBits &= 0x7fffffffffffffffULL;

        #if defined(__HGGCCC__)
            (void)memcpy(&aShiftRound, &aShiftRoundBits, sizeof(aShiftRound));
        #else
            (void)std::memcpy(&aShiftRound, &aShiftRoundBits, sizeof(aShiftRound));
        #endif

        result = __float2half(static_cast<float>(aShiftRound - shifter));
    }

    return result;
#endif
}

__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_f16(a);
#else
    __half_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2half(a, sign, remainder);
    if ((remainder > 0x80000000U) || ((remainder == 0x80000000U) && ((r.x & 0x1U) != 0U))) {
        r.x++;
    }
    val = r;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_rn(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_rn_f16(a);
#else
    __half_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2half(a, sign, remainder);
    if ((remainder > 0x80000000U) || ((remainder == 0x80000000U) && ((r.x & 0x1U) != 0U))) {
        r.x++;
    }
    val = r;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_rz(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_rz_f16(a);
#else
    __half_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2half(a, sign, remainder);
    val = r;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_rd(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_rd_f16(a);
#else
    __half_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2half(a, sign, remainder);
    if ((remainder != 0U) && (sign != 0U)) {
        r.x++;
    }
    val = r;
#endif
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __float2half_ru(const float a)
{
    __half val;
#if defined(__HGGC_ARCH__)
    val = __ppukernel_float2half_ru_f16(a);
#else
    __half_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2half(a, sign, remainder);
    if ((remainder != 0U) && (sign == 0U)) {
        r.x++;
    }
    val = r;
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

#if !defined(__HGGCCC_RTC__) && !defined(__LIBPPUDEVICE_INTERNAL__)  /* no host functions in HGRTC mode */
static inline float __internal_half2float(const unsigned short h)
{
    unsigned int sign = ((static_cast<unsigned int>(h) >> 15U) & 1U);
    unsigned int exponent = ((static_cast<unsigned int>(h) >> 10U) & 0x1fU);
    unsigned int mantissa = ((static_cast<unsigned int>(h) & 0x3ffU) << 13U);
    float f;
    if (exponent == 0x1fU) { /* NaN or Inf */
        /* discard sign of a NaN */
        sign = ((mantissa != 0U) ? (sign >> 1U) : sign);
        mantissa = ((mantissa != 0U) ? 0x7fffffU : 0U);
        exponent = 0xffU;
    } else if (exponent == 0U) { /* Denorm or Zero */
        if (mantissa != 0U) {
            unsigned int msb;
            exponent = 0x71U;
            do {
                msb = (mantissa & 0x400000U);
                mantissa <<= 1U; /* normalize */
                --exponent;
            } while (msb == 0U);
            mantissa &= 0x7fffffU; /* 1.mantissa is implicit */
        }
    } else {
        exponent += 0x70U;
    }
    const unsigned int u = ((sign << 31U) | (exponent << 23U) | mantissa);
#if defined(__HGGCCC__)
    (void)memcpy(&f, &u, sizeof(u));
#else
    (void)std::memcpy(&f, &u, sizeof(u));
#endif
    return f;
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
    signed char i;
    const float f = __half2float(h);
    const signed char max_val = (signed char)0x7fU;
    const signed char min_val = (signed char)0x80U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xF800U) {
        // NaN
        i = 0;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        // normal value, conversion is well-defined
        i = static_cast<signed char>(f);
    }
    return i;
}

__HGGC_HOSTDEVICE_FP16_DECL__ unsigned char __half2uchar_rz(const __half h)
{
    unsigned char i;
    const float f = __half2float(h);
    const unsigned char max_val = 0xffU;
    const unsigned char min_val = 0U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xF800U) {
        // NaN
        i = 0U;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        // normal value, conversion is well-defined
        i = static_cast<unsigned char>(f);
    }
    return i;
}

__HGGC_HOSTDEVICE_FP16_DECL__ short int __half2short_rz(const __half h)
{
    short int i;
#if defined(__HGGC_ARCH__)
    i = __ppukernel_half2short_rz_f16(h);
#else
    const float f = __half2float(h);
                i = static_cast<short int>(f);
    const short int max_val = (short int)0x7fffU;
    const short int min_val = (short int)0x8000U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xF800U) {
        // NaN
        i = 0;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        // normal value, do nothing
    }
#endif
    return i;
}

__HGGC_HOSTDEVICE_FP16_DECL__ unsigned short int __half2ushort_rz(const __half h)
{
    unsigned short int i;
#if defined(__HGGC_ARCH__)
    i = __ppukernel_half2ushort_rz_f16(h);
#else
    const float f = __half2float(h);
                i = static_cast<unsigned short int>(f);
    const unsigned short int max_val = 0xffffU;
    const unsigned short int min_val = 0U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xF800U) {
        // NaN
        i = 0U;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        // normal value, do nothing
    }
#endif
    return i;
}

__HGGC_HOSTDEVICE_FP16_DECL__ int __half2int_rz(const __half h)
{
    int i;
#if defined(__HGGC_ARCH__)
    i = __ppukernel_half2int_rz_f16(h);
#else
    const float f = __half2float(h);
                i = static_cast<int>(f);
    const int max_val = (int)0x7fffffffU;
    const int min_val = (int)0x80000000U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xF800U) {
        // NaN
        i = 0;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        // normal value, do nothing
    }
#endif
    return i;
}

__HGGC_HOSTDEVICE_FP16_DECL__ unsigned int __half2uint_rz(const __half h)
{
    unsigned int i;
#if defined(__HGGC_ARCH__)
    i = __ppukernel_half2uint_rz_f16(h);
#else
    const float f = __half2float(h);
                i = static_cast<unsigned int>(f);
    const unsigned int max_val = 0xffffffffU;
    const unsigned int min_val = 0U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xF800U) {
        // NaN
        i = 0U;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        // normal value, do nothing
    }
#endif
    return i;
}

__HGGC_HOSTDEVICE_FP16_DECL__ long long int __half2ll_rz(const __half h)
{
    long long int i;
#if defined(__HGGC_ARCH__)
    i = __ppukernel_half2ll_rz_f16(h);
#else
    const float f = __half2float(h);
                i = static_cast<long long int>(f);
    const long long int max_val = (long long int)0x7fffffffffffffffULL;
    const long long int min_val = (long long int)0x8000000000000000ULL;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xF800U) {
        // NaN
        i = min_val;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        // normal value, do nothing
    }
#endif
    return i;
}

__HGGC_HOSTDEVICE_FP16_DECL__ unsigned long long int __half2ull_rz(const __half h)
{
    unsigned long long int i;
#if defined(__HGGC_ARCH__)
    i = __ppukernel_half2ull_rz_f16(h);
#else
    const float f = __half2float(h);
                i = static_cast<unsigned long long int>(f);
    const unsigned long long int max_val = 0xffffffffffffffffULL;
    const unsigned long long int min_val = 0ULL;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__half_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xF800U) {
        // NaN
        i = 0x8000000000000000ULL;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        // normal value, do nothing
    }
#endif
    return i;
}

/* vector-types compatible vector creation function (note returns __half2, not half2) */
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 make_half2(const __half x, const __half y)
{
    __half2 t; t.x = x; t.y = y; return t;
}

/* Definitions of intrinsics */
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __float22half2_rn(const float2 a)
{
    const __half2 val = __floats2half2_rn(a.x, a.y);
    return val;
}
__HGGC_HOSTDEVICE_FP16_DECL__ float2 __half22float2(const __half2 a)
{
    float hi_float;
    float lo_float;
#if defined(__HGGC_ARCH__)
	float2 ret = __ppukernel_half22float2_2f16(a);
	hi_float = ret.y;
	lo_float = ret.x;
#else
    lo_float = __internal_half2float(((__half2_raw)a).x);
    hi_float = __internal_half2float(((__half2_raw)a).y);
#endif
    return make_float2(lo_float, hi_float);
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
    // double-rounding is not a problem here: if integer
    // has more than 24 bits, it is already too large to
    // be represented in half precision, and result will
    // be infinity.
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
    // double-rounding is not a problem here: if integer
    // has more than 24 bits, it is already too large to
    // be represented in half precision, and result will
    // be infinity.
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
    // double-rounding is not a problem here: if integer
    // has more than 24 bits, it is already too large to
    // be represented in half precision, and result will
    // be infinity.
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
    // double-rounding is not a problem here: if integer
    // has more than 24 bits, it is already too large to
    // be represented in half precision, and result will
    // be infinity.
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
    __half ret;
#if defined(__HGGC_ARCH__)
    ret = __ppukernel_low2half_2f16(a);
#else
    ret = a.x;
#endif
    return ret;
}
__HGGC_HOSTDEVICE_FP16_DECL__ int __hisinf(const __half a)
{
    int retval;
#if defined(__HGGC_ARCH__)
    retval = __ppumath_isinf_f16(a);
#else
    const __half_raw araw = __half_raw(a);
    if (araw.x == 0xFC00U) {
        retval = -1;
    } else if (araw.x == 0x7C00U) {
        retval = 1;
    } else {
        retval = 0;
    }
#endif
    return retval;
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
    __half ret;
#if defined(__HGGC_ARCH__)
    ret = __ppukernel_high2half_2f16(a);
#else
    ret = a.y;
#endif
    return ret;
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

/******************************************************************************
*                             __half arithmetic                             *
******************************************************************************/
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmax(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_max_f16(a, b);
#else
    __half maxval;

    maxval = (__hge(a, b) || __hisnan(b)) ? a : b;

    if (__hisnan(maxval))
    {
        // if both inputs are NaN, return canonical NaN
        maxval = HGGCRT_NAN_FP16;
    }
    else if (__heq(a, b))
    {
        // hmax(+0.0, -0.0) = +0.0
        // unsigned compare 0x8000U > 0x0000U
        __half_raw ra = __half_raw(a);
        __half_raw rb = __half_raw(b);
        maxval = (ra.x > rb.x) ? b : a;
    }
    return maxval;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmin(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_min_f16(a, b);
#else
    __half minval;

    minval = (__hle(a, b) || __hisnan(b)) ? a : b;

    if (__hisnan(minval))
    {
        // if both inputs are NaN, return canonical NaN
        minval = HGGCRT_NAN_FP16;
    }
    else if (__heq(a, b))
    {
        // hmin(+0.0, -0.0) = -0.0
        // unsigned compare 0x8000U > 0x0000U
        __half_raw ra = __half_raw(a);
        __half_raw rb = __half_raw(b);
        minval = (ra.x > rb.x) ? a : b;
    }

    return minval;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmax_nan(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_max_nan_f16(a, b);
#else
    __half maxval;
    if (__hisnan(a) || __hisnan(b))
    {
        maxval = HGGCRT_NAN_FP16;
    }
    else
    {
        maxval = __hmax(a, b);
    }
    return maxval;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmin_nan(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_min_nan_f16(a, b);
#else
    __half minval;
    if (__hisnan(a) || __hisnan(b))
    {
        minval = HGGCRT_NAN_FP16;
    }
    else
    {
        minval = __hmin(a, b);
    }
    return minval;
#endif
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half __hfma_relu(const __half a, const __half b, const __half c)
{
    return __ppumath_fma_relu_f16(a, b, c);
}
#endif
/******************************************************************************
*                            __half2 arithmetic                             *
******************************************************************************/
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
    __half2 result = __hmax2(a, b);
    if (__hisnan(a.x) || __hisnan(b.x))
    {
        result.x = HGGCRT_NAN_FP16;
    }
    if (__hisnan(a.y) || __hisnan(b.y))
    {
        result.y = HGGCRT_NAN_FP16;
    }
    return result;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half2 __hmin2_nan(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_min_nan_2f16(a, b);
#else
    __half2 result = __hmin2(a, b);
    if (__hisnan(a.x) || __hisnan(b.x))
    {
        result.x = HGGCRT_NAN_FP16;
    }
    if (__hisnan(a.y) || __hisnan(b.y))
    {
        result.y = HGGCRT_NAN_FP16;
    }
    return result;
#endif
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half2 __hfma2_relu(const __half2 a, const __half2 b, const __half2 c)
{
    return __ppumath_fma_relu_2f16(a, b, c);
}
#endif
/******************************************************************************
*                           __half, __half2 warp shuffle                     *
******************************************************************************/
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
/******************************************************************************
*               __half and __half2 __ldg,__ldcg,__ldca,__ldcs                *
******************************************************************************/

#if defined(__cplusplus) && defined (__HGGCCC__)

__HGGC_FP16_DECL__ __half2 __ldg(const  __half2 *const ptr)
{
    __half2 ret;
    ret = __ppukernel_ldg_2f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half __ldg(const __half *const ptr)
{
    __half ret;
    ret = __ppukernel_ldg_f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half2 __ldcg(const  __half2 *const ptr)
{
    __half2 ret;
    ret = __ppukernel_ldcg_2f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half __ldcg(const __half *const ptr)
{
    __half ret;
    ret = __ppukernel_ldcg_f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half2 __ldca(const  __half2 *const ptr)
{
    __half2 ret;
    ret = __ppukernel_ldca_2f16(ptr); 
    return ret;
}
__HGGC_FP16_DECL__ __half __ldca(const __half *const ptr)
{
    __half ret;
    ret = __ppukernel_ldca_f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half2 __ldcs(const  __half2 *const ptr)
{
    __half2 ret;
    ret = __ppukernel_ldcs_2f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half __ldcs(const __half *const ptr)
{
    __half ret;
    ret = __ppukernel_ldcs_f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half2 __ldlu(const  __half2 *const ptr)
{
    __half2 ret;
    ret = __ppukernel_ldlu_2f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half __ldlu(const __half *const ptr)
{
    __half ret;
    ret = __ppukernel_ldlu_f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half2 __ldcv(const  __half2 *const ptr)
{
    __half2 ret;
    ret = __ppukernel_ldcv_2f16(ptr);
    return ret;
}
__HGGC_FP16_DECL__ __half __ldcv(const __half *const ptr)
{
    __half ret;
    ret = __ppukernel_ldcv_f16(ptr);
    return ret;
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
/******************************************************************************
*                             __half2 comparison                             *
******************************************************************************/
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
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbeq2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_beq_2f16(a, b);
#else
    const unsigned short px = __heq(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __heq(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbne2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bne_2f16(a, b);
#else
    const unsigned short px = __hne(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hne(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hble2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ble_2f16(a, b);
#else
    const unsigned short px = __hle(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hle(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbge2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bge_2f16(a, b);
#else
    const unsigned short px = __hge(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hge(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hblt2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_blt_2f16(a, b);
#else
    const unsigned short px = __hlt(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hlt(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbgt2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bgt_2f16(a, b);
#else
    const unsigned short px = __hgt(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hgt(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbequ2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bequ_2f16(a, b);
#else
    const unsigned short px = __hequ(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hequ(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbneu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bneu_2f16(a, b);
#else
    const unsigned short px = __hneu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hneu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbleu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bleu_2f16(a, b);
#else
    const unsigned short px = __hleu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hleu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbgeu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bgeu_2f16(a, b);
#else
    const unsigned short px = __hgeu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hgeu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbltu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bltu_2f16(a, b);
#else
    const unsigned short px = __hltu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hltu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hbgtu2(const __half2 a, const __half2 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_bgtu_2f16(a, b);
#else
    const unsigned short px = __hgtu(a.x, b.x) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    const unsigned short py = __hgtu(a.y, b.y) ? (unsigned short)0xFFFFU : (unsigned short)0U;
    unsigned ur = (unsigned)py;
             ur <<= (unsigned)16U;
             ur |= (unsigned)px;
    return ur == 0xFFFFFFFFU;
#endif
}
/******************************************************************************
*                             __half comparison                              *
******************************************************************************/

__HGGC_HOSTDEVICE_FP16_DECL__ bool __heq(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_eq_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa == fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hne(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ne_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa != fb) && (!__hisnan(a)) && (!__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hle(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_le_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa <= fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hge(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ge_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa >= fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hlt(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_lt_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa < fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hgt(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_gt_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa > fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hequ(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_equ_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa == fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hneu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_neu_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa != fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hleu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_leu_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa <= fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hgeu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_geu_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa >= fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hltu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_ltu_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa < fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ bool __hgtu(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_gtu_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return (fa > fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
/******************************************************************************
*                            __half2 arithmetic                             *
******************************************************************************/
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
    __half ha = __low2half(a);
    __half hb = __low2half(b);

    const __half v1 = __hdiv(ha, hb);

    ha = __high2half(a);
    hb = __high2half(b);

    const __half v2 = __hdiv(ha, hb);

    return __halves2half2(v1, v2);
#endif
}

/******************************************************************************
*                             __half arithmetic                             *
******************************************************************************/
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hadd(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_add_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return __float2half(fa + fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hsub(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_sub_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return __float2half(fa - fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmul(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_mul_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return __float2half(fa * fb);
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
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return __float2half(fa + fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hsub_rn(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_sub_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return __float2half(fa - fb);
#endif
}
__HGGC_HOSTDEVICE_FP16_DECL__ __half __hmul_rn(const __half a, const __half b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_mul_f16(a, b);
#else
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return __float2half(fa * fb);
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
    const float fa = __half2float(a);
    const float fb = __half2float(b);
    return __float2half(fa / fb);
#endif
}

/******************************************************************************
*                             __half2 functions                  *
******************************************************************************/
#if !defined(__LIBPPUDEVICE_INTERNAL__) && defined (__HGGCCC__)
static __device__ __forceinline__ float __float_simpl_sinf(float a);
static __device__ __forceinline__ float __float_simpl_cosf(float a);
__HGGC_FP16_DECL__ __half2 __uint_as_half2(const unsigned int i)
{
    __half2 h;
    __HALF2_TO_UI(h) = i;
    return h;
}
#define __SPEC_CASE2_C(i,r, spc, ulp) \
   {\
        unsigned p = (i == spc);\
        r = __uint_as_half2(p) * __uint_as_half2(ulp) + r;\
   }
#define __SPEC_CASE_C(i,r, spc, ulp) \
   {\
        unsigned short p = (i == spc);\
        r = __ushort_as_half(p) * __ushort_as_half(ulp) + r;\
   }
__HGGC_FP16_DECL__ __half hsin(const __half a) {
    const float sl = __float_simpl_sinf(__half2float(a));
    __half r = __float2half_rn(sl);
    unsigned short x = __HALF_TO_US(r);
    unsigned short t = x & 0x8000U;
    unsigned short i = __HALF_TO_CUS(__habs(a));
    r = __habs(r);
    __SPEC_CASE_C(i, r, 0X32B3U, 0x0800U)
    __SPEC_CASE_C(i, r, 0X5CB0U, 0x9000U)
    x = __HALF_TO_US(r) | t;
    r = __ushort_as_half(x);
    return r;
}
__HGGC_FP16_DECL__ __half2 h2sin(const __half2 a) {
    const float sl = __float_simpl_sinf(__half2float(a.x));
    const float sh = __float_simpl_sinf(__half2float(a.y));
    __half2 r = __floats2half2_rn(sl, sh);

    unsigned int x = __HALF2_TO_CUI(r);
    unsigned t = x & 0x80008000U;
    
    r = __habs2(r);
    unsigned i = __HALF2_TO_UI(__habs2(a));
    __SPEC_CASE2_C(i, r, 0X32B332B3U, 0x08000800U)
    __SPEC_CASE2_C(i, r, 0X5CB05CB0U, 0x90009000U)
    x = __HALF2_TO_UI(r) | t;
    r = __uint_as_half2(x);
    return r;
}
__HGGC_FP16_DECL__ __half hcos(const __half a) {
    const float cl = __float_simpl_cosf(__half2float(a));
    __half r = __float2half_rn(cl);
    unsigned short i = __HALF_TO_CUS(__habs(a));
    __SPEC_CASE_C(i, r, 0X2B7CU, 0x1000U)
    return r;
}
__HGGC_FP16_DECL__ __half2 h2cos(const __half2 a) {
    const float cl = __float_simpl_cosf(__half2float(a.x));
    const float ch = __float_simpl_cosf(__half2float(a.y));
    __half2 r = __floats2half2_rn(cl, ch);
    unsigned i = __HALF2_TO_CUI(__habs2(a));
    __SPEC_CASE2_C(i, r, 0X2B7C2B7CU, 0x10001000U)
    return r;
}
static __device__ __forceinline__ float __internal_trig_reduction_kernel(const float a, unsigned int *const quadrant)
{
    const float ar = __fmaf_rn(a, 0.636619772F, 12582912.0F);
    const unsigned q = __float_as_uint(ar);
    const float j = __fsub_rn(ar, 12582912.0F);
    float t = __fmaf_rn(j, -1.5707962512969971e+000F, a);
    t = __fmaf_rn(j, -7.5497894158615964e-008F, t);
    *quadrant = q;
    return t;
}
static __device__ __forceinline__ float __internal_sin_cos_kernel(const float x, const unsigned int i)
{
    float z;
    const float x2 = x*x;
    float a8;
    float a6;
    float a4;
    float a2;
    float a1;
    float a0;

    if ((i & 1U) != 0U) {
        // cos
        a8 =  2.44331571e-5F;
        a6 = -1.38873163e-3F;
        a4 =  4.16666457e-2F;
        a2 = -5.00000000e-1F;
        a1 = x2;
        a0 = 1.0F;
    }
    else {
        // sin
        a8 = -1.95152959e-4F;
        a6 =  8.33216087e-3F;
        a4 = -1.66666546e-1F;
        a2 = 0.0F;
        a1 = x;
        a0 = x;
    }

    z = __fmaf_rn(a8, x2, a6);
    z = __fmaf_rn(z, x2, a4);
    z = __fmaf_rn(z, x2, a2);
    z = __fmaf_rn(z, a1, a0);

    if ((i & 2U) != 0U) {
        z = -z;
    }
    return z;
}
static __device__ __forceinline__ float __float_simpl_sinf(float a)
{
    float z;
    unsigned i;
    a = __internal_trig_reduction_kernel(a, &i);
    z = __internal_sin_cos_kernel(a, i);
    return z;
}
static __device__ __forceinline__ float __float_simpl_cosf(float a)
{
    float z;
    unsigned i;
    a = __internal_trig_reduction_kernel(a, &i);
    z = __internal_sin_cos_kernel(a, (i & 0x3U) + 1U);
    return z;
}
#endif //!defined(__LIBPPUDEVICE_INTERNAL__) && defined (__HGGCCC__)
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half hexp(const __half a) {
    return __ppumath_exp_f16(a);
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
    const __half_raw hr = static_cast<__half_raw>(a);
    return ((hr.x & (unsigned short)0x7FFFU) > (unsigned short)0x7C00U);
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
    const float fa = __half2float(a);
    return __float2half(-fa);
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
    __half_raw abs_a_raw = static_cast<__half_raw>(a);
    abs_a_raw.x &= (unsigned short)0x7FFFU;
    if (abs_a_raw.x > (unsigned short)0x7C00U)
    {
        // return canonical NaN
        abs_a_raw.x = (unsigned short)0x7FFFU;
    }
    return static_cast<__half>(abs_a_raw);
#endif
}
#if defined (__HGGCCC__)
__HGGC_FP16_DECL__ __half2 __hcmadd(const __half2 a, const __half2 b, const __half2 c)
{
    // fast version of complex multiply-accumulate
    // (a.re, a.im) * (b.re, b.im) + (c.re, c.im)
    // acc.re = (c.re + a.re*b.re) - a.im*b.im
    // acc.im = (c.im + a.re*b.im) + a.im*b.re
    __half real_tmp =  __hfma(a.x, b.x, c.x);
    __half img_tmp  =  __hfma(a.x, b.y, c.y);
    real_tmp = __hfma(__hneg(a.y), b.y, real_tmp);
    img_tmp  = __hfma(a.y,         b.x, img_tmp);
    return make_half2(real_tmp, img_tmp);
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
#undef __HALF_TO_US
#undef __HALF_TO_CUS
#undef __HALF2_TO_UI
#undef __HALF2_TO_CUI
#undef __HGGC_FP16_CONSTEXPR__

#if defined(__CPP_VERSION_AT_LEAST_11_FP16)
#undef __CPP_VERSION_AT_LEAST_11_FP16
#endif /* defined(__CPP_VERSION_AT_LEAST_11_FP16) */

#endif /* end of include guard: __HGGC_FP16_HPP__ */
