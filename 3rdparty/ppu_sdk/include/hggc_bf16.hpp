/*
* hggc_bf16.hpp
*/

#if !defined(__HGGC_BF16_HPP__)
#define __HGGC_BF16_HPP__

#if !defined(__HGGC_BF16_H__)
#error "Do not include this file directly. Instead, include hggc_bf16.h."
#endif

/* Set up function decorations */
#if defined(__HGGCCC__)
#include "hgrt/details/hggc_bf16_libdevice_declares.h"
#endif /* defined(__HGGCCC__) */


/* All other definitions in this file are only visible to C++ compilers */
#if defined(__cplusplus)

#define HGGCRT_INF_BF16            __ushort_as_bfloat16((unsigned short)0x7F80U)

#define HGGCRT_NAN_BF16            __ushort_as_bfloat16((unsigned short)0x7FFFU)

#define HGGCRT_MIN_DENORM_BF16     __ushort_as_bfloat16((unsigned short)0x0001U)

#define HGGCRT_MAX_NORMAL_BF16     __ushort_as_bfloat16((unsigned short)0x7F7FU)

#define HGGCRT_NEG_ZERO_BF16       __ushort_as_bfloat16((unsigned short)0x8000U)

#define HGGCRT_ZERO_BF16           __ushort_as_bfloat16((unsigned short)0x0000U)

#define HGGCRT_ONE_BF16            __ushort_as_bfloat16((unsigned short)0x3F80U)

#define __BFLOAT162_TO_UI(var) *(reinterpret_cast<unsigned int *>(&(var)))
#define __BFLOAT162_TO_CUI(var) *(reinterpret_cast<const unsigned int *>(&(var)))
#define __BFLOAT16_TO_US(var) *(reinterpret_cast<unsigned short *>(&(var)))
#define __BFLOAT16_TO_CUS(var) *(reinterpret_cast<const unsigned short *>(&(var)))

#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
#else
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16() { }
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16 &__ppu_bfloat16::operator=(const __ppu_bfloat16_raw &hr) { __x = hr.x; return *this; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ volatile __ppu_bfloat16 &__ppu_bfloat16::operator=(const __ppu_bfloat16_raw &hr) volatile { __x = hr.x; return *this; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ volatile __ppu_bfloat16 &__ppu_bfloat16::operator=(const volatile __ppu_bfloat16_raw &hr) volatile { __x = hr.x; return *this; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator __ppu_bfloat16_raw() const { __ppu_bfloat16_raw ret; ret.x = __x; return ret; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator __ppu_bfloat16_raw() const volatile { __ppu_bfloat16_raw ret; ret.x = __x; return ret; }

#if !defined(__HGGC_NO_BFLOAT16_CONVERSIONS__)
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(const float f) { __x = __float2bfloat16(f).__x;  }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(const double f) { __x = __double2bfloat16(f).__x;  }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator float() const { return __bfloat162float(*this); }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16 &__ppu_bfloat16::operator=(const float f) { __x = __float2bfloat16(f).__x; return *this; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16 &__ppu_bfloat16::operator=(const double f) { __x = __double2bfloat16(f).__x; return *this; }

/*
 * Implicit type conversions to/from integer types were only available to nvcc compilation.
 * Introducing them for all compilers is a potentially breaking change that may affect
 * overloads resolution and will require users to update their code.
 * Define __HGGC_BF16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__ to opt-out.
 */
#if !(defined __HGGC_BF16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__)
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(short val) { __x = __short2bfloat16_rn(val).__x;  }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(unsigned short val) { __x = __ushort2bfloat16_rn(val).__x;  }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(int val) { __x = __int2bfloat16_rn(val).__x;  }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(unsigned int val) { __x = __uint2bfloat16_rn(val).__x;  }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(const long val) {
        if (sizeof(long) == sizeof(long long))
        {
            __x = __ll2bfloat16_rn(static_cast<long long>(val)).__x;
        } else {
            __x = __int2bfloat16_rn(static_cast<int>(val)).__x;
        }
    }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(const unsigned long val) {
        if (sizeof(unsigned long) == sizeof(unsigned long long))
        {
            __x = __ull2bfloat16_rn(static_cast<unsigned long long>(val)).__x;
        } else {
            __x = __uint2bfloat16_rn(static_cast<unsigned int>(val)).__x;
        }
    }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(long long val) { __x = __ll2bfloat16_rn(val).__x;  }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::__ppu_bfloat16(unsigned long long val) { __x = __ull2bfloat16_rn(val).__x; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator signed char() const { return __bfloat162char_rz(*this); }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator unsigned char() const { return __bfloat162uchar_rz(*this); }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator char() const {
        char value;
        
        if (((char)-1) < (char)0)
        {
            value = static_cast<char>(__bfloat162char_rz(*this));
        }
        else
        {
            value = static_cast<char>(__bfloat162uchar_rz(*this));
        }
        return value;
    }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator short() const { return __bfloat162short_rz(*this); }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator unsigned short() const { return __bfloat162ushort_rz(*this); }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator int() const { return __bfloat162int_rz(*this); }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator unsigned int() const { return __bfloat162uint_rz(*this); }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator long() const {
        long retval;
        
        if (sizeof(long) == sizeof(long long))
        {
            retval = static_cast<long>(__bfloat162ll_rz(*this));
        }
        else
        {
            retval = static_cast<long>(__bfloat162int_rz(*this));
        }
        return retval;
    }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator unsigned long() const {
        unsigned long retval;
        
        if (sizeof(unsigned long) == sizeof(unsigned long long))
        {
            retval = static_cast<unsigned long>(__bfloat162ull_rz(*this));
        }
        else
        {
            retval = static_cast<unsigned long>(__bfloat162uint_rz(*this));
        }
        return retval;
    }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator long long() const { return __bfloat162ll_rz(*this); }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16::operator unsigned long long() const { return __bfloat162ull_rz(*this); }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16 &__ppu_bfloat16::operator=(short val) { __x = __short2bfloat16_rn(val).__x; return *this; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16 &__ppu_bfloat16::operator=(unsigned short val) { __x = __ushort2bfloat16_rn(val).__x; return *this; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16 &__ppu_bfloat16::operator=(int val) { __x = __int2bfloat16_rn(val).__x; return *this; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16 &__ppu_bfloat16::operator=(unsigned int val) { __x = __uint2bfloat16_rn(val).__x; return *this; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16 &__ppu_bfloat16::operator=(long long val) { __x = __ll2bfloat16_rn(val).__x; return *this; }
    __HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat16 &__ppu_bfloat16::operator=(unsigned long long val) { __x = __ull2bfloat16_rn(val).__x; return *this; }
#endif /*  #if !(defined __HGGC_BF16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__) */
#endif /* !defined(__HGGC_NO_BFLOAT16_CONVERSIONS__) */

#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
#if !defined(__HGGC_NO_BFLOAT16_CONVERSIONS__)
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16::__ppu_bfloat16(const __half f)
{
    __x = __float2bfloat16(__half2float(f)).__x;
}
#endif

#if !defined(__HGGC_NO_HALF_CONVERSIONS__)
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __half::__half(const __ppu_bfloat16 f)
{
    __x = __float2half_rn(__bfloat162float(f)).__x;
}
#endif
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */

#if !defined(__HGGC_NO_BFLOAT16_OPERATORS__)
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator+(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __hadd(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator-(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __hsub(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator*(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __hmul(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator/(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __hdiv(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator+=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { lh = __hadd(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator-=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { lh = __hsub(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator*=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { lh = __hmul(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator/=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { lh = __hdiv(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator++(__ppu_bfloat16 &h)      { __ppu_bfloat16_raw one; one.x = 0x3F80U; h += one; return h; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator--(__ppu_bfloat16 &h)      { __ppu_bfloat16_raw one; one.x = 0x3F80U; h -= one; return h; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16  operator++(__ppu_bfloat16 &h, const int ignored)
{
    // ignored on purpose. Parameter only needed to distinguish the function declaration from other types of operators.
    static_cast<void>(ignored);

    const __ppu_bfloat16 ret = h;
    __ppu_bfloat16_raw one;
    one.x = 0x3F80U;
    h += one;
    return ret;
}
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16  operator--(__ppu_bfloat16 &h, const int ignored)
{
    // ignored on purpose. Parameter only needed to distinguish the function declaration from other types of operators.
    static_cast<void>(ignored);

    const __ppu_bfloat16 ret = h;
    __ppu_bfloat16_raw one;
    one.x = 0x3F80U;
    h -= one;
    return ret;
}
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator+(const __ppu_bfloat16 &h) { return h; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator-(const __ppu_bfloat16 &h) { return __hneg(h); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator==(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __heq(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator!=(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __hneu(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator> (const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __hgt(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator< (const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __hlt(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator>=(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __hge(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator<=(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh) { return __hle(lh, rh); }
#endif /* !defined(__HGGC_NO_BFLOAT16_OPERATORS__) */

#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
__HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat162::__ppu_bfloat162(__ppu_bfloat162 &&src) { __BFLOAT162_TO_UI(*this) = std::move(__BFLOAT162_TO_CUI(src)); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat162 &__ppu_bfloat162::operator=(__ppu_bfloat162 &&src) { __BFLOAT162_TO_UI(*this) = std::move(__BFLOAT162_TO_CUI(src)); return *this; }
#else
__HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat162::__ppu_bfloat162() { }
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */
__HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat162::__ppu_bfloat162(const __ppu_bfloat162 &src) { __BFLOAT162_TO_UI(*this) = __BFLOAT162_TO_CUI(src); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat162 &__ppu_bfloat162::operator=(const __ppu_bfloat162 &src) { __BFLOAT162_TO_UI(*this) = __BFLOAT162_TO_CUI(src); return *this; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat162::__ppu_bfloat162(const __ppu_bfloat162_raw &h2r ) { __BFLOAT162_TO_UI(*this) = __BFLOAT162_TO_CUI(h2r); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat162 &__ppu_bfloat162::operator=(const __ppu_bfloat162_raw &h2r) { __BFLOAT162_TO_UI(*this) = __BFLOAT162_TO_CUI(h2r); return *this; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_INLINE__ __ppu_bfloat162::operator __ppu_bfloat162_raw() const { __ppu_bfloat162_raw ret; ret.x = 0U; ret.y = 0U; __BFLOAT162_TO_UI(ret) = __BFLOAT162_TO_CUI(*this); return ret; }

#if !defined(__HGGC_NO_BFLOAT162_OPERATORS__)
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator+(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __hadd2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator-(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __hsub2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator*(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __hmul2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator/(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __h2div(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator+=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { lh = __hadd2(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator-=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { lh = __hsub2(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator*=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { lh = __hmul2(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator/=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { lh = __h2div(lh, rh); return lh; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 &operator++(__ppu_bfloat162 &h)      { __ppu_bfloat162_raw one; one.x = 0x3F80U; one.y = 0x3F80U; h = __hadd2(h, one); return h; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 &operator--(__ppu_bfloat162 &h)      { __ppu_bfloat162_raw one; one.x = 0x3F80U; one.y = 0x3F80U; h = __hsub2(h, one); return h; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162  operator++(__ppu_bfloat162 &h, const int ignored)
{
    // ignored on purpose. Parameter only needed to distinguish the function declaration from other types of operators.
    static_cast<void>(ignored);

    const __ppu_bfloat162 ret = h;
    __ppu_bfloat162_raw one;
    one.x = 0x3F80U;
    one.y = 0x3F80U;
    h = __hadd2(h, one);
    return ret;
}
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162  operator--(__ppu_bfloat162 &h, const int ignored)
{
    // ignored on purpose. Parameter only needed to distinguish the function declaration from other types of operators.
    static_cast<void>(ignored);

    const __ppu_bfloat162 ret = h;
    __ppu_bfloat162_raw one;
    one.x = 0x3F80U;
    one.y = 0x3F80U;
    h = __hsub2(h, one);
    return ret;
}
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator+(const __ppu_bfloat162 &h) { return h; }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator-(const __ppu_bfloat162 &h) { return __hneg2(h); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator==(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __hbeq2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator!=(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __hbneu2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator>(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __hbgt2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator<(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __hblt2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator>=(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __hbge2(lh, rh); }
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator<=(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh) { return __hble2(lh, rh); }
#endif /* !defined(__HGGC_NO_BFLOAT162_OPERATORS__) */

/* Restore -Weffc++ warnings from here on */
#if defined(__GNUC__)
#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6)
#pragma GCC diagnostic pop
#endif /* __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6) */
#endif /* defined(__GNUC__) */

#undef __HGGC_HOSTDEVICE__
#undef __HGGC_ALIGN__
#if !defined(__LIBPPUDEVICE_INTERNAL__)
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned short __internal_float2bfloat16(const float f, unsigned int &sign, unsigned int &remainder)
{
    unsigned int x;

#if defined(__HGGC_ARCH__)
    x = __float_as_uint(f);
#elif defined(__HGGCCC__)
    (void)memcpy(&x, &f, sizeof(f));
#else
    (void)std::memcpy(&x, &f, sizeof(f));
#endif

    if ((x & 0x7fffffffU) > 0x7f800000U) {
        sign = 0U;
        remainder = 0U;
        return static_cast<unsigned short>(0x7fffU);
    }
    sign = x >> 31U;
    remainder = x << 16U;
    return static_cast<unsigned short>(x >> 16U);
}

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __double2bfloat16(const double x)
{
    float f = static_cast<float>(x);
    const double d = static_cast<double>(f);
    unsigned int u;
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_double2bfloat16_bf16(x));
#elif defined(__HGGCCC__)
    (void)memcpy(&u, &f, sizeof(f));
#else
    (void)std::memcpy(&u, &f, sizeof(f));
#endif
    bool x_is_not_nan = ((u << (unsigned)1U) <= (unsigned)0xFF000000U);


    if ((x > 0.0) && (d > x)) {
        u--;
    }
    if ((x < 0.0) && (d < x)) {
        u--;
    }
    if ((d != x) && x_is_not_nan) {
        u |= 1U;
    }

#if defined(__HGGC_ARCH__)
    f = __int_as_float(static_cast<int>(u));
#elif defined(__HGGCCC__)
    (void)memcpy(&f, &u, sizeof(f));
#else
    (void)std::memcpy(&f, &u, sizeof(f));
#endif

    return __float2bfloat16(f);
}

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16(const float a)
{
    __ppu_bfloat16 val;
#if __HGGC_ARCH__
    val = __US_AS_BF(__ppukernel_float2bfloat16_bf16(a));
#else
    __ppu_bfloat16_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2bfloat16(a, sign, remainder);
    if ((remainder > 0x80000000U) || ((remainder == 0x80000000U) && ((r.x & 0x1U) != 0U))) {
        r.x++;
    }
    val = r;
#endif
    return val;
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rn(const float a)
{
    __ppu_bfloat16 val;
#if __HGGC_ARCH__
    val = __US_AS_BF(__ppukernel_float2bfloat16_rn_bf16(a));
#else
    __ppu_bfloat16_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2bfloat16(a, sign, remainder);
    if ((remainder > 0x80000000U) || ((remainder == 0x80000000U) && ((r.x & 0x1U) != 0U))) {
        r.x++;
    }
    val = r;
#endif
    return val;
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rz(const float a)
{
    __ppu_bfloat16 val;
#if __HGGC_ARCH__
    val = __US_AS_BF(__ppukernel_float2bfloat16_rz_bf16(a));
#else
    __ppu_bfloat16_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2bfloat16(a, sign, remainder);
    val = r;
#endif
    return val;
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rd(const float a)
{
    __ppu_bfloat16 val;
#if __HGGC_ARCH__
    val = __US_AS_BF(__ppukernel_float2bfloat16_rd_bf16(a));
#else
    __ppu_bfloat16_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2bfloat16(a, sign, remainder);
    if ((remainder != 0U) && (sign != 0U)) {
        r.x++;
    }
    val = r;
#endif
    return val;
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_ru(const float a)
{
    __ppu_bfloat16 val;
#if __HGGC_ARCH__
    val = __US_AS_BF(__ppukernel_float2bfloat16_ru_bf16(a));
#else
    __ppu_bfloat16_raw r;
    unsigned int sign = 0U;
    unsigned int remainder = 0U;
    r.x = __internal_float2bfloat16(a, sign, remainder);
    if ((remainder != 0U) && (sign == 0U)) {
        r.x++;
    }
    val = r;
#endif
    return val;
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __float2bfloat162_rn(const float a)
{
    __ppu_bfloat162 val;
#if __HGGC_ARCH__
    val = __UI_AS_BF2(__ppukernel_float2bfloat162_rn_2bf16(a));
#else
    val = __ppu_bfloat162(__float2bfloat16_rn(a), __float2bfloat16_rn(a));
#endif
    return val;
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __floats2bfloat162_rn(const float a, const float b)
{
    __ppu_bfloat162 val;
#if __HGGC_ARCH__
    val = __UI_AS_BF2(__ppukernel_floats2bfloat162_rn_2bf16(a, b));
#else
    val = __ppu_bfloat162(__float2bfloat16_rn(a), __float2bfloat16_rn(b));
#endif
    return val;
}

__HGGC_HOSTDEVICE_BF16_DECL__ float __internal_bfloat162float(const unsigned short h)
{
    float f;
#if defined(__HGGC_ARCH__)
    f = __ppukernel_bfloat162float_bf16(h);
#else
    unsigned int u = static_cast<unsigned int>(h) << 16;
#if defined(__HGGCCC__)
    (void)memcpy(&f, &u, sizeof(f));
#else
    (void)std::memcpy(&f, &u, sizeof(f));
#endif
#endif
    return f;
}

__HGGC_HOSTDEVICE_BF16_DECL__ float __bfloat162float(const __ppu_bfloat16 a)
{
    return __internal_bfloat162float(static_cast<__ppu_bfloat16_raw>(a).x);
}
__HGGC_HOSTDEVICE_BF16_DECL__ float __low2float(const __ppu_bfloat162 a)
{
    return __internal_bfloat162float(static_cast<__ppu_bfloat162_raw>(a).x);
}

__HGGC_HOSTDEVICE_BF16_DECL__ float __high2float(const __ppu_bfloat162 a)
{
    return __internal_bfloat162float(static_cast<__ppu_bfloat162_raw>(a).y);
}
#endif // !defined(__LIBPPUDEVICE_INTERNAL__)

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 make_bfloat162(const __ppu_bfloat16 x, const __ppu_bfloat16 y)
{
    __ppu_bfloat162 t; t.x = x; t.y = y; return t;
}

#if !defined(__LIBPPUDEVICE_INTERNAL__)
/* Definitions of intrinsics */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __float22bfloat162_rn(const float2 a)
{
    __ppu_bfloat162 val = __floats2bfloat162_rn(a.x, a.y);
    return val;
}
__HGGC_HOSTDEVICE_BF16_DECL__ float2 __bfloat1622float2(const __ppu_bfloat162 a)
{
    float hi_float;
    float lo_float;
    lo_float = __internal_bfloat162float(((__ppu_bfloat162_raw)a).x);
    hi_float = __internal_bfloat162float(((__ppu_bfloat162_raw)a).y);
    return make_float2(lo_float, hi_float);
}
#if defined(__HGGCCC__) 
__HGGC_BF16_DECL__ int __bfloat162int_rn(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162int_rn_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ int __bfloat162int_rz(const __ppu_bfloat16 h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_bfloat162int_rz_bf16(__BF_AS_US(h));
#else
    const float f = __bfloat162float(h);
    int   i;
    i = static_cast<int>(f);
    const int max_val = (int)0x7fffffffU;
    const int min_val = (int)0x80000000U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__ppu_bfloat16_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xFF00U) {
        // NaN
        i = 0;
    } else if (f >= static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        i = static_cast<int>(f);
    }
    return i;
#endif
}
#if defined(__HGGCCC__) 
__HGGC_BF16_DECL__ int __bfloat162int_rd(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162int_rd_bf16(__BF_AS_US(h));
}
__HGGC_BF16_DECL__ int __bfloat162int_ru(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162int_ru_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */ 
__HGGC_HOSTDEVICE_BF16_DECL__ signed char __bfloat162char_rz(const __ppu_bfloat16 h)
{
    signed char i;
    const float f = __bfloat162float(h);
    const signed char max_val = (signed char)0x7fU;
    const signed char min_val = (signed char)0x80U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__ppu_bfloat16_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xFF00U) {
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

__HGGC_HOSTDEVICE_BF16_DECL__ unsigned char __bfloat162uchar_rz(const __ppu_bfloat16 h)
{
    unsigned char i;
    const float f = __bfloat162float(h);
    const unsigned char max_val = 0xffU;
    const unsigned char min_val = 0U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__ppu_bfloat16_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xFF00U) {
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
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_rn(const int i)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_int2bfloat16_rn_bf16(i));
#else
    const double d = static_cast<double>(i);
    return __double2bfloat16(d);
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_rz(const int i)
{
    return __US_AS_BF(__ppukernel_int2bfloat16_rz_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_rd(const int i)
{
    return __US_AS_BF(__ppukernel_int2bfloat16_rd_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_ru(const int i)
{
    return __US_AS_BF(__ppukernel_int2bfloat16_ru_bf16(i));
}

__HGGC_BF16_DECL__ short int __bfloat162short_rn(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162short_rn_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ short int __bfloat162short_rz(const __ppu_bfloat16 h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_bfloat162short_rz_bf16(__BF_AS_US(h));
#else
    short int val;
    const float f = __bfloat162float(h);
    val = static_cast<short int>(f);
    const short int max_val = (short int)0x7fffU;
    const short int min_val = (short int)0x8000U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__ppu_bfloat16_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xFF00U) {
        // NaN
        val = 0;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        val = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        val = min_val;
    } else {
        val = static_cast<short int>(f);
    }
   return val;
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ short int __bfloat162short_rd(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162short_rd_bf16(__BF_AS_US(h));
}
__HGGC_BF16_DECL__ short int __bfloat162short_ru(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162short_ru_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_rn(const short int i)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_short2bfloat16_rn_bf16(i));
#else
    const float f = static_cast<float>(i);
    return __float2bfloat16_rn(f);
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_rz(const short int i)
{
    return __US_AS_BF(__ppukernel_short2bfloat16_rz_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_rd(const short int i)
{
    return __US_AS_BF(__ppukernel_short2bfloat16_rd_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_ru(const short int i)
{
    return __US_AS_BF(__ppukernel_short2bfloat16_ru_bf16(i));
}

__HGGC_BF16_DECL__ unsigned int __bfloat162uint_rn(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162uint_rn_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __bfloat162uint_rz(const __ppu_bfloat16 h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_bfloat162uint_rz_bf16(__BF_AS_US(h));
#else
    const float f = __bfloat162float(h);
    unsigned int i;
    i = static_cast<unsigned int>(f);
    const unsigned int max_val = 0xffffffffU;
    const unsigned int min_val = 0U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__ppu_bfloat16_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xFF00U) {
        // NaN
        i = 0U;
    } else if (f >= static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        i = static_cast<unsigned int>(f);
    }
    return i;
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ unsigned int __bfloat162uint_rd(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162uint_rd_bf16(__BF_AS_US(h));
}
__HGGC_BF16_DECL__ unsigned int __bfloat162uint_ru(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162uint_ru_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_rn(const unsigned int i)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_uint2bfloat16_rn_bf16(i));
#else
    const double d = static_cast<double>(i);
    return __double2bfloat16(d);
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_rz(const unsigned int i)
{
    return __US_AS_BF(__ppukernel_uint2bfloat16_rz_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_rd(const unsigned int i)
{
    return __US_AS_BF(__ppukernel_uint2bfloat16_rd_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_ru(const unsigned int i)
{
    return __US_AS_BF(__ppukernel_uint2bfloat16_ru_bf16(i));
}

__HGGC_BF16_DECL__ unsigned short int __bfloat162ushort_rn(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162ushort_rn_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned short int __bfloat162ushort_rz(const __ppu_bfloat16 h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_bfloat162ushort_rz_bf16(__BF_AS_US(h));
#else
    unsigned short int val;
    const float f = __bfloat162float(h);
    val = static_cast<unsigned short int>(f);
    const unsigned short int max_val = 0xffffU;
    const unsigned short int min_val = 0U;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__ppu_bfloat16_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xFF00U) {
        // NaN
        val = 0U;
    } else if (f > static_cast<float>(max_val)) {
        // saturate maximum
        val = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        val = min_val;
    } else {
        val = static_cast<unsigned short int>(f);
    }
   return val;
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ unsigned short int __bfloat162ushort_rd(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162ushort_rd_bf16(__BF_AS_US(h));
}
__HGGC_BF16_DECL__ unsigned short int __bfloat162ushort_ru(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162ushort_ru_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_rn(const unsigned short int i)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_ushort2bfloat16_rn_bf16(i));
#else
    const float f = static_cast<float>(i);
    return __float2bfloat16_rn(f);
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_rz(const unsigned short int i)
{
    return __US_AS_BF(__ppukernel_ushort2bfloat16_rz_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_rd(const unsigned short int i)
{
    return __US_AS_BF(__ppukernel_ushort2bfloat16_rd_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_ru(const unsigned short int i)
{
    return __US_AS_BF(__ppukernel_ushort2bfloat16_ru_bf16(i));
}

__HGGC_BF16_DECL__ unsigned long long int __bfloat162ull_rn(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162ull_rn_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned long long int __bfloat162ull_rz(const __ppu_bfloat16 h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_bfloat162ull_rz_bf16(__BF_AS_US(h));
#else
    const float f = __bfloat162float(h);
    unsigned long long int i;
    i = static_cast<unsigned long long int>(f);
    const unsigned long long int max_val = 0xffffffffffffffffULL;
    const unsigned long long int min_val = 0ULL;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__ppu_bfloat16_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xFF00U) {
        // NaN
        i = 0x8000000000000000ULL;
    } else if (f >= static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        i = static_cast<unsigned long long int>(f);
    }
    return i;
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ unsigned long long int __bfloat162ull_rd(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162ull_rd_bf16(__BF_AS_US(h));
}
__HGGC_BF16_DECL__ unsigned long long int __bfloat162ull_ru(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162ull_ru_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_rn(const unsigned long long int i)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_ull2bfloat16_rn_bf16(i));
#else
    float f = static_cast<float>(i);
    const unsigned long long int uf = static_cast<unsigned long long int>(f);
    unsigned int u;

    #if defined(__HGGCCC__)
        (void)memcpy(&u, &f, sizeof(f));
    #else
        (void)std::memcpy(&u, &f, sizeof(f));
    #endif

    // round up happened here
    // note: no need to handle round up to f == 0x1.p64 specially
    if (uf > i) {
        u--;
    }
    if (uf != i) {
        u |= 1U;
    }

    #if defined(__HGGCCC__)
        (void)memcpy(&f, &u, sizeof(f));
    #else
        (void)std::memcpy(&f, &u, sizeof(f));
    #endif

    return __float2bfloat16_rn(f);
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_rz(const unsigned long long int i)
{
    return __US_AS_BF(__ppukernel_ull2bfloat16_rz_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_rd(const unsigned long long int i)
{
    return __US_AS_BF(__ppukernel_ull2bfloat16_rd_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_ru(const unsigned long long int i)
{
    return __US_AS_BF(__ppukernel_ull2bfloat16_ru_bf16(i));
}
__HGGC_BF16_DECL__ long long int __bfloat162ll_rn(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162ll_rn_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ long long int __bfloat162ll_rz(const __ppu_bfloat16 h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_bfloat162ll_rz_bf16(__BF_AS_US(h));
#else
    const float f = __bfloat162float(h);
    long long int i;
    i = static_cast<long long int>(f);
    const long long int max_val = (long long int)0x7fffffffffffffffULL;
    const long long int min_val = (long long int)0x8000000000000000ULL;
    const unsigned short bits = static_cast<unsigned short>(static_cast<__ppu_bfloat16_raw>(h).x << 1U);
    // saturation fixup
    if (bits > (unsigned short)0xFF00U) {
        // NaN
        i = min_val;
    } else if (f >= static_cast<float>(max_val)) {
        // saturate maximum
        i = max_val;
    } else if (f < static_cast<float>(min_val)) {
        // saturate minimum
        i = min_val;
    } else {
        i = static_cast<long long int>(f);
    }
    return i;
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ long long int __bfloat162ll_rd(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162ll_rd_bf16(__BF_AS_US(h));
}
__HGGC_BF16_DECL__ long long int __bfloat162ll_ru(const __ppu_bfloat16 h)
{
    return __ppukernel_bfloat162ll_ru_bf16(__BF_AS_US(h));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_rn(const long long int i)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_ll2bfloat16_rn_bf16(i));
#else
    float f = static_cast<float>(i);
    const long long int lf = static_cast<long long int>(f);
    unsigned int u;

    #if defined(__HGGCCC__)
        (void)memcpy(&u, &f, sizeof(f));
    #else
        (void)std::memcpy(&u, &f, sizeof(f));
    #endif

    if ((f > 0.0f) && (lf > i)) {
        u--;
    }
    if ((f < 0.0f) && (lf < i)) {
        u--;
    }
    if (lf != i) {
        u |= 1U;
    }

    #if defined(__HGGCCC__)
        (void)memcpy(&f, &u, sizeof(f));
    #else
        (void)std::memcpy(&f, &u, sizeof(f));
    #endif

    return __float2bfloat16_rn(f);
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_rz(const long long int i)
{
    return __US_AS_BF(__ppukernel_ll2bfloat16_rz_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_rd(const long long int i)
{
    return __US_AS_BF(__ppukernel_ll2bfloat16_rd_bf16(i));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_ru(const long long int i)
{
    return __US_AS_BF(__ppukernel_ll2bfloat16_ru_bf16(i));
}

__HGGC_BF16_DECL__ __ppu_bfloat16 htrunc(const __ppu_bfloat16 h)
{
    return __US_AS_BF(__ppumath_trunc_bf16(__BF_AS_CUS(h)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hceil(const __ppu_bfloat16 h)
{
    return __US_AS_BF(__ppumath_ceil_bf16(__BF_AS_CUS(h)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hfloor(const __ppu_bfloat16 h)
{
    return __US_AS_BF(__ppumath_floor_bf16(__BF_AS_CUS(h)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hrint(const __ppu_bfloat16 h)
{
    return __US_AS_BF(__ppumath_rint_bf16(__BF_AS_CUS(h)));
}

__HGGC_BF16_DECL__ __ppu_bfloat162 h2trunc(const __ppu_bfloat162 h)
{
    return __UI_AS_BF2(__ppumath_trunc_2bf16(__BF2_AS_CUI(h)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2ceil(const __ppu_bfloat162 h)
{
    return __UI_AS_BF2(__ppumath_ceil_2bf16(__BF2_AS_CUI(h)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2floor(const __ppu_bfloat162 h)
{
    return __UI_AS_BF2(__ppumath_floor_2bf16(__BF2_AS_CUI(h)));
}

__HGGC_BF16_DECL__ __ppu_bfloat162 h2rint(const __ppu_bfloat162 h)
{
    return __UI_AS_BF2(__ppumath_rint_2bf16(__BF2_AS_CUI(h)));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __lows2bfloat162(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppukernel_lows2bfloat162_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = a.x;
    val.y = b.x;
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __highs2bfloat162(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppukernel_highs2bfloat162_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = a.y;
    val.y = b.y;
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __low2bfloat16(const __ppu_bfloat162 a)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_low2bfloat16_2bf16(__BF2_AS_CUI(a)));
#else
    __ppu_bfloat16 ret;
    ret = a.x;
    return ret;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ int __hisinf(const __ppu_bfloat16 a)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hisinf_bf16(__BF_AS_CUS(a));
#else
    int retval;
    const __ppu_bfloat16_raw araw = __ppu_bfloat16_raw(a);
    if (araw.x == 0xFF80U) {
        retval = -1;
    } else if (araw.x == 0x7F80U) {
        retval = 1;
    } else {
        retval = 0;
    }
    return retval;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __low2bfloat162(const __ppu_bfloat162 a)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppukernel_low2bfloat162_2bf16(__BF2_AS_CUI(a)));
#else
    __ppu_bfloat162 val;
    val.x = a.x;
    val.y = a.x;
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __high2bfloat162(const __ppu_bfloat162 a)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppukernel_high2bfloat162_2bf16(__BF2_AS_CUI(a)));
#else
    __ppu_bfloat162 val;
    val.x = a.y;
    val.y = a.y;
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __high2bfloat16(const __ppu_bfloat162 a)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_high2bfloat16_2bf16(__BF2_AS_CUI(a)));
#else
    __ppu_bfloat16 ret;
    ret = a.y;
    return ret;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __halves2bfloat162(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppukernel_halves2bfloat162_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    __ppu_bfloat162 val;
    val.x = a;
    val.y = b;
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __bfloat162bfloat162(const __ppu_bfloat16 a)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppukernel_bfloat162bfloat162_bf16(__BF_AS_CUS(a)));
#else
    __ppu_bfloat162 val;
    val.x = a;
    val.y = a;
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __lowhigh2highlow(const __ppu_bfloat162 a)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppukernel_lowhigh2highlow_2bf16(__BF2_AS_CUI(a)));
#else
    __ppu_bfloat162 val;
    val.x = a.y;
    val.y = a.x;
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ short int __bfloat16_as_short(const __ppu_bfloat16 h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_bfloat16_as_short_bf16(__BF_AS_CUS(h));
#else
    return static_cast<short int>(__ppu_bfloat16_raw(h).x);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned short int __bfloat16_as_ushort(const __ppu_bfloat16 h)
{
#if defined(__HGGC_ARCH__)
    return __ppukernel_bfloat16_as_ushort_bf16(__BF_AS_CUS(h));
#else
    return __ppu_bfloat16_raw(h).x;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __short_as_bfloat16(const short int i)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_short_as_bfloat16_bf16(i));
#else
    __ppu_bfloat16_raw hr;
    hr.x = static_cast<unsigned short int>(i);
    return __ppu_bfloat16(hr);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ushort_as_bfloat16(const unsigned short int i)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppukernel_ushort_as_bfloat16_bf16(i));
#else
    __ppu_bfloat16_raw hr;
    hr.x = i;
    return __ppu_bfloat16(hr);
#endif
}

/******************************************************************************
*                           __ppu_bfloat16, __ppu_bfloat162 warp shuffle                     *
******************************************************************************/
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_sync(const unsigned mask, const __ppu_bfloat162 var, const int delta, const int width)
{
    return __UI_AS_BF2(__ppukernel_shfl_sync_2bf16(mask, __BF2_AS_UI(var), delta, width));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_up_sync(const unsigned mask, const __ppu_bfloat162 var, const unsigned int delta, const int width)
{
    return __UI_AS_BF2(__ppukernel_shfl_up_sync_2bf16(mask, __BF2_AS_UI(var), delta, width));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_down_sync(const unsigned mask, const __ppu_bfloat162 var, const unsigned int delta, const int width)
{
    return __UI_AS_BF2(__ppukernel_shfl_down_sync_2bf16(mask, __BF2_AS_UI(var), delta, width));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_xor_sync(const unsigned mask, const __ppu_bfloat162 var, const int delta, const int width)
{
    return __UI_AS_BF2(__ppukernel_shfl_xor_sync_2bf16(mask, __BF2_AS_UI(var), delta, width));
}

__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_sync(const unsigned mask, const __ppu_bfloat16 var, const int delta, const int width)
{
    return __US_AS_BF(__ppukernel_shfl_sync_bf16(mask, __BF_AS_US(var), delta, width));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_up_sync(const unsigned mask, const __ppu_bfloat16 var, const unsigned int delta, const int width)
{
    return __US_AS_BF(__ppukernel_shfl_up_sync_bf16(mask, __BF_AS_US(var), delta, width));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_down_sync(const unsigned mask, const __ppu_bfloat16 var, const unsigned int delta, const int width)
{
    return __US_AS_BF(__ppukernel_shfl_down_sync_bf16(mask, __BF_AS_US(var), delta, width));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_xor_sync(const unsigned mask, const __ppu_bfloat16 var, const int delta, const int width)
{
    return __US_AS_BF(__ppukernel_shfl_xor_sync_bf16(mask, __BF_AS_US(var), delta, width));
}

/******************************************************************************
*               __ppu_bfloat16 and __ppu_bfloat162 __ldg,__ldcg,__ldca,__ldcs                *
******************************************************************************/
#if defined(__cplusplus)
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldg(const  __ppu_bfloat162 *const ptr)
{
    return __UI_AS_BF2(__ppukernel_ldg_2bf16(__PBF2_AS_PCUI(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldg(const __ppu_bfloat16 *const ptr)
{
    return __US_AS_BF(__ppukernel_ldg_bf16(__PBF_AS_PCUS(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldcg(const  __ppu_bfloat162 *const ptr)
{
    return __UI_AS_BF2(__ppukernel_ldcg_2bf16(__PBF2_AS_PCUI(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldcg(const __ppu_bfloat16 *const ptr)
{
    return __US_AS_BF(__ppukernel_ldcg_bf16(__PBF_AS_PCUS(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldca(const  __ppu_bfloat162 *const ptr)
{
    return __UI_AS_BF2(__ppukernel_ldca_2bf16(__PBF2_AS_PCUI(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldca(const __ppu_bfloat16 *const ptr)
{
    return __US_AS_BF(__ppukernel_ldca_bf16(__PBF_AS_PCUS(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldcs(const  __ppu_bfloat162 *const ptr)
{
    return __UI_AS_BF2(__ppukernel_ldcs_2bf16(__PBF2_AS_PCUI(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldcs(const __ppu_bfloat16 *const ptr)
{
    return __US_AS_BF(__ppukernel_ldcs_bf16(__PBF_AS_PCUS(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldlu(const  __ppu_bfloat162 *const ptr)
{
    return __UI_AS_BF2(__ppukernel_ldlu_2bf16(__PBF2_AS_PCUI(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldlu(const __ppu_bfloat16 *const ptr)
{
    return __US_AS_BF(__ppukernel_ldlu_bf16(__PBF_AS_PCUS(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldcv(const  __ppu_bfloat162 *const ptr)
{
    return __UI_AS_BF2(__ppukernel_ldcv_2bf16(__PBF2_AS_PCUI(ptr)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldcv(const __ppu_bfloat16 *const ptr)
{
    return __US_AS_BF(__ppukernel_ldcv_bf16(__PBF_AS_PCUS(ptr)));
}

__HGGC_BF16_DECL__ void __stwb(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value)
{
    return __ppukernel_stwb_2bf16(__PBF2_AS_PUI(ptr), __BF2_AS_UI(value));
}
__HGGC_BF16_DECL__ void __stwb(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value)
{
    return __ppukernel_stwb_bf16(__PBF_AS_PUS(ptr), __BF_AS_US(value));
}
__HGGC_BF16_DECL__ void __stcg(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value)
{
    return __ppukernel_stcg_2bf16(__PBF2_AS_PUI(ptr), __BF2_AS_UI(value));
}
__HGGC_BF16_DECL__ void __stcg(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value)
{
    return __ppukernel_stcg_bf16(__PBF_AS_PUS(ptr), __BF_AS_US(value));
}
__HGGC_BF16_DECL__ void __stcs(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value)
{
    return __ppukernel_stcs_2bf16(__PBF2_AS_PUI(ptr), __BF2_AS_UI(value));
}
__HGGC_BF16_DECL__ void __stcs(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value)
{
    return __ppukernel_stcs_bf16(__PBF_AS_PUS(ptr), __BF_AS_US(value));
}
__HGGC_BF16_DECL__ void __stwt(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value)
{
    return __ppukernel_stwt_2bf16(__PBF2_AS_PUI(ptr), __BF2_AS_UI(value));
}
__HGGC_BF16_DECL__ void __stwt(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value)
{
    return __ppukernel_stwt_bf16(__PBF_AS_PUS(ptr), __BF_AS_US(value));
}
#endif /* defined(__HGGCCC__) */
#endif /*defined(__cplusplus) */
/******************************************************************************
*                             __ppu_bfloat162 comparison                             *
******************************************************************************/

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __heq2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_heq2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __heq(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __heq(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hne2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hne2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hne(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hne(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hle2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hle2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hle(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hle(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hge2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hge2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hge(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hge(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hlt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hlt2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hlt(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hlt(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hgt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hgt2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hgt(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hgt(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hequ2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hequ2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hequ(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hequ(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hneu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hneu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hneu(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hneu(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hleu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hleu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hleu(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hleu(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hgeu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hgeu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hgeu(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hgeu(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hltu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hltu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hltu(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hltu(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hgtu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hgtu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162_raw val;
    val.x = __hgtu(a.x, b.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hgtu(a.y, b.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    return __ppu_bfloat162(val);
#endif
}

__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbeq2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbeq2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__heq(a.x, b.x) && __heq(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbne2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbne2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hne(a.x, b.x) && __hne(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hble2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hble2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hle(a.x, b.x) && __hle(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbge2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbge2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hge(a.x, b.x) && __hge(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hblt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hblt2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hlt(a.x, b.x) && __hlt(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbgt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbgt2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hgt(a.x, b.x) && __hgt(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbequ2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbequ2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hequ(a.x, b.x) && __hequ(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbneu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbneu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hneu(a.x, b.x) && __hneu(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbleu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbleu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hleu(a.x, b.x) && __hleu(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbgeu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbgeu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hgeu(a.x, b.x) && __hgeu(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbltu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbltu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hltu(a.x, b.x) && __hltu(a.y, b.y));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbgtu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hbgtu2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b));
#else
    return (__hgtu(a.x, b.x) && __hgtu(a.y, b.y));
#endif
}
/******************************************************************************
*                             __ppu_bfloat16 comparison                              *
******************************************************************************/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __heq(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_heq_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa == fb);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hne(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hne_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa != fb) && (!__hisnan(a)) && (!__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hle(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hle_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa <= fb);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hge(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hge_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa >= fb);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hlt(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hlt_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa < fb);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hgt(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hgt_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa > fb);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hequ(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hequ_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa == fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hneu(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hneu_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa != fb);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hleu(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hleu_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa <= fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hgeu(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hgeu_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa >= fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hltu(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hltu_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa < fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hgtu(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hgtu_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return (fa > fb) || (__hisnan(a)) || (__hisnan(b));
#endif
}
/******************************************************************************
*                            __ppu_bfloat162 arithmetic                             *
******************************************************************************/

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hadd2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hadd2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hadd(a.x, b.x);
    val.y = __hadd(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hsub2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hsub2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hsub(a.x, b.x);
    val.y = __hsub(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmul2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hmul2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hmul(a.x, b.x);
    val.y = __hmul(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hadd2_rn(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hadd2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hadd_rn(a.x, b.x);
    val.y = __hadd_rn(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hsub2_rn(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hsub2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hsub_rn(a.x, b.x);
    val.y = __hsub_rn(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmul2_rn(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hmul2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hmul_rn(a.x, b.x);
    val.y = __hmul_rn(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hadd2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hadd2_sat_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hadd_sat(a.x, b.x);
    val.y = __hadd_sat(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hsub2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hsub2_sat_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hsub_sat(a.x, b.x);
    val.y = __hsub_sat(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmul2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hmul2_sat_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hmul_sat(a.x, b.x);
    val.y = __hmul_sat(a.y, b.y);
    return val;
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat162 __hfma2(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c)
{
    return __UI_AS_BF2(__ppumath_hfma2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b), __BF2_AS_CUI(c)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 __hfma2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c)
{
    return __UI_AS_BF2(__ppumath_hfma2_sat_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b), __BF2_AS_CUI(c)));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __h2div(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_h2div_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat16 ha, hb;

    ha = __low2bfloat16(a);
    hb = __low2bfloat16(b);

    const __ppu_bfloat16 v1 = __hdiv(ha, hb);

    ha = __high2bfloat16(a);
    hb = __high2bfloat16(b);

    const __ppu_bfloat16 v2 = __hdiv(ha, hb);

    return __halves2bfloat162(v1, v2);
#endif
}
/******************************************************************************
*                             __ppu_bfloat16 arithmetic                             *
******************************************************************************/

__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hadd(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hadd_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return __float2bfloat16(fa + fb);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hsub(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hsub_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return __float2bfloat16(fa - fb);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmul(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hmul_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return __float2bfloat16(fa * fb);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hadd_rn(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hadd_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    return __hadd(a, b);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hsub_rn(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hsub_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    return __hsub(a, b);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmul_rn(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hmul_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    return __hmul(a, b);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hadd_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hadd_sat_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    __ppu_bfloat16 val;
    val = __hmin(__hmax(__hadd(a, b), HGGCRT_ZERO_BF16), HGGCRT_ONE_BF16);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hsub_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hsub_sat_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    __ppu_bfloat16 val;
    val = __hmin(__hmax(__hsub(a, b), HGGCRT_ZERO_BF16), HGGCRT_ONE_BF16);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmul_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hmul_sat_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    __ppu_bfloat16 val;
    val = __hmin(__hmax(__hmul(a, b), HGGCRT_ZERO_BF16), HGGCRT_ONE_BF16);
    return val;
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __hfma(const __ppu_bfloat16 a, const __ppu_bfloat16 b, const __ppu_bfloat16 c)
{
    return __US_AS_BF(__ppumath_hfma_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b), __BF_AS_CUS(c)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __hfma_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b, const __ppu_bfloat16 c)
{
    return __US_AS_BF(__ppumath_hfma_sat_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b), __BF_AS_CUS(c)));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hdiv(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hdiv_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    const float fa = __bfloat162float(a);
    const float fb = __bfloat162float(b);
    return __float2bfloat16(fa / fb);
#endif
}

/******************************************************************************
*                             __ppu_bfloat162 functions                  *
******************************************************************************/
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __hsin_internal(const __ppu_bfloat16 a) {
    float f = __bfloat162float(a);
    f = sinf(f);
    return __float2bfloat16_rn(f);
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hsin(const __ppu_bfloat16 a) {
    return __hsin_internal(a);
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2sin(const __ppu_bfloat162 a) {
    const __ppu_bfloat16 l = __low2bfloat16(a);
    const __ppu_bfloat16 h = __high2bfloat16(a);
    return __halves2bfloat162(__hsin_internal(l), __hsin_internal(h));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 __hcos_internal(const __ppu_bfloat16 a) {
    float f = __bfloat162float(a);
    f = cosf(f);
    return __float2bfloat16_rn(f);
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hcos(const __ppu_bfloat16 a) {
    return __hcos_internal(a);
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2cos(const __ppu_bfloat162 a) {
    const __ppu_bfloat16 l = __low2bfloat16(a);
    const __ppu_bfloat16 h = __high2bfloat16(a);
    return __halves2bfloat162(__hcos_internal(l), __hcos_internal(h));
}
#endif /* defined(__HGGCCC__) */
#endif // !defined(__LIBPPUDEVICE_INTERNAL__)

#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 hexp(const __ppu_bfloat16 a) {
    return __US_AS_BF(__ppumath_exp_bf16(__BF_AS_CUS(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2exp(const __ppu_bfloat162 a) {
    return __UI_AS_BF2(__ppumath_exp_2bf16(__BF2_AS_CUI(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hexp2(const __ppu_bfloat16 a) {
    return __US_AS_BF(__ppumath_exp2_bf16(__BF_AS_CUS(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2exp2(const __ppu_bfloat162 a) {
    return __UI_AS_BF2(__ppumath_exp2_2bf16(__BF2_AS_CUI(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hexp10(const __ppu_bfloat16 a) {
    return __US_AS_BF(__ppumath_exp10_bf16(__BF_AS_CUS(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2exp10(const __ppu_bfloat162 a) {
    return __UI_AS_BF2(__ppumath_exp10_2bf16(__BF2_AS_CUI(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hlog2(const __ppu_bfloat16 a) {
    return __US_AS_BF(__ppumath_log2_bf16(__BF_AS_CUS(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2log2(const __ppu_bfloat162 a) {
    return __UI_AS_BF2(__ppumath_log2_2bf16(__BF2_AS_CUI(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hlog(const __ppu_bfloat16 a) {
    return __US_AS_BF(__ppumath_log_bf16(__BF_AS_CUS(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2log(const __ppu_bfloat162 a) {
    return __UI_AS_BF2(__ppumath_log_2bf16(__BF2_AS_CUI(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hlog10(const __ppu_bfloat16 a) {
    return __US_AS_BF(__ppumath_log10_bf16(__BF_AS_CUS(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2log10(const __ppu_bfloat162 a) {
    return __UI_AS_BF2(__ppumath_log10_2bf16(__BF2_AS_CUI(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2rcp(const __ppu_bfloat162 a) {
    return __UI_AS_BF2(__ppumath_rcp_2bf16(__BF2_AS_CUI(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hrcp(const __ppu_bfloat16 a) {
    return __US_AS_BF(__ppumath_rcp_bf16(__BF_AS_CUS(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2rsqrt(const __ppu_bfloat162 a) {
    return __UI_AS_BF2(__ppumath_rsqrt_2bf16(__BF2_AS_CUI(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hrsqrt(const __ppu_bfloat16 a) {
    return __US_AS_BF(__ppumath_rsqrt_bf16(__BF_AS_CUS(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat162 h2sqrt(const __ppu_bfloat162 a) {
    return __UI_AS_BF2(__ppumath_sqrt_2bf16(__BF2_AS_CUI(a)));
}
__HGGC_BF16_DECL__ __ppu_bfloat16 hsqrt(const __ppu_bfloat16 a) {
    return __US_AS_BF(__ppumath_sqrt_bf16(__BF_AS_CUS(a)));
}
#endif /* defined(__HGGCCC__) */
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hisnan2(const __ppu_bfloat162 a)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hisnan2_2bf16(__BF2_AS_CUI(a)));
#else
    __ppu_bfloat162 r;
    __ppu_bfloat162_raw val;
    val.x = __hisnan(a.x) ? (unsigned short)0x3F80U : (unsigned short)0U;
    val.y = __hisnan(a.y) ? (unsigned short)0x3F80U : (unsigned short)0U;
    r = __ppu_bfloat162(val);
    return r;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hisnan(const __ppu_bfloat16 a)
{
#if defined(__HGGC_ARCH__)
    return __ppumath_hisnan_bf16(__BF_AS_CUS(a));
#else
    const __ppu_bfloat16_raw hr = static_cast<__ppu_bfloat16_raw>(a);
    return ((hr.x & 0x7FFFU) > 0x7F80U);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hneg2(const __ppu_bfloat162 a)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hneg2_2bf16(__BF2_AS_CUI(a)));
#else
    __ppu_bfloat162 r;
    r.x = __hneg(a.x);
    r.y = __hneg(a.y);
    return r;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hneg(const __ppu_bfloat16 a)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hneg_bf16(__BF_AS_CUS(a)));
#else
    const float fa = __bfloat162float(a);
    return __float2bfloat16(-fa);
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __habs2(const __ppu_bfloat162 a)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_habs2_2bf16(__BF2_AS_CUI(a)));
#else
    __ppu_bfloat162 r;
    r.x = __habs(a.x);
    r.y = __habs(a.y);
    return r;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __habs(const __ppu_bfloat16 a)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_habs_bf16(__BF_AS_CUS(a)));
#else
    __ppu_bfloat16_raw abs_a_raw = static_cast<__ppu_bfloat16_raw>(a);
    abs_a_raw.x &= (unsigned short)0x7FFFU;
    if (abs_a_raw.x > (unsigned short)0x7F80U)
    {
        // return canonical NaN
        abs_a_raw.x = (unsigned short)0x7FFFU;
    }
    return static_cast<__ppu_bfloat16>(abs_a_raw);
#endif
}
/******************************************************************************
*                             __ppu_bfloat16 arithmetic                             *
******************************************************************************/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmax(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hmax_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    __ppu_bfloat16 maxval;

    maxval = (__hge(a, b) || __hisnan(b)) ? a : b;

    if (__hisnan(maxval))
    {
        // if both inputs are NaN, return canonical NaN
        maxval = HGGCRT_NAN_BF16;
    }
    else if (__heq(a, b))
    {
        // hmax(+0.0, -0.0) = +0.0
        // unsigned compare 0x8000U > 0x0000U
        __ppu_bfloat16_raw ra = __ppu_bfloat16_raw(a);
        __ppu_bfloat16_raw rb = __ppu_bfloat16_raw(b);
        maxval = (ra.x > rb.x) ? b : a;
    }

    return maxval;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmin(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hmin_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    __ppu_bfloat16 minval;

    minval = (__hle(a, b) || __hisnan(b)) ? a : b;

    if (__hisnan(minval))
    {
        // if both inputs are NaN, return canonical NaN
        minval = HGGCRT_NAN_BF16;
    }
    else if (__heq(a, b))
    {
        // hmin(+0.0, -0.0) = -0.0
        // unsigned compare 0x8000U > 0x0000U
        __ppu_bfloat16_raw ra = __ppu_bfloat16_raw(a);
        __ppu_bfloat16_raw rb = __ppu_bfloat16_raw(b);
        minval = (ra.x > rb.x) ? a : b;
    }

    return minval;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmax_nan(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hmax_nan_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    __ppu_bfloat16 maxval;

    if (__hisnan(a) || __hisnan(b))
    {
        // if either input is NaN, return canonical NaN
        maxval = HGGCRT_NAN_BF16;
    }
    else
    {
        maxval = __hge(a, b) ? a : b;
    }

    return maxval;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmin_nan(const __ppu_bfloat16 a, const __ppu_bfloat16 b)
{
#if defined(__HGGC_ARCH__)
    return __US_AS_BF(__ppumath_hmin_nan_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b)));
#else
    __ppu_bfloat16 minval;

    if (__hisnan(a) || __hisnan(b))
    {
        // if either input is NaN, return canonical NaN
        minval = HGGCRT_NAN_BF16;
    }
    else
    {
        minval = __hle(a, b) ? a : b;
    }

    return minval;
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat16 __hfma_relu(const __ppu_bfloat16 a, const __ppu_bfloat16 b, const __ppu_bfloat16 c)
{
    return __US_AS_BF(__ppumath_hfma_relu_bf16(__BF_AS_CUS(a), __BF_AS_CUS(b), __BF_AS_CUS(c)));
}
#endif
/******************************************************************************
*                            __ppu_bfloat162 arithmetic                             *
******************************************************************************/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmax2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hmax2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hmax(a.x, b.x);
    val.y = __hmax(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmin2(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hmin2_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hmin(a.x, b.x);
    val.y = __hmin(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmax2_nan(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hmax2_nan_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hmax_nan(a.x, b.x);
    val.y = __hmax_nan(a.y, b.y);
    return val;
#endif
}
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmin2_nan(const __ppu_bfloat162 a, const __ppu_bfloat162 b)
{
#if defined(__HGGC_ARCH__)
    return __UI_AS_BF2(__ppumath_hmin2_nan_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b)));
#else
    __ppu_bfloat162 val;
    val.x = __hmin_nan(a.x, b.x);
    val.y = __hmin_nan(a.y, b.y);
    return val;
#endif
}
#if defined(__HGGCCC__)
__HGGC_BF16_DECL__ __ppu_bfloat162 __hfma2_relu(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c)
{
    return __UI_AS_BF2(__ppumath_hfma2_relu_2bf16(__BF2_AS_CUI(a), __BF2_AS_CUI(b), __BF2_AS_CUI(c)));
}

__HGGC_BF16_DECL__ __ppu_bfloat162 __hcmadd(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c)
{
    // fast version of complex multiply-accumulate
    // (a.re, a.im) * (b.re, b.im) + (c.re, c.im)
    // acc.re = (c.re + a.re*b.re) - a.im*b.im
    // acc.im = (c.im + a.re*b.im) + a.im*b.re
    __ppu_bfloat16 real_tmp = __hfma(a.x, b.x, c.x);
    __ppu_bfloat16 img_tmp  = __hfma(a.x, b.y, c.y);
    real_tmp = __hfma(__hneg(a.y), b.y, real_tmp);
    img_tmp  = __hfma(a.y,         b.x, img_tmp);
    return make_bfloat162(real_tmp, img_tmp);
}

__HGGC_BF16_DECL__ __ppu_bfloat162 atomicAdd(__ppu_bfloat162 *const address, const __ppu_bfloat162 val)
{
    return __UI_AS_BF2(__ppukernel_atomicAdd_2bf16(__PBF2_AS_PUI(address), __BF2_AS_UI(val)));
}

__HGGC_BF16_DECL__ __ppu_bfloat16 atomicAdd(__ppu_bfloat16 *const address, const __ppu_bfloat16 val)
{
    return __US_AS_BF(__ppukernel_atomicAdd_bf16(__PBF_AS_PUS(address), __BF_AS_US(val)));
}

#include "hgrt/hggc_bf16_extend.h"
#endif /* defined(__HGGCCC__) */

#endif /* defined(__cplusplus) */

#undef __HGGC_HOSTDEVICE_BF16_DECL__
#undef __HGGC_BF16_DECL__
 
#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
#undef __CPP_VERSION_AT_LEAST_11_BF16
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */

#endif /* end of include guard: __HGGC_BF16_HPP__ */
