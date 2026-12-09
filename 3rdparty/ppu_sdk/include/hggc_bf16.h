
#ifndef __HGGC_BF16_H__
#define __HGGC_BF16_H__

#ifndef __BF16_DEFINED__
#define __BF16_DEFINED__

#if !defined(__HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__)
#define __HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS__
#define __UNDEF_HGGC_INCLUDE_COMPILER_INTERNAL_HEADERS_HGGC_BF16_H__
#endif

/* bring in __half data type and operations, for use in converting constructors */
#include "hggc_fp16.h"

#define ___HGGC_BF16_STRINGIFY_INNERMOST(x) #x
#define __HGGC_BF16_STRINGIFY(x) ___HGGC_BF16_STRINGIFY_INNERMOST(x)

#if defined(__cplusplus)

/* Set up function decorations */
#if defined(__HGGCCC__)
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
#endif /* defined(__HGGCCC__) */

#define __HGGC_BF16_TYPES_EXIST__

/* Forward-declaration of structures defined in "hggc_bf16.hpp" */
struct __ppu_bfloat16;
struct __ppu_bfloat162;

/**

* \brief Converts double number to ppu_bfloat16 precision in round-to-nearest-even mode
* and returns \p ppu_bfloat16 with converted value.
*
* \details Converts double number \p a to ppu_bfloat16 precision in round-to-nearest-even mode.
* \param[in] a - double. Is only being read.
* \returns ppu_bfloat16
* - \p a converted to ppu_bfloat16.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __double2bfloat16(const double a);
/**

* \brief Converts float number to ppu_bfloat16 precision in round-to-nearest-even mode
* and returns \p ppu_bfloat16 with converted value. 
* 
* \details Converts float number \p a to ppu_bfloat16 precision in round-to-nearest-even mode. 
* \param[in] a - float. Is only being read. 
* \returns ppu_bfloat16
* - \p a converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16(const float a);
/**

* \brief Converts float number to ppu_bfloat16 precision in round-to-nearest-even mode
* and returns \p ppu_bfloat16 with converted value.
*
* \details Converts float number \p a to ppu_bfloat16 precision in round-to-nearest-even mode.
* \param[in] a - float. Is only being read. 
* \returns ppu_bfloat16
* - \p a converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rn(const float a);
/**

* \brief Converts float number to ppu_bfloat16 precision in round-towards-zero mode
* and returns \p ppu_bfloat16 with converted value.
* 
* \details Converts float number \p a to ppu_bfloat16 precision in round-towards-zero mode.
* \param[in] a - float. Is only being read. 
* \returns ppu_bfloat16
* - \p a converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rz(const float a);
/**

* \brief Converts float number to ppu_bfloat16 precision in round-down mode
* and returns \p ppu_bfloat16 with converted value.
* 
* \details Converts float number \p a to ppu_bfloat16 precision in round-down mode.
* \param[in] a - float. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p a converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_rd(const float a);
/**

* \brief Converts float number to ppu_bfloat16 precision in round-up mode
* and returns \p ppu_bfloat16 with converted value.
* 
* \details Converts float number \p a to ppu_bfloat16 precision in round-up mode.
* \param[in] a - float. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p a converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __float2bfloat16_ru(const float a);
/**

* \brief Converts \p ppu_bfloat16 number to float.
* 
* \details Converts ppu_bfloat16 number \p a to float.
* \param[in] a - float. Is only being read. 
* 
* \returns float
* - \p a converted to float. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ float __bfloat162float(const __ppu_bfloat16 a);
/**

* \brief Converts input to ppu_bfloat16 precision in round-to-nearest-even mode and
* populates both halves of \p ppu_bfloat162 with converted value.
*
* \details Converts input \p a to ppu_bfloat16 precision in round-to-nearest-even mode and
* populates both halves of \p ppu_bfloat162 with converted value.
* \param[in] a - float. Is only being read. 
*
* \returns ppu_bfloat162
* - The \p ppu_bfloat162 value with both halves equal to the converted ppu_bfloat16
* precision number.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __float2bfloat162_rn(const float a);
/**

* \brief Converts both input floats to ppu_bfloat16 precision in round-to-nearest-even
* mode and returns \p ppu_bfloat162 with converted values.
*
* \details Converts both input floats to ppu_bfloat16 precision in round-to-nearest-even mode
* and combines the results into one \p ppu_bfloat162 number. Low 16 bits of the return
* value correspond to the input \p a, high 16 bits correspond to the input \p
* b.
* \param[in] a - float. Is only being read. 
* \param[in] b - float. Is only being read. 
* 
* \returns ppu_bfloat162
* - The \p ppu_bfloat162 value with corresponding halves equal to the
* converted input floats.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __floats2bfloat162_rn(const float a, const float b);
/**

* \brief Converts low 16 bits of \p ppu_bfloat162 to float and returns the result
* 
* \details Converts low 16 bits of \p ppu_bfloat162 input \p a to 32-bit floating-point number
* and returns the result.
* \param[in] a - ppu_bfloat162. Is only being read. 
* 
* \returns float
* - The low 16 bits of \p a converted to float.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ float __low2float(const __ppu_bfloat162 a);
/**

* \brief Converts high 16 bits of \p ppu_bfloat162 to float and returns the result
* 
* \details Converts high 16 bits of \p ppu_bfloat162 input \p a to 32-bit floating-point number
* and returns the result.
* \param[in] a - ppu_bfloat162. Is only being read. 
* 
* \returns float
* - The high 16 bits of \p a converted to float.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ float __high2float(const __ppu_bfloat162 a);
/**

* \brief Converts both components of float2 number to ppu_bfloat16 precision in
* round-to-nearest-even mode and returns \p ppu_bfloat162 with converted values.
* 
* \details Converts both components of float2 to ppu_bfloat16 precision in round-to-nearest-even
* mode and combines the results into one \p ppu_bfloat162 number. Low 16 bits of the
* return value correspond to \p a.x and high 16 bits of the return value
* correspond to \p a.y.
* \param[in] a - float2. Is only being read. 
*  
* \returns ppu_bfloat162
* - The \p ppu_bfloat162 which has corresponding halves equal to the
* converted float2 components.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __float22bfloat162_rn(const float2 a);
/**

* \brief Converts both halves of \p ppu_bfloat162 to float2 and returns the result.
* 
* \details Converts both halves of \p ppu_bfloat162 input \p a to float2 and returns the
* result.
* \param[in] a - ppu_bfloat162. Is only being read. 
* 
* \returns float2
* - \p a converted to float2.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ float2 __bfloat1622float2(const __ppu_bfloat162 a);
/**

* \brief Convert a ppu_bfloat16 to a signed char in round-towards-zero mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed
* char in round-towards-zero mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns signed char
* - \p h converted to a signed char. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ signed char __bfloat162char_rz(const __ppu_bfloat16 h);
/**

* \brief Convert a ppu_bfloat16 to an unsigned char in round-towards-zero mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned
* char in round-towards-zero mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned char
* - \p h converted to an unsigned char. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned char __bfloat162uchar_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
/**

* \brief Convert a ppu_bfloat16 to a signed integer in round-to-nearest-even mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed integer in
* round-to-nearest-even mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns int
* - \p h converted to a signed integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ int __bfloat162int_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
/**

* \brief Convert a ppu_bfloat16 to a signed integer in round-towards-zero mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed integer in
* round-towards-zero mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns int
* - \p h converted to a signed integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ int __bfloat162int_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
/**

* \brief Convert a ppu_bfloat16 to a signed integer in round-down mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed integer in
* round-down mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns int
* - \p h converted to a signed integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ int __bfloat162int_rd(const __ppu_bfloat16 h);
/**

* \brief Convert a ppu_bfloat16 to a signed integer in round-up mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed integer in
* round-up mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns int
* - \p h converted to a signed integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ int __bfloat162int_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
/**

* \brief Convert a signed integer to a ppu_bfloat16 in round-to-nearest-even mode.
* 
* \details Convert the signed integer value \p i to a ppu_bfloat16 floating-point
* value in round-to-nearest-even mode.
* \param[in] i - int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_rn(const int i);
#if defined(__HGGCCC__)
/**

* \brief Convert a signed integer to a ppu_bfloat16 in round-towards-zero mode.
* 
* \details Convert the signed integer value \p i to a ppu_bfloat16 floating-point
* value in round-towards-zero mode.
* \param[in] i - int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_rz(const int i);
/**

* \brief Convert a signed integer to a ppu_bfloat16 in round-down mode.
* 
* \details Convert the signed integer value \p i to a ppu_bfloat16 floating-point
* value in round-down mode.
* \param[in] i - int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_rd(const int i);
/**

* \brief Convert a signed integer to a ppu_bfloat16 in round-up mode.
* 
* \details Convert the signed integer value \p i to a ppu_bfloat16 floating-point
* value in round-up mode.
* \param[in] i - int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __int2bfloat16_ru(const int i);

/**

* \brief Convert a ppu_bfloat16 to a signed short integer in round-to-nearest-even
* mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed short
* integer in round-to-nearest-even mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns short int
* - \p h converted to a signed short integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ short int __bfloat162short_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
/**

* \brief Convert a ppu_bfloat16 to a signed short integer in round-towards-zero mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed short
* integer in round-towards-zero mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns short int
* - \p h converted to a signed short integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ short int __bfloat162short_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
/**

* \brief Convert a ppu_bfloat16 to a signed short integer in round-down mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed short
* integer in round-down mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns short int
* - \p h converted to a signed short integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ short int __bfloat162short_rd(const __ppu_bfloat16 h);
/**

* \brief Convert a ppu_bfloat16 to a signed short integer in round-up mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed short
* integer in round-up mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns short int
* - \p h converted to a signed short integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ short int __bfloat162short_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
/**

* \brief Convert a signed short integer to a ppu_bfloat16 in round-to-nearest-even
* mode.
* 
* \details Convert the signed short integer value \p i to a ppu_bfloat16 floating-point
* value in round-to-nearest-even mode.
* \param[in] i - short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_rn(const short int i);
#if defined(__HGGCCC__)
/**

* \brief Convert a signed short integer to a ppu_bfloat16 in round-towards-zero mode.
* 
* \details Convert the signed short integer value \p i to a ppu_bfloat16 floating-point
* value in round-towards-zero mode.
* \param[in] i - short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_rz(const short int i);
/**

* \brief Convert a signed short integer to a ppu_bfloat16 in round-down mode.
* 
* \details Convert the signed short integer value \p i to a ppu_bfloat16 floating-point
* value in round-down mode.
* \param[in] i - short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_rd(const short int i);
/**

* \brief Convert a signed short integer to a ppu_bfloat16 in round-up mode.
* 
* \details Convert the signed short integer value \p i to a ppu_bfloat16 floating-point
* value in round-up mode.
* \param[in] i - short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __short2bfloat16_ru(const short int i);
/**

* \brief Convert a ppu_bfloat16 to an unsigned integer in round-to-nearest-even mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned integer
* in round-to-nearest-even mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned int
* - \p h converted to an unsigned integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ unsigned int __bfloat162uint_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

/**

* \brief Convert a ppu_bfloat16 to an unsigned integer in round-towards-zero mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned integer
* in round-towards-zero mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned int
* - \p h converted to an unsigned integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned int __bfloat162uint_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
/**

* \brief Convert a ppu_bfloat16 to an unsigned integer in round-down mode.
*
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned integer
* in round-down mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
*
* \returns unsigned int
* - \p h converted to an unsigned integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ unsigned int __bfloat162uint_rd(const __ppu_bfloat16 h);
/**

* \brief Convert a ppu_bfloat16 to an unsigned integer in round-up mode.
*
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned integer
* in round-up mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
*
* \returns unsigned int
* - \p h converted to an unsigned integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ unsigned int __bfloat162uint_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

/**

* \brief Convert an unsigned integer to a ppu_bfloat16 in round-to-nearest-even mode.
* 
* \details Convert the unsigned integer value \p i to a ppu_bfloat16 floating-point
* value in round-to-nearest-even mode.
* \param[in] i - unsigned int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_rn(const unsigned int i);
#if defined(__HGGCCC__)
/**

* \brief Convert an unsigned integer to a ppu_bfloat16 in round-towards-zero mode.
* 
* \details Convert the unsigned integer value \p i to a ppu_bfloat16 floating-point
* value in round-towards-zero mode.
* \param[in] i - unsigned int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16.  
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_rz(const unsigned int i);
/**

* \brief Convert an unsigned integer to a ppu_bfloat16 in round-down mode.
* 
* \details Convert the unsigned integer value \p i to a ppu_bfloat16 floating-point
* value in round-down mode.
* \param[in] i - unsigned int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_rd(const unsigned int i);
/**

* \brief Convert an unsigned integer to a ppu_bfloat16 in round-up mode.
* 
* \details Convert the unsigned integer value \p i to a ppu_bfloat16 floating-point
* value in round-up mode.
* \param[in] i - unsigned int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __uint2bfloat16_ru(const unsigned int i);

/**

* \brief Convert a ppu_bfloat16 to an unsigned short integer in round-to-nearest-even
* mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned short
* integer in round-to-nearest-even mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned short int
* - \p h converted to an unsigned short integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ unsigned short int __bfloat162ushort_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

/**

* \brief Convert a ppu_bfloat16 to an unsigned short integer in round-towards-zero
* mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned short
* integer in round-towards-zero mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned short int
* - \p h converted to an unsigned short integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned short int __bfloat162ushort_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
/**

* \brief Convert a ppu_bfloat16 to an unsigned short integer in round-down mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned short
* integer in round-down mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned short int
* - \p h converted to an unsigned short integer. 
*/
__HGGC_BF16_DECL__ unsigned short int __bfloat162ushort_rd(const __ppu_bfloat16 h);
/**

* \brief Convert a ppu_bfloat16 to an unsigned short integer in round-up mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned short
* integer in round-up mode. NaN inputs are converted to 0.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned short int
* - \p h converted to an unsigned short integer. 
*/
__HGGC_BF16_DECL__ unsigned short int __bfloat162ushort_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

/**

* \brief Convert an unsigned short integer to a ppu_bfloat16 in round-to-nearest-even
* mode.
* 
* \details Convert the unsigned short integer value \p i to a ppu_bfloat16 floating-point
* value in round-to-nearest-even mode.
* \param[in] i - unsigned short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_rn(const unsigned short int i);
#if defined(__HGGCCC__)
/**

* \brief Convert an unsigned short integer to a ppu_bfloat16 in round-towards-zero
* mode.
* 
* \details Convert the unsigned short integer value \p i to a ppu_bfloat16 floating-point
* value in round-towards-zero mode.
* \param[in] i - unsigned short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_rz(const unsigned short int i);
/**

* \brief Convert an unsigned short integer to a ppu_bfloat16 in round-down mode.
* 
* \details Convert the unsigned short integer value \p i to a ppu_bfloat16 floating-point
* value in round-down mode.
* \param[in] i - unsigned short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_rd(const unsigned short int i);
/**

* \brief Convert an unsigned short integer to a ppu_bfloat16 in round-up mode.
* 
* \details Convert the unsigned short integer value \p i to a ppu_bfloat16 floating-point
* value in round-up mode.
* \param[in] i - unsigned short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ushort2bfloat16_ru(const unsigned short int i);
/**

* \brief Convert a ppu_bfloat16 to an unsigned 64-bit integer in round-to-nearest-even
* mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned 64-bit
* integer in round-to-nearest-even mode. NaN inputs return 0x8000000000000000.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned long long int
* - \p h converted to an unsigned 64-bit integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ unsigned long long int __bfloat162ull_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */

/**

* \brief Convert a ppu_bfloat16 to an unsigned 64-bit integer in round-towards-zero
* mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned 64-bit
* integer in round-towards-zero mode. NaN inputs return 0x8000000000000000.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned long long int
* - \p h converted to an unsigned 64-bit integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned long long int __bfloat162ull_rz(const __ppu_bfloat16 h);
/**

* \brief Vector function, combines two \p ppu_bfloat16 numbers into one \p ppu_bfloat162 number.
* 
* \details Combines two input \p ppu_bfloat16 number \p x and \p y into one \p ppu_bfloat162 number.
* Input \p x is stored in low 16 bits of the return value, input \p y is stored
* in high 16 bits of the return value.
* \param[in] x - ppu_bfloat16. Is only being read. 
* \param[in] y - ppu_bfloat16. Is only being read. 
* 
* \returns __ppu_bfloat162
* - The \p __ppu_bfloat162 vector with one half equal to \p x and the other to \p y. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 make_bfloat162(const __ppu_bfloat16 x, const __ppu_bfloat16 y);
#if defined(__HGGCCC__)
/**

* \brief Convert a ppu_bfloat16 to an unsigned 64-bit integer in round-down mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned 64-bit
* integer in round-down mode. NaN inputs return 0x8000000000000000.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned long long int
* - \p h converted to an unsigned 64-bit integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ unsigned long long int __bfloat162ull_rd(const __ppu_bfloat16 h);
/**

* \brief Convert a ppu_bfloat16 to an unsigned 64-bit integer in round-up mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to an unsigned 64-bit
* integer in round-up mode. NaN inputs return 0x8000000000000000.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned long long int
* - \p h converted to an unsigned 64-bit integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ unsigned long long int __bfloat162ull_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
/**

* \brief Convert an unsigned 64-bit integer to a ppu_bfloat16 in round-to-nearest-even
* mode.
* 
* \details Convert the unsigned 64-bit integer value \p i to a ppu_bfloat16 floating-point
* value in round-to-nearest-even mode.
* \param[in] i - unsigned long long int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_rn(const unsigned long long int i);
#if defined(__HGGCCC__)
/**

* \brief Convert an unsigned 64-bit integer to a ppu_bfloat16 in round-towards-zero
* mode.
* 
* \details Convert the unsigned 64-bit integer value \p i to a ppu_bfloat16 floating-point
* value in round-towards-zero mode.
* \param[in] i - unsigned long long int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_rz(const unsigned long long int i);
/**

* \brief Convert an unsigned 64-bit integer to a ppu_bfloat16 in round-down mode.
* 
* \details Convert the unsigned 64-bit integer value \p i to a ppu_bfloat16 floating-point
* value in round-down mode.
* \param[in] i - unsigned long long int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16.  
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_rd(const unsigned long long int i);
/**

* \brief Convert an unsigned 64-bit integer to a ppu_bfloat16 in round-up mode.
* 
* \details Convert the unsigned 64-bit integer value \p i to a ppu_bfloat16 floating-point
* value in round-up mode.
* \param[in] i - unsigned long long int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ull2bfloat16_ru(const unsigned long long int i);
/**

* \brief Convert a ppu_bfloat16 to a signed 64-bit integer in round-to-nearest-even
* mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed 64-bit
* integer in round-to-nearest-even mode. NaN inputs return a long long int with hex value of 0x8000000000000000.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns long long int
* - \p h converted to a signed 64-bit integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ long long int __bfloat162ll_rn(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
/**

* \brief Convert a ppu_bfloat16 to a signed 64-bit integer in round-towards-zero mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed 64-bit
* integer in round-towards-zero mode. NaN inputs return a long long int with hex value of 0x8000000000000000.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns long long int
* - \p h converted to a signed 64-bit integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ long long int __bfloat162ll_rz(const __ppu_bfloat16 h);
#if defined(__HGGCCC__)
/**

* \brief Convert a ppu_bfloat16 to a signed 64-bit integer in round-down mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed 64-bit
* integer in round-down mode. NaN inputs return a long long int with hex value of 0x8000000000000000.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns long long int
* - \p h converted to a signed 64-bit integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ long long int __bfloat162ll_rd(const __ppu_bfloat16 h);
/**

* \brief Convert a ppu_bfloat16 to a signed 64-bit integer in round-up mode.
* 
* \details Convert the ppu_bfloat16 floating-point value \p h to a signed 64-bit
* integer in round-up mode. NaN inputs return a long long int with hex value of 0x8000000000000000.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns long long int
* - \p h converted to a signed 64-bit integer. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ long long int __bfloat162ll_ru(const __ppu_bfloat16 h);
#endif /* defined(__HGGCCC__) */
/**

* \brief Convert a signed 64-bit integer to a ppu_bfloat16 in round-to-nearest-even
* mode.
* 
* \details Convert the signed 64-bit integer value \p i to a ppu_bfloat16 floating-point
* value in round-to-nearest-even mode.
* \param[in] i - long long int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_rn(const long long int i);
#if defined(__HGGCCC__)
/**

* \brief Convert a signed 64-bit integer to a ppu_bfloat16 in round-towards-zero mode.
* 
* \details Convert the signed 64-bit integer value \p i to a ppu_bfloat16 floating-point
* value in round-towards-zero mode.
* \param[in] i - long long int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_rz(const long long int i);
/**

* \brief Convert a signed 64-bit integer to a ppu_bfloat16 in round-down mode.
* 
* \details Convert the signed 64-bit integer value \p i to a ppu_bfloat16 floating-point
* value in round-down mode.
* \param[in] i - long long int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_rd(const long long int i);
/**

* \brief Convert a signed 64-bit integer to a ppu_bfloat16 in round-up mode.
* 
* \details Convert the signed 64-bit integer value \p i to a ppu_bfloat16 floating-point
* value in round-up mode.
* \param[in] i - long long int. Is only being read. 
* 
* \returns ppu_bfloat16
* - \p i converted to ppu_bfloat16. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ll2bfloat16_ru(const long long int i);

/**

* \brief Truncate input argument to the integral part.
* 
* \details Round \p h to the nearest integer value that does not exceed \p h in
* magnitude.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns ppu_bfloat16
* - The truncated integer value. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 htrunc(const __ppu_bfloat16 h);
/**

* \brief Calculate ceiling of the input argument.
* 
* \details Compute the smallest integer value not less than \p h.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns ppu_bfloat16
* - The smallest integer value not less than \p h. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hceil(const __ppu_bfloat16 h);
/**

* \brief Calculate the largest integer less than or equal to \p h.
* 
* \details Calculate the largest integer value which is less than or equal to \p h.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns ppu_bfloat16
* - The largest integer value which is less than or equal to \p h. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hfloor(const __ppu_bfloat16 h);
/**

* \brief Round input to nearest integer value in ppu_bfloat16 floating-point
* number.
* 
* \details Round \p h to the nearest integer value in ppu_bfloat16 floating-point
* format, with bfloat16way cases rounded to the nearest even integer value.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns ppu_bfloat16
* - The nearest integer to \p h. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hrint(const __ppu_bfloat16 h);

/**

* \brief Truncate \p ppu_bfloat162 vector input argument to the integral part.
* 
* \details Round each component of vector \p h to the nearest integer value that does
* not exceed \p h in magnitude.
* \param[in] h - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The truncated \p h. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2trunc(const __ppu_bfloat162 h);
/**

* \brief Calculate \p ppu_bfloat162 vector ceiling of the input argument.
* 
* \details For each component of vector \p h compute the smallest integer value not less
* than \p h.
* \param[in] h - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The vector of smallest integers not less than \p h. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2ceil(const __ppu_bfloat162 h);
/**

* \brief Calculate the largest integer less than or equal to \p h.
* 
* \details For each component of vector \p h calculate the largest integer value which
* is less than or equal to \p h.
* \param[in] h - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The vector of largest integers which is less than or equal to \p h. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2floor(const __ppu_bfloat162 h);
/**

* \brief Round input to nearest integer value in ppu_bfloat16 floating-point
* number.
* 
* \details Round each component of \p ppu_bfloat162 vector \p h to the nearest integer value in
* ppu_bfloat16 floating-point format, with bfloat16way cases rounded to the
* nearest even integer value.
* \param[in] h - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The vector of rounded integer values. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2rint(const __ppu_bfloat162 h);
#endif /* defined(__HGGCCC__) */
/**

* \brief Returns \p ppu_bfloat162 with both halves equal to the input value.
* 
* \details Returns \p ppu_bfloat162 number with both halves equal to the input \p a \p ppu_bfloat16
* number.
* \param[in] a - ppu_bfloat16. Is only being read. 
* 
* \returns ppu_bfloat162
* - The vector which has both its halves equal to the input \p a. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __bfloat162bfloat162(const __ppu_bfloat16 a);
/**

* \brief Swaps both halves of the \p ppu_bfloat162 input.
* 
* \details Swaps both halves of the \p ppu_bfloat162 input and returns a new \p ppu_bfloat162 number
* with swapped halves.
* \param[in] a - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - \p a with its halves being swapped. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __lowhigh2highlow(const __ppu_bfloat162 a);
/**

* \brief Extracts low 16 bits from each of the two \p ppu_bfloat162 inputs and combines
* into one \p ppu_bfloat162 number. 
* 
* \details Extracts low 16 bits from each of the two \p ppu_bfloat162 inputs and combines into
* one \p ppu_bfloat162 number. Low 16 bits from input \p a is stored in low 16 bits of
* the return value, low 16 bits from input \p b is stored in high 16 bits of
* the return value. 
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The low 16 bits of \p a and of \p b. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __lows2bfloat162(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Extracts high 16 bits from each of the two \p ppu_bfloat162 inputs and
* combines into one \p ppu_bfloat162 number.
* 
* \details Extracts high 16 bits from each of the two \p ppu_bfloat162 inputs and combines into
* one \p ppu_bfloat162 number. High 16 bits from input \p a is stored in low 16 bits of
* the return value, high 16 bits from input \p b is stored in high 16 bits of
* the return value.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The high 16 bits of \p a and of \p b. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __highs2bfloat162(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Returns high 16 bits of \p ppu_bfloat162 input.
*
* \details Returns high 16 bits of \p ppu_bfloat162 input \p a.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat16
* - The high 16 bits of the input. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __high2bfloat16(const __ppu_bfloat162 a);
/**

* \brief Returns low 16 bits of \p ppu_bfloat162 input.
*
* \details Returns low 16 bits of \p ppu_bfloat162 input \p a.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat16
* - Returns \p ppu_bfloat16 which contains low 16 bits of the input \p a. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __low2bfloat16(const __ppu_bfloat162 a);
/**

* \brief Checks if the input \p ppu_bfloat16 number is infinite.
* 
* \details Checks if the input \p ppu_bfloat16 number \p a is infinite. 
* \param[in] a - ppu_bfloat16. Is only being read. 
* 
* \returns int 
* - -1 iff \p a is equal to negative infinity, 
* - 1 iff \p a is equal to positive infinity, 
* - 0 otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ int __hisinf(const __ppu_bfloat16 a);
/**

* \brief Combines two \p ppu_bfloat16 numbers into one \p ppu_bfloat162 number.
* 
* \details Combines two input \p ppu_bfloat16 number \p a and \p b into one \p ppu_bfloat162 number.
* Input \p a is stored in low 16 bits of the return value, input \p b is stored
* in high 16 bits of the return value.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
* 
* \returns ppu_bfloat162
* - The ppu_bfloat162 with one ppu_bfloat16 equal to \p a and the other to \p b. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __halves2bfloat162(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Extracts low 16 bits from \p ppu_bfloat162 input.
* 
* \details Extracts low 16 bits from \p ppu_bfloat162 input \p a and returns a new \p ppu_bfloat162
* number which has both halves equal to the extracted bits.
* \param[in] a - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The ppu_bfloat162 with both halves equal to the low 16 bits of the input. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __low2bfloat162(const __ppu_bfloat162 a);
/**

* \brief Extracts high 16 bits from \p ppu_bfloat162 input.
* 
* \details Extracts high 16 bits from \p ppu_bfloat162 input \p a and returns a new \p ppu_bfloat162
* number which has both halves equal to the extracted bits.
* \param[in] a - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The ppu_bfloat162 with both halves equal to the high 16 bits of the input. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __high2bfloat162(const __ppu_bfloat162 a);

/**

* \brief Reinterprets bits in a \p ppu_bfloat16 as a signed short integer.
* 
* \details Reinterprets the bits in the ppu_bfloat16 floating-point number \p h
* as a signed short integer. 
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns short int
* - The reinterpreted value. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ short int __bfloat16_as_short(const __ppu_bfloat16 h);
/**

* \brief Reinterprets bits in a \p ppu_bfloat16 as an unsigned short integer.
* 
* \details Reinterprets the bits in the ppu_bfloat16 floating-point \p h
* as an unsigned short number.
* \param[in] h - ppu_bfloat16. Is only being read. 
* 
* \returns unsigned short int
* - The reinterpreted value.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ unsigned short int __bfloat16_as_ushort(const __ppu_bfloat16 h);
/**

* \brief Reinterprets bits in a signed short integer as a \p ppu_bfloat16.
* 
* \details Reinterprets the bits in the signed short integer \p i as a
* ppu_bfloat16 floating-point number.
* \param[in] i - short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - The reinterpreted value.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __short_as_bfloat16(const short int i);
/**

* \brief Reinterprets bits in an unsigned short integer as a \p ppu_bfloat16.
* 
* \details Reinterprets the bits in the unsigned short integer \p i as a
* ppu_bfloat16 floating-point number.
* \param[in] i - unsigned short int. Is only being read. 
* 
* \returns ppu_bfloat16
* - The reinterpreted value.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __ushort_as_bfloat16(const unsigned short int i);

#if defined(__HGGCCC__)

#if !defined warpSize && !defined __local_warpSize
#define warpSize    32
#define __local_warpSize
#endif

/**

* \brief Exchange a variable between threads within a warp. Direct copy from indexed thread. 
* 
* \details Returns the value of var held by the thread whose ID is given by delta. 
* If width is less than warpSize then each subsection of the warp behaves as a separate 
* entity with a starting logical thread ID of 0. If delta is outside the range [0:width-1], 
* the value returned corresponds to the value of var held by the delta modulo width (i.e. 
* within the same subsection). width must have a value which is a power of 2; 
* results are undefined if width is not a power of 2, or is a number greater than 
* warpSize. 
* \param[in] mask - unsigned int. Is only being read. 
* \param[in] var - ppu_bfloat162. Is only being read. 
* \param[in] delta - int. Is only being read. 
* \param[in] width - int. Is only being read. 
* 
* \returns Returns the 4-byte word referenced by var from the source thread ID as ppu_bfloat162. 
* If the source thread ID is out of range or the source thread has exited, the calling thread's own var is returned. 
* \note_ref_guide_warp_shuffle
* \internal
* \exception-guarantee no-throw guarantee
* \behavior not reentrant, not thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_sync(const unsigned mask, const __ppu_bfloat162 var, const int delta, const int width = warpSize);
/**

* \brief Exchange a variable between threads within a warp. Copy from a thread with lower ID relative to the caller. 
* 
* \details Calculates a source thread ID by subtracting delta from the caller's lane ID. 
* The value of var held by the resulting lane ID is returned: in effect, var is shifted up 
* the warp by delta threads. If width is less than warpSize then each subsection of the warp 
* behaves as a separate entity with a starting logical thread ID of 0. The source thread index 
* will not wrap around the value of width, so effectively the lower delta threads will be unchanged. 
* width must have a value which is a power of 2; results are undefined if width is not a power of 2, 
* or is a number greater than warpSize. 
* \param[in] mask - unsigned int. Is only being read. 
* \param[in] var - ppu_bfloat162. Is only being read. 
* \param[in] delta - int. Is only being read. 
* \param[in] width - int. Is only being read. 
* 
* \returns Returns the 4-byte word referenced by var from the source thread ID as ppu_bfloat162. 
* If the source thread ID is out of range or the source thread has exited, the calling thread's own var is returned. 
* \note_ref_guide_warp_shuffle
* \internal
* \exception-guarantee no-throw guarantee
* \behavior not reentrant, not thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_up_sync(const unsigned mask, const __ppu_bfloat162 var, const unsigned int delta, const int width = warpSize);
/**

* \brief Exchange a variable between threads within a warp. Copy from a thread with higher ID relative to the caller. 
* 
* \details Calculates a source thread ID by adding delta to the caller's thread ID. 
* The value of var held by the resulting thread ID is returned: this has the effect 
* of shifting var down the warp by delta threads. If width is less than warpSize then 
* each subsection of the warp behaves as a separate entity with a starting logical 
* thread ID of 0. As for __shfl_up_sync(), the ID number of the source thread 
* will not wrap around the value of width and so the upper delta threads 
* will remain unchanged. 
* \param[in] mask - unsigned int. Is only being read. 
* \param[in] var - ppu_bfloat162. Is only being read. 
* \param[in] delta - int. Is only being read. 
* \param[in] width - int. Is only being read. 
* 
* \returns Returns the 4-byte word referenced by var from the source thread ID as ppu_bfloat162. 
* If the source thread ID is out of range or the source thread has exited, the calling thread's own var is returned. 
* \note_ref_guide_warp_shuffle
* \internal
* \exception-guarantee no-throw guarantee
* \behavior not reentrant, not thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_down_sync(const unsigned mask, const __ppu_bfloat162 var, const unsigned int delta, const int width = warpSize);
/**

* \brief Exchange a variable between threads within a warp. Copy from a thread based on bitwise XOR of own thread ID. 
* 
* \details Calculates a source thread ID by performing a bitwise XOR of the caller's thread ID with mask: 
* the value of var held by the resulting thread ID is returned. If width is less than warpSize then each 
* group of width consecutive threads are able to access elements from earlier groups of threads, 
* however if they attempt to access elements from later groups of threads their own value of var 
* will be returned. This mode implements a butterfly addressing pattern such as is used in tree 
* reduction and broadcast. 
* \param[in] mask - unsigned int. Is only being read. 
* \param[in] var - ppu_bfloat162. Is only being read. 
* \param[in] delta - int. Is only being read. 
* \param[in] width - int. Is only being read. 
* 
* \returns Returns the 4-byte word referenced by var from the source thread ID as ppu_bfloat162. 
* If the source thread ID is out of range or the source thread has exited, the calling thread's own var is returned. 
* \note_ref_guide_warp_shuffle
* \internal
* \exception-guarantee no-throw guarantee
* \behavior not reentrant, not thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __shfl_xor_sync(const unsigned mask, const __ppu_bfloat162 var, const int delta, const int width = warpSize);
/**

* \brief Exchange a variable between threads within a warp. Direct copy from indexed thread. 
* 
* \details Returns the value of var held by the thread whose ID is given by delta. 
* If width is less than warpSize then each subsection of the warp behaves as a separate 
* entity with a starting logical thread ID of 0. If delta is outside the range [0:width-1], 
* the value returned corresponds to the value of var held by the delta modulo width (i.e. 
* within the same subsection). width must have a value which is a power of 2; 
* results are undefined if width is not a power of 2, or is a number greater than 
* warpSize. 
* \param[in] mask - unsigned int. Is only being read. 
* \param[in] var - ppu_bfloat16. Is only being read. 
* \param[in] delta - int. Is only being read. 
* \param[in] width - int. Is only being read. 
* 
* \returns Returns the 2-byte word referenced by var from the source thread ID as ppu_bfloat16. 
* If the source thread ID is out of range or the source thread has exited, the calling thread's own var is returned. 
* \note_ref_guide_warp_shuffle
* \internal
* \exception-guarantee no-throw guarantee
* \behavior not reentrant, not thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_sync(const unsigned mask, const __ppu_bfloat16 var, const int delta, const int width = warpSize);
/**

* \brief Exchange a variable between threads within a warp. Copy from a thread with lower ID relative to the caller. 
* \details Calculates a source thread ID by subtracting delta from the caller's lane ID. 
* The value of var held by the resulting lane ID is returned: in effect, var is shifted up 
* the warp by delta threads. If width is less than warpSize then each subsection of the warp 
* behaves as a separate entity with a starting logical thread ID of 0. The source thread index 
* will not wrap around the value of width, so effectively the lower delta threads will be unchanged. 
* width must have a value which is a power of 2; results are undefined if width is not a power of 2, 
* or is a number greater than warpSize. 
* \param[in] mask - unsigned int. Is only being read. 
* \param[in] var - ppu_bfloat16. Is only being read. 
* \param[in] delta - int. Is only being read. 
* \param[in] width - int. Is only being read. 
* 
* \returns Returns the 2-byte word referenced by var from the source thread ID as ppu_bfloat16. 
* If the source thread ID is out of range or the source thread has exited, the calling thread's own var is returned. 
* \note_ref_guide_warp_shuffle
* \internal
* \exception-guarantee no-throw guarantee
* \behavior not reentrant, not thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_up_sync(const unsigned mask, const __ppu_bfloat16 var, const unsigned int delta, const int width = warpSize);
/**

* \brief Exchange a variable between threads within a warp. Copy from a thread with higher ID relative to the caller. 
* 
* \details Calculates a source thread ID by adding delta to the caller's thread ID. 
* The value of var held by the resulting thread ID is returned: this has the effect 
* of shifting var down the warp by delta threads. If width is less than warpSize then 
* each subsection of the warp behaves as a separate entity with a starting logical 
* thread ID of 0. As for __shfl_up_sync(), the ID number of the source thread 
* will not wrap around the value of width and so the upper delta threads 
* will remain unchanged. 
* \param[in] mask - unsigned int. Is only being read. 
* \param[in] var - ppu_bfloat16. Is only being read. 
* \param[in] delta - int. Is only being read. 
* \param[in] width - int. Is only being read. 
* 
* \returns Returns the 2-byte word referenced by var from the source thread ID as ppu_bfloat16. 
* If the source thread ID is out of range or the source thread has exited, the calling thread's own var is returned. 
* \note_ref_guide_warp_shuffle
* \internal
* \exception-guarantee no-throw guarantee
* \behavior not reentrant, not thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_down_sync(const unsigned mask, const __ppu_bfloat16 var, const unsigned int delta, const int width = warpSize);
/**

* \brief Exchange a variable between threads within a warp. Copy from a thread based on bitwise XOR of own thread ID. 
* 
* \details Calculates a source thread ID by performing a bitwise XOR of the caller's thread ID with mask: 
* the value of var held by the resulting thread ID is returned. If width is less than warpSize then each 
* group of width consecutive threads are able to access elements from earlier groups of threads, 
* however if they attempt to access elements from later groups of threads their own value of var 
* will be returned. This mode implements a butterfly addressing pattern such as is used in tree 
* reduction and broadcast. 
* \param[in] mask - unsigned int. Is only being read. 
* \param[in] var - ppu_bfloat16. Is only being read. 
* \param[in] delta - int. Is only being read. 
* \param[in] width - int. Is only being read. 
* 
* \returns Returns the 2-byte word referenced by var from the source thread ID as ppu_bfloat16. 
* If the source thread ID is out of range or the source thread has exited, the calling thread's own var is returned. 
* \note_ref_guide_warp_shuffle
* \internal
* \exception-guarantee no-throw guarantee
* \behavior not reentrant, not thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __shfl_xor_sync(const unsigned mask, const __ppu_bfloat16 var, const int delta, const int width = warpSize);
#endif /* defined(__HGGCCC__) */

#if defined(__HGGCCC__)
#if defined(__local_warpSize)
#undef warpSize
#undef __local_warpSize
#endif

/**

* \brief Generates a `ld.global.nc` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldg(const  __ppu_bfloat162 *const ptr);
/**

* \brief Generates a `ld.global.nc` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldg(const __ppu_bfloat16 *const ptr);
/**

* \brief Generates a `ld.global.cg` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldcg(const  __ppu_bfloat162 *const ptr);
/**

* \brief Generates a `ld.global.cg` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldcg(const __ppu_bfloat16 *const ptr);
/**

* \brief Generates a `ld.global.ca` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldca(const  __ppu_bfloat162 *const ptr);
/**

* \brief Generates a `ld.global.ca` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldca(const __ppu_bfloat16 *const ptr);
/**

* \brief Generates a `ld.global.cs` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldcs(const  __ppu_bfloat162 *const ptr);
/**

* \brief Generates a `ld.global.cs` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldcs(const __ppu_bfloat16 *const ptr);
/**

* \brief Generates a `ld.global.lu` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldlu(const  __ppu_bfloat162 *const ptr);
/**

* \brief Generates a `ld.global.lu` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldlu(const __ppu_bfloat16 *const ptr);
/**

* \brief Generates a `ld.global.cv` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __ldcv(const  __ppu_bfloat162 *const ptr);
/**

* \brief Generates a `ld.global.cv` load instruction.
* \param[in] ptr - memory location
* \returns The value pointed by `ptr`
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __ldcv(const __ppu_bfloat16 *const ptr);

/**

* \brief Generates a `st.global.wb` store instruction.
* \param[out] ptr - memory location
* \param[in] value - the value to be stored
*/
__HGGC_BF16_DECL__ void __stwb(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value);
/**

* \brief Generates a `st.global.wb` store instruction.
* \param[out] ptr - memory location
* \param[in] value - the value to be stored
*/
__HGGC_BF16_DECL__ void __stwb(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value);
/**

* \brief Generates a `st.global.cg` store instruction.
* \param[out] ptr - memory location
* \param[in] value - the value to be stored
*/
__HGGC_BF16_DECL__ void __stcg(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value);
/**

* \brief Generates a `st.global.cg` store instruction.
* \param[out] ptr - memory location
* \param[in] value - the value to be stored
*/
__HGGC_BF16_DECL__ void __stcg(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value);
/**

* \brief Generates a `st.global.cs` store instruction.
* \param[out] ptr - memory location
* \param[in] value - the value to be stored
*/
__HGGC_BF16_DECL__ void __stcs(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value);
/**

* \brief Generates a `st.global.cs` store instruction.
* \param[out] ptr - memory location
* \param[in] value - the value to be stored
*/
__HGGC_BF16_DECL__ void __stcs(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value);
/**

* \brief Generates a `st.global.wt` store instruction.
* \param[out] ptr - memory location
* \param[in] value - the value to be stored
*/
__HGGC_BF16_DECL__ void __stwt(__ppu_bfloat162 *const ptr, const __ppu_bfloat162 value);
/**

* \brief Generates a `st.global.wt` store instruction.
* \param[out] ptr - memory location
* \param[in] value - the value to be stored
*/
__HGGC_BF16_DECL__ void __stwt(__ppu_bfloat16 *const ptr, const __ppu_bfloat16 value);

#endif /* defined(__HGGCCC__) */

/**

* \brief Performs ppu_bfloat162 vector if-equal comparison.
* 
* \details Performs \p ppu_bfloat162 vector if-equal comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The vector result of if-equal comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __heq2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector not-equal comparison.
* 
* \details Performs \p ppu_bfloat162 vector not-equal comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The vector result of not-equal comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hne2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector less-equal comparison.
*
* \details Performs \p ppu_bfloat162 vector less-equal comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The \p ppu_bfloat162 result of less-equal comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hle2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector greater-equal comparison.
*
* \details Performs \p ppu_bfloat162 vector greater-equal comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The vector result of greater-equal comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hge2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector less-than comparison.
*
* \details Performs \p ppu_bfloat162 vector less-than comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The ppu_bfloat162 vector result of less-than comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hlt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector greater-than comparison.
* 
* \details Performs \p ppu_bfloat162 vector greater-than comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The vector result of greater-than comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hgt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered if-equal comparison.
* 
* \details Performs \p ppu_bfloat162 vector if-equal comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The vector result of unordered if-equal comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hequ2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered not-equal comparison.
*
* \details Performs \p ppu_bfloat162 vector not-equal comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The vector result of unordered not-equal comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hneu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered less-equal comparison.
*
* Performs \p ppu_bfloat162 vector less-equal comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The vector result of unordered less-equal comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hleu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered greater-equal comparison.
*
* \details Performs \p ppu_bfloat162 vector greater-equal comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The \p ppu_bfloat162 vector result of unordered greater-equal comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hgeu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered less-than comparison.
*
* \details Performs \p ppu_bfloat162 vector less-than comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The vector result of unordered less-than comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hltu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered greater-than comparison.
*
* \details Performs \p ppu_bfloat162 vector greater-than comparison of inputs \p a and \p b.
* The corresponding \p ppu_bfloat16 results are set to 1.0 for true, or 0.0 for false.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The \p ppu_bfloat162 vector result of unordered greater-than comparison of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hgtu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Determine whether \p ppu_bfloat162 argument is a NaN.
*
* \details Determine whether each ppu_bfloat16 of input \p ppu_bfloat162 number \p a is a NaN.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The ppu_bfloat162 with the corresponding \p ppu_bfloat16 results set to
* 1.0 for NaN, 0.0 otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hisnan2(const __ppu_bfloat162 a);
/**

* \brief Performs \p ppu_bfloat162 vector addition in round-to-nearest-even mode.
*
* \details Performs \p ppu_bfloat162 vector add of inputs \p a and \p b, in round-to-nearest-even
* mode.
* \internal
* \req DEEPLEARN-SRM_REQ-95
* \endinternal
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The sum of vectors \p a and \p b. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hadd2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector subtraction in round-to-nearest-even mode.
*
* \details Subtracts \p ppu_bfloat162 input vector \p b from input vector \p a in
* round-to-nearest-even mode.
* \internal
* \req DEEPLEARN-SRM_REQ-104
* \endinternal
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The subtraction of vector \p b from \p a. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hsub2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector multiplication in round-to-nearest-even mode.
*
* \details Performs \p ppu_bfloat162 vector multiplication of inputs \p a and \p b, in
* round-to-nearest-even mode.
* \internal
* \req DEEPLEARN-SRM_REQ-102
* \endinternal
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The result of elementwise multiplying the vectors \p a and \p b. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmul2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector addition in round-to-nearest-even mode.
*
* \details Performs \p ppu_bfloat162 vector add of inputs \p a and \p b, in round-to-nearest-even
* mode. Prevents floating-point contractions of mul+add into fma.
* \internal
* \req DEEPLEARN-SRM_REQ-95
* \endinternal
* \param[in] a - ppu_bfloat162. Is only being read.
* \param[in] b - ppu_bfloat162. Is only being read.
*
* \returns ppu_bfloat162
* - The sum of vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hadd2_rn(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector subtraction in round-to-nearest-even mode.
*
* \details Subtracts \p ppu_bfloat162 input vector \p b from input vector \p a in
* round-to-nearest-even mode. Prevents floating-point contractions of mul+sub into fma.
* \internal
* \req DEEPLEARN-SRM_REQ-104
* \endinternal
* \param[in] a - ppu_bfloat162. Is only being read.
* \param[in] b - ppu_bfloat162. Is only being read.
*
* \returns ppu_bfloat162
* - The subtraction of vector \p b from \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hsub2_rn(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector multiplication in round-to-nearest-even mode.
*
* \details Performs \p ppu_bfloat162 vector multiplication of inputs \p a and \p b, in
* round-to-nearest-even mode. Prevents floating-point contractions of mul+add
* or sub into fma.
* \internal
* \req DEEPLEARN-SRM_REQ-102
* \endinternal
* \param[in] a - ppu_bfloat162. Is only being read.
* \param[in] b - ppu_bfloat162. Is only being read.
*
* \returns ppu_bfloat162
* - The result of elementwise multiplying the vectors \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmul2_rn(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector division in round-to-nearest-even mode.
*
* \details Divides \p ppu_bfloat162 input vector \p a by input vector \p b in round-to-nearest-even
* mode.
* \internal
* \req DEEPLEARN-SRM_REQ-103
* \endinternal
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The elementwise division of \p a with \p b. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __h2div(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Calculates the absolute value of both halves of the input \p ppu_bfloat162 number and
* returns the result.
*
* \details Calculates the absolute value of both halves of the input \p ppu_bfloat162 number and
* returns the result.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns bfloat2
* - Returns \p a with the absolute value of both halves. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __habs2(const __ppu_bfloat162 a);
/**

* \brief Performs \p ppu_bfloat162 vector addition in round-to-nearest-even mode, with
* saturation to [0.0, 1.0].
*
* \details Performs \p ppu_bfloat162 vector add of inputs \p a and \p b, in round-to-nearest-even
* mode, and clamps the results to range [0.0, 1.0]. NaN results are flushed to
* +0.0.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The sum of \p a and \p b, with respect to saturation. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hadd2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector subtraction in round-to-nearest-even mode,
* with saturation to [0.0, 1.0].
*
* \details Subtracts \p ppu_bfloat162 input vector \p b from input vector \p a in
* round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN
* results are flushed to +0.0.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The subtraction of vector \p b from \p a, with respect to saturation.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hsub2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector multiplication in round-to-nearest-even mode,
* with saturation to [0.0, 1.0].
*
* \details Performs \p ppu_bfloat162 vector multiplication of inputs \p a and \p b, in
* round-to-nearest-even mode, and clamps the results to range [0.0, 1.0]. NaN
* results are flushed to +0.0.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The result of elementwise multiplication of vectors \p a and \p b, 
* with respect to saturation. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmul2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
#if defined(__HGGCCC__)
/**

* \brief Performs \p ppu_bfloat162 vector fused multiply-add in round-to-nearest-even
* mode.
*
* \details Performs \p ppu_bfloat162 vector multiply on inputs \p a and \p b,
* then performs a \p ppu_bfloat162 vector add of the result with \p c,
* rounding the result once in round-to-nearest-even mode.
* \internal
* \req DEEPLEARN-SRM_REQ-105
* \endinternal
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
* \param[in] c - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The result of elementwise fused multiply-add operation on vectors \p a, \p b, and \p c. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __hfma2(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c);
/**

* \brief Performs \p ppu_bfloat162 vector fused multiply-add in round-to-nearest-even
* mode, with saturation to [0.0, 1.0].
*
* \details Performs \p ppu_bfloat162 vector multiply on inputs \p a and \p b,
* then performs a \p ppu_bfloat162 vector add of the result with \p c,
* rounding the result once in round-to-nearest-even mode, and clamps the
* results to range [0.0, 1.0]. NaN results are flushed to +0.0.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
* \param[in] c - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The result of elementwise fused multiply-add operation on vectors \p a, \p b, and \p c, 
* with respect to saturation. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __hfma2_sat(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c);
#endif /* defined(__HGGCCC__) */
/**

* \brief Negates both halves of the input \p ppu_bfloat162 number and returns the
* result.
*
* \details Negates both halves of the input \p ppu_bfloat162 number \p a and returns the result.
* \internal
* \req DEEPLEARN-SRM_REQ-101
* \endinternal
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - Returns \p a with both halves negated. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hneg2(const __ppu_bfloat162 a);
/**

* \brief Calculates the absolute value of input \p ppu_bfloat16 number and returns the result.
*
* \details Calculates the absolute value of input \p ppu_bfloat16 number and returns the result.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The absolute value of a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __habs(const __ppu_bfloat16 a);
/**

* \brief Performs \p ppu_bfloat16 addition in round-to-nearest-even mode.
*
* \details Performs \p ppu_bfloat16 addition of inputs \p a and \p b, in round-to-nearest-even
* mode.
* \internal
* \req DEEPLEARN-SRM_REQ-94
* \endinternal
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The sum of \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hadd(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 subtraction in round-to-nearest-even mode.
*
* \details Subtracts \p ppu_bfloat16 input \p b from input \p a in round-to-nearest-even
* mode.
* \internal
* \req DEEPLEARN-SRM_REQ-97
* \endinternal
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The result of subtracting \p b from \p a. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hsub(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 multiplication in round-to-nearest-even mode.
*
* \details Performs \p ppu_bfloat16 multiplication of inputs \p a and \p b, in round-to-nearest-even
* mode.
* \internal
* \req DEEPLEARN-SRM_REQ-99
* \endinternal
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The result of multiplying \p a and \p b. 
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmul(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 addition in round-to-nearest-even mode.
*
* \details Performs \p ppu_bfloat16 addition of inputs \p a and \p b, in round-to-nearest-even
* mode. Prevents floating-point contractions of mul+add into fma.
* \internal
* \req DEEPLEARN-SRM_REQ-94
* \endinternal
* \param[in] a - ppu_bfloat16. Is only being read.
* \param[in] b - ppu_bfloat16. Is only being read.
*
* \returns ppu_bfloat16
* - The sum of \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hadd_rn(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 subtraction in round-to-nearest-even mode.
*
* \details Subtracts \p ppu_bfloat16 input \p b from input \p a in round-to-nearest-even
* mode. Prevents floating-point contractions of mul+sub into fma.
* \internal
* \req DEEPLEARN-SRM_REQ-97
* \endinternal
* \param[in] a - ppu_bfloat16. Is only being read.
* \param[in] b - ppu_bfloat16. Is only being read.
*
* \returns ppu_bfloat16
* - The result of subtracting \p b from \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hsub_rn(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 multiplication in round-to-nearest-even mode.
*
* \details Performs \p ppu_bfloat16 multiplication of inputs \p a and \p b, in round-to-nearest-even
* mode. Prevents floating-point contractions of mul+add or sub into fma.
* \internal
* \req DEEPLEARN-SRM_REQ-99
* \endinternal
* \param[in] a - ppu_bfloat16. Is only being read.
* \param[in] b - ppu_bfloat16. Is only being read.
*
* \returns ppu_bfloat16
* - The result of multiplying \p a and \p b.
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmul_rn(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 division in round-to-nearest-even mode.
* 
* \details Divides \p ppu_bfloat16 input \p a by input \p b in round-to-nearest-even
* mode.
* \internal
* \req DEEPLEARN-SRM_REQ-98
* \endinternal
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
* 
* \returns ppu_bfloat16
* - The result of dividing \p a by \p b. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__  __ppu_bfloat16 __hdiv(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 addition in round-to-nearest-even mode, with
* saturation to [0.0, 1.0].
*
* \details Performs \p ppu_bfloat16 add of inputs \p a and \p b, in round-to-nearest-even mode,
* and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The sum of \p a and \p b, with respect to saturation.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hadd_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 subtraction in round-to-nearest-even mode, with
* saturation to [0.0, 1.0].
*
* \details Subtracts \p ppu_bfloat16 input \p b from input \p a in round-to-nearest-even
* mode,
* and clamps the result to range [0.0, 1.0]. NaN results are flushed to +0.0.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The result of subtraction of \p b from \p a, with respect to saturation.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hsub_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 multiplication in round-to-nearest-even mode, with
* saturation to [0.0, 1.0].
*
* \details Performs \p ppu_bfloat16 multiplication of inputs \p a and \p b, in round-to-nearest-even
* mode, and clamps the result to range [0.0, 1.0]. NaN results are flushed to
* +0.0.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The result of multiplying \p a and \p b, with respect to saturation.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmul_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
#if defined(__HGGCCC__)
/**

* \brief Performs \p ppu_bfloat16 fused multiply-add in round-to-nearest-even mode.
*
* \details Performs \p ppu_bfloat16 multiply on inputs \p a and \p b,
* then performs a \p ppu_bfloat16 add of the result with \p c,
* rounding the result once in round-to-nearest-even mode.
* \internal
* \req DEEPLEARN-SRM_REQ-96
* \endinternal
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
* \param[in] c - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The result of fused multiply-add operation on \p
* a, \p b, and \p c. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __hfma(const __ppu_bfloat16 a, const __ppu_bfloat16 b, const __ppu_bfloat16 c);
/**

* \brief Performs \p ppu_bfloat16 fused multiply-add in round-to-nearest-even mode,
* with saturation to [0.0, 1.0].
*
* \details Performs \p ppu_bfloat16 multiply on inputs \p a and \p b,
* then performs a \p ppu_bfloat16 add of the result with \p c,
* rounding the result once in round-to-nearest-even mode, and clamps the result
* to range [0.0, 1.0]. NaN results are flushed to +0.0.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
* \param[in] c - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The result of fused multiply-add operation on \p
* a, \p b, and \p c, with respect to saturation. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __hfma_sat(const __ppu_bfloat16 a, const __ppu_bfloat16 b, const __ppu_bfloat16 c);
#endif /* defined(__HGGCCC__) */
/**

* \brief Negates input \p ppu_bfloat16 number and returns the result.
*
* \details Negates input \p ppu_bfloat16 number and returns the result.
* \internal
* \req DEEPLEARN-SRM_REQ-100
* \endinternal
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - minus a
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hneg(const __ppu_bfloat16 a);
/**

* \brief Performs \p ppu_bfloat162 vector if-equal comparison and returns boolean true
* iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector if-equal comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 if-equal comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of if-equal comparison
* of vectors \p a and \p b are true;
* - false otherwise.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbeq2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector not-equal comparison and returns boolean
* true iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector not-equal comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 not-equal comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of not-equal comparison
* of vectors \p a and \p b are true, 
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbne2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector less-equal comparison and returns boolean
* true iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector less-equal comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 less-equal comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of less-equal comparison
* of vectors \p a and \p b are true; 
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hble2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector greater-equal comparison and returns boolean
* true iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector greater-equal comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 greater-equal comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of greater-equal
* comparison of vectors \p a and \p b are true; 
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbge2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector less-than comparison and returns boolean
* true iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector less-than comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 less-than comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of less-than comparison
* of vectors \p a and \p b are true; 
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hblt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector greater-than comparison and returns boolean
* true iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector greater-than comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 greater-than comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
* 
* \returns bool 
* - true if both \p ppu_bfloat16 results of greater-than
* comparison of vectors \p a and \p b are true; 
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbgt2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered if-equal comparison and returns
* boolean true iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector if-equal comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 if-equal comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of unordered if-equal
* comparison of vectors \p a and \p b are true; 
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbequ2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered not-equal comparison and returns
* boolean true iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector not-equal comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 not-equal comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of unordered not-equal
* comparison of vectors \p a and \p b are true;
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbneu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered less-equal comparison and returns
* boolean true iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector less-equal comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 less-equal comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of unordered less-equal
* comparison of vectors \p a and \p b are true; 
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbleu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered greater-equal comparison and
* returns boolean true iff both \p ppu_bfloat16 results are true, boolean false
* otherwise.
*
* \details Performs \p ppu_bfloat162 vector greater-equal comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 greater-equal comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of unordered
* greater-equal comparison of vectors \p a and \p b are true; 
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbgeu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered less-than comparison and returns
* boolean true iff both \p ppu_bfloat16 results are true, boolean false otherwise.
*
* \details Performs \p ppu_bfloat162 vector less-than comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 less-than comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of unordered less-than comparison of 
* vectors \p a and \p b are true; 
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbltu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat162 vector unordered greater-than comparison and
* returns boolean true iff both \p ppu_bfloat16 results are true, boolean false
* otherwise.
*
* \details Performs \p ppu_bfloat162 vector greater-than comparison of inputs \p a and \p b.
* The bool result is set to true only if both \p ppu_bfloat16 greater-than comparisons
* evaluate to true, or false otherwise.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat162. Is only being read. 
* \param[in] b - ppu_bfloat162. Is only being read. 
*
* \returns bool
* - true if both \p ppu_bfloat16 results of unordered
* greater-than comparison of vectors \p a and \p b are true;
* - false otherwise. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hbgtu2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Performs \p ppu_bfloat16 if-equal comparison.
*
* \details Performs \p ppu_bfloat16 if-equal comparison of inputs \p a and \p b.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of if-equal comparison of \p a and \p b. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __heq(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 not-equal comparison.
*
* \details Performs \p ppu_bfloat16 not-equal comparison of inputs \p a and \p b.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of not-equal comparison of \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hne(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 less-equal comparison.
*
* \details Performs \p ppu_bfloat16 less-equal comparison of inputs \p a and \p b.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of less-equal comparison of \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hle(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 greater-equal comparison.
*
* \details Performs \p ppu_bfloat16 greater-equal comparison of inputs \p a and \p b.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of greater-equal comparison of \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hge(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 less-than comparison.
*
* \details Performs \p ppu_bfloat16 less-than comparison of inputs \p a and \p b.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of less-than comparison of \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hlt(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 greater-than comparison.
*
* \details Performs \p ppu_bfloat16 greater-than comparison of inputs \p a and \p b.
* NaN inputs generate false results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of greater-than comparison of \p a and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hgt(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 unordered if-equal comparison.
*
* \details Performs \p ppu_bfloat16 if-equal comparison of inputs \p a and \p b.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of unordered if-equal comparison of \p a and
* \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hequ(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 unordered not-equal comparison.
*
* \details Performs \p ppu_bfloat16 not-equal comparison of inputs \p a and \p b.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of unordered not-equal comparison of \p a and
* \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hneu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 unordered less-equal comparison.
*
* \details Performs \p ppu_bfloat16 less-equal comparison of inputs \p a and \p b.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of unordered less-equal comparison of \p a and
* \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hleu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 unordered greater-equal comparison.
*
* \details Performs \p ppu_bfloat16 greater-equal comparison of inputs \p a and \p b.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of unordered greater-equal comparison of \p a
* and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hgeu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 unordered less-than comparison.
*
* \details Performs \p ppu_bfloat16 less-than comparison of inputs \p a and \p b.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of unordered less-than comparison of \p a and
* \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hltu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Performs \p ppu_bfloat16 unordered greater-than comparison.
*
* \details Performs \p ppu_bfloat16 greater-than comparison of inputs \p a and \p b.
* NaN inputs generate true results.
* \param[in] a - ppu_bfloat16. Is only being read. 
* \param[in] b - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - The boolean result of unordered greater-than comparison of \p a
* and \p b.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hgtu(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Determine whether \p ppu_bfloat16 argument is a NaN.
*
* \details Determine whether \p ppu_bfloat16 value \p a is a NaN.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns bool
* - true iff argument is NaN. 
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ bool __hisnan(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 maximum of two input values.
*
* \details Calculates \p ppu_bfloat16 max(\p a, \p b)
* defined as (\p a > \p b) ? \p a : \p b. 
* - If either of inputs is NaN, the other input is returned.
* - If both inputs are NaNs, then canonical NaN is returned.
* - If values of both inputs are 0.0, then +0.0 > -0.0
* \param[in] a - ppu_bfloat16. Is only being read.
* \param[in] b - ppu_bfloat16. Is only being read.
*
* \returns ppu_bfloat16
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmax(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Calculates \p ppu_bfloat16 minimum of two input values.
*
* \details Calculates \p ppu_bfloat16 min(\p a, \p b)
* defined as (\p a < \p b) ? \p a : \p b.
* - If either of inputs is NaN, the other input is returned.
* - If both inputs are NaNs, then canonical NaN is returned.
* - If values of both inputs are 0.0, then +0.0 > -0.0
* \param[in] a - ppu_bfloat16. Is only being read.
* \param[in] b - ppu_bfloat16. Is only being read.
*
* \returns ppu_bfloat16
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmin(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Calculates \p ppu_bfloat16 maximum of two input values, NaNs pass through.
*
* \details Calculates \p ppu_bfloat16 max(\p a, \p b)
* defined as (\p a > \p b) ? \p a : \p b.
* - If either of inputs is NaN, then canonical NaN is returned.
* - If values of both inputs are 0.0, then +0.0 > -0.0
* \param[in] a - ppu_bfloat16. Is only being read.
* \param[in] b - ppu_bfloat16. Is only being read.
*
* \returns ppu_bfloat16
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmax_nan(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
/**

* \brief Calculates \p ppu_bfloat16 minimum of two input values, NaNs pass through.
*
* \details Calculates \p ppu_bfloat16 min(\p a, \p b)
* defined as (\p a < \p b) ? \p a : \p b.
* - If either of inputs is NaN, then canonical NaN is returned.
* - If values of both inputs are 0.0, then +0.0 > -0.0
* \param[in] a - ppu_bfloat16. Is only being read.
* \param[in] b - ppu_bfloat16. Is only being read.
*
* \returns ppu_bfloat16
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat16 __hmin_nan(const __ppu_bfloat16 a, const __ppu_bfloat16 b);
#if defined(__HGGCCC__)
/**

* \brief Performs \p ppu_bfloat16 fused multiply-add in round-to-nearest-even mode with relu saturation.
*
* \details Performs \p ppu_bfloat16 multiply on inputs \p a and \p b,
* then performs a \p ppu_bfloat16 add of the result with \p c,
* rounding the result once in round-to-nearest-even mode.
* Then negative result is clamped to 0.
* NaN result is converted to canonical NaN.
* \param[in] a - ppu_bfloat16. Is only being read.
* \param[in] b - ppu_bfloat16. Is only being read.
* \param[in] c - ppu_bfloat16. Is only being read.
*
* \returns ppu_bfloat16
* - The result of fused multiply-add operation on \p
* a, \p b, and \p c with relu saturation.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 __hfma_relu(const __ppu_bfloat16 a, const __ppu_bfloat16 b, const __ppu_bfloat16 c);
#endif /* defined(__HGGCCC__) */
/**

* \brief Calculates \p ppu_bfloat162 vector maximum of two inputs.
*
* \details Calculates \p ppu_bfloat162 vector max(\p a, \p b).
* Elementwise \p ppu_bfloat16 operation is defined as
* (\p a > \p b) ? \p a : \p b.
* - If either of inputs is NaN, the other input is returned.
* - If both inputs are NaNs, then canonical NaN is returned.
* - If values of both inputs are 0.0, then +0.0 > -0.0
* \param[in] a - ppu_bfloat162. Is only being read.
* \param[in] b - ppu_bfloat162. Is only being read.
*
* \returns ppu_bfloat162
* - The result of elementwise maximum of vectors \p a  and \p b
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmax2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Calculates \p ppu_bfloat162 vector minimum of two inputs.
*
* \details Calculates \p ppu_bfloat162 vector min(\p a, \p b).
* Elementwise \p ppu_bfloat16 operation is defined as
* (\p a < \p b) ? \p a : \p b.
* - If either of inputs is NaN, the other input is returned.
* - If both inputs are NaNs, then canonical NaN is returned.
* - If values of both inputs are 0.0, then +0.0 > -0.0
* \param[in] a - ppu_bfloat162. Is only being read.
* \param[in] b - ppu_bfloat162. Is only being read.
*
* \returns ppu_bfloat162
* - The result of elementwise minimum of vectors \p a  and \p b
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmin2(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Calculates \p ppu_bfloat162 vector maximum of two inputs, NaNs pass through.
*
* \details Calculates \p ppu_bfloat162 vector max(\p a, \p b).
* Elementwise \p ppu_bfloat16 operation is defined as
* (\p a > \p b) ? \p a : \p b.
* - If either of inputs is NaN, then canonical NaN is returned.
* - If values of both inputs are 0.0, then +0.0 > -0.0
* \param[in] a - ppu_bfloat162. Is only being read.
* \param[in] b - ppu_bfloat162. Is only being read.
*
* \returns ppu_bfloat162
* - The result of elementwise maximum of vectors \p a  and \p b, with NaNs pass through
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmax2_nan(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
/**

* \brief Calculates \p ppu_bfloat162 vector minimum of two inputs, NaNs pass through.
*
* \details Calculates \p ppu_bfloat162 vector min(\p a, \p b).
* Elementwise \p ppu_bfloat16 operation is defined as
* (\p a < \p b) ? \p a : \p b.
* - If either of inputs is NaN, then canonical NaN is returned.
* - If values of both inputs are 0.0, then +0.0 > -0.0
* \param[in] a - ppu_bfloat162. Is only being read.
* \param[in] b - ppu_bfloat162. Is only being read.
*
* \returns ppu_bfloat162
* - The result of elementwise minimum of vectors \p a  and \p b, with NaNs pass through
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_HOSTDEVICE_BF16_DECL__ __ppu_bfloat162 __hmin2_nan(const __ppu_bfloat162 a, const __ppu_bfloat162 b);
#if defined(__HGGCCC__)
/**

* \brief Performs \p ppu_bfloat162 vector fused multiply-add in round-to-nearest-even
* mode with relu saturation.
*
* \details Performs \p ppu_bfloat162 vector multiply on inputs \p a and \p b,
* then performs a \p ppu_bfloat162 vector add of the result with \p c,
* rounding the result once in round-to-nearest-even mode.
* Then negative result is clamped to 0.
* NaN result is converted to canonical NaN.
* \param[in] a - ppu_bfloat162. Is only being read.
* \param[in] b - ppu_bfloat162. Is only being read.
* \param[in] c - ppu_bfloat162. Is only being read.
*
* \returns ppu_bfloat162
* - The result of elementwise fused multiply-add operation on vectors \p a, \p b, and \p c with relu saturation.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __hfma2_relu(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c);
/**

* \brief Performs fast complex multiply-accumulate
*
* \details Interprets vector \p ppu_bfloat162 input pairs \p a, \p b, and \p c as
* complex numbers in \p ppu_bfloat16 precision and performs
* complex multiply-accumulate operation: a*b + c
* \param[in] a - ppu_bfloat162. Is only being read.
* \param[in] b - ppu_bfloat162. Is only being read.
* \param[in] c - ppu_bfloat162. Is only being read.
*
* \returns ppu_bfloat162
* - The result of complex multiply-accumulate operation on complex numbers \p a, \p b, and \p c
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 __hcmadd(const __ppu_bfloat162 a, const __ppu_bfloat162 b, const __ppu_bfloat162 c);
/**

* \brief Calculates \p ppu_bfloat16 square root in round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat16 square root of input \p a in round-to-nearest-even mode.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The square root of \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hsqrt(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 reciprocal square root in round-to-nearest-even
* mode.
*
* \details Calculates \p ppu_bfloat16 reciprocal square root of input \p a in round-to-nearest-even
* mode.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The reciprocal square root of \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hrsqrt(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 reciprocal in round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat16 reciprocal of input \p a in round-to-nearest-even mode.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The reciprocal of \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hrcp(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 natural logarithm in round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat16 natural logarithm of input \p a in round-to-nearest-even
* mode.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The natural logarithm of \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hlog(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 binary logarithm in round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat16 binary logarithm of input \p a in round-to-nearest-even
* mode.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The binary logarithm of \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hlog2(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 decimal logarithm in round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat16 decimal logarithm of input \p a in round-to-nearest-even
* mode.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The decimal logarithm of \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hlog10(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 natural exponential function in round-to-nearest-even
* mode.
*
* \details Calculates \p ppu_bfloat16 natural exponential function of input \p a in
* round-to-nearest-even mode.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The natural exponential function on \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hexp(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 binary exponential function in round-to-nearest-even
* mode.
*
* \details Calculates \p ppu_bfloat16 binary exponential function of input \p a in
* round-to-nearest-even mode.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The binary exponential function on \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hexp2(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 decimal exponential function in round-to-nearest-even
* mode.
*
* \details Calculates \p ppu_bfloat16 decimal exponential function of input \p a in
* round-to-nearest-even mode.
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The decimal exponential function on \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hexp10(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 cosine in round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat16 cosine of input \p a in round-to-nearest-even mode.
*
* NOTE: this function's implementation calls cosf(float) function and is exposed
* to compiler optimizations. Specifically, \p --use_fast_math flag changes cosf(float)
* into an intrinsic __cosf(float), which has less accurate numeric behavior.
*
* \param[in] a - ppu_bfloat16. Is only being read.
* \returns ppu_bfloat16
* - The cosine of \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hcos(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat16 sine in round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat16 sine of input \p a in round-to-nearest-even mode.
*
* NOTE: this function's implementation calls sinf(float) function and is exposed
* to compiler optimizations. Specifically, \p --use_fast_math flag changes sinf(float)
* into an intrinsic __sinf(float), which has less accurate numeric behavior.
*
* \param[in] a - ppu_bfloat16. Is only being read. 
*
* \returns ppu_bfloat16
* - The sine of \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 hsin(const __ppu_bfloat16 a);
/**

* \brief Calculates \p ppu_bfloat162 vector square root in round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat162 square root of input vector \p a in round-to-nearest-even
* mode.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The elementwise square root on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2sqrt(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector reciprocal square root in round-to-nearest-even
* mode.
*
* \details Calculates \p ppu_bfloat162 reciprocal square root of input vector \p a in
* round-to-nearest-even mode.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The elementwise reciprocal square root on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2rsqrt(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector reciprocal in round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat162 reciprocal of input vector \p a in round-to-nearest-even
* mode.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The elementwise reciprocal on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2rcp(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector natural logarithm in round-to-nearest-even
* mode.
*
* \details Calculates \p ppu_bfloat162 natural logarithm of input vector \p a in
* round-to-nearest-even mode.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The elementwise natural logarithm on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2log(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector binary logarithm in round-to-nearest-even
* mode.
*
* \details Calculates \p ppu_bfloat162 binary logarithm of input vector \p a in round-to-nearest-even
* mode.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The elementwise binary logarithm on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2log2(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector decimal logarithm in round-to-nearest-even
* mode.
*
* \details Calculates \p ppu_bfloat162 decimal logarithm of input vector \p a in
* round-to-nearest-even mode.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The elementwise decimal logarithm on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2log10(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector exponential function in round-to-nearest-even
* mode.
*
* \details Calculates \p ppu_bfloat162 exponential function of input vector \p a in
* round-to-nearest-even mode.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The elementwise exponential function on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2exp(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector binary exponential function in
* round-to-nearest-even mode.
*
* \details Calculates \p ppu_bfloat162 binary exponential function of input vector \p a in
* round-to-nearest-even mode.
* \param[in] a - ppu_bfloat162. Is only being read. 
*
* \returns ppu_bfloat162
* - The elementwise binary exponential function on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2exp2(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector decimal exponential function in
* round-to-nearest-even mode.
* 
* \details Calculates \p ppu_bfloat162 decimal exponential function of input vector \p a in
* round-to-nearest-even mode.
* \param[in] a - ppu_bfloat162. Is only being read. 
* 
* \returns ppu_bfloat162
* - The elementwise decimal exponential function on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2exp10(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector cosine in round-to-nearest-even mode.
* 
* \details Calculates \p ppu_bfloat162 cosine of input vector \p a in round-to-nearest-even
* mode.
*
* NOTE: this function's implementation calls cosf(float) function and is exposed
* to compiler optimizations. Specifically, \p --use_fast_math flag changes cosf(float)
* into an intrinsic __cosf(float), which has less accurate numeric behavior.
*
* \param[in] a - ppu_bfloat162. Is only being read. 
* \returns ppu_bfloat162
* - The elementwise cosine on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2cos(const __ppu_bfloat162 a);
/**

* \brief Calculates \p ppu_bfloat162 vector sine in round-to-nearest-even mode.
* 
* \details Calculates \p ppu_bfloat162 sine of input vector \p a in round-to-nearest-even mode.
*
* NOTE: this function's implementation calls sinf(float) function and is exposed
* to compiler optimizations. Specifically, \p --use_fast_math flag changes sinf(float)
* into an intrinsic __sinf(float), which has less accurate numeric behavior.
*
* \param[in] a - ppu_bfloat162. Is only being read. 
* \returns ppu_bfloat162
* - The elementwise sine on vector \p a.
* \internal
* \exception-guarantee no-throw guarantee
* \behavior reentrant, thread safe
* \endinternal
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 h2sin(const __ppu_bfloat162 a);

/**

* \brief Vector add \p val to the value stored at \p address in global or shared memory, and writes this
* value back to \p address. The atomicity of the add operation is guaranteed separately for each of the
* two ppu_bfloat16 elements; the entire __ppu_bfloat162 is not guaranteed to be atomic as a single 32-bit access.
* 
* \details The location of \p address must be in global or shared memory. This operation has undefined
* behavior otherwise. This operation is natively supported by devices of compute capability 9.x and higher,
* older devices use emulation path.
* 
* \param[in] address - __ppu_bfloat162*. An address in global or shared memory.
* \param[in] val - __ppu_bfloat162. The value to be added.
* 
* \returns __ppu_bfloat162
* - The old value read from \p address.
* 
* \note_ref_guide_atomic
*/
__HGGC_BF16_DECL__ __ppu_bfloat162 atomicAdd(__ppu_bfloat162 *const address, const __ppu_bfloat162 val);
/**

* \brief Adds \p val to the value stored at \p address in global or shared memory, and writes this value
* back to \p address. This operation is performed in one atomic operation.
* 
* \details The location of \p address must be in global or shared memory. This operation has undefined
* behavior otherwise. This operation is natively supported by devices of compute capability 9.x and higher,
* older devices of compute capability 7.x and 8.x use emulation path.
* 
* \param[in] address - __ppu_bfloat16*. An address in global or shared memory.
* \param[in] val - __ppu_bfloat16. The value to be added.
* 
* \returns __ppu_bfloat16
* - The old value read from \p address.
* 
* \note_ref_guide_atomic
*/
__HGGC_BF16_DECL__ __ppu_bfloat16 atomicAdd(__ppu_bfloat16 *const address, const __ppu_bfloat16 val);

#endif /* defined(__HGGCCC__) */

#endif /* defined(__cplusplus) */

#if __cplusplus >= 201103L && !defined(__LIBPPUDEVICE_INTERNAL__)
#   define __CPP_VERSION_AT_LEAST_11_BF16
#endif

/* C++11 header for std::move. 
 * In RTC mode, std::move is provided implicitly; don't include the header
 */
#if defined(__CPP_VERSION_AT_LEAST_11_BF16) && !defined(__HGGCCC_RTC__)
#include <utility>
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) && !defined(__HGGCCC_RTC__) */

/* C++ header for std::memcpy (used for type punning in host-side implementations).
 * When compiling as a HGGC source file memcpy is provided implicitly.
 * !defined(__HGGCCC__) implies !defined(__HGGCCC_RTC__).
 */
#if defined(__cplusplus) && !defined(__HGGCCC__)
#include <cstring>
#endif /* defined(__cplusplus) && !defined(__HGGCCC__) */

#define __HGGC_BF16_INLINE__ inline
#define __HGGC_BF16_FORCEINLINE__ __forceinline__

/* Set up structure-alignment attribute */
#if defined(__HGGCCC__)
#define __HGGC_ALIGN__(align) __align__(align)
#else
/* Define alignment macro based on compiler type (cannot assume C11 "_Alignas" is available) */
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

// define __HGGC_BF16_CONSTEXPR__ in order to
// use constexpr where possible, with supporting C++ dialects
// undef after use
#if (defined __CPP_VERSION_AT_LEAST_11_BF16)
#define __HGGC_BF16_CONSTEXPR__   constexpr
#else
#define __HGGC_BF16_CONSTEXPR__
#endif

/**

 * \brief __ppu_bfloat16_raw data type
 * \details Type allows static initialization of \p ppu_bfloat16 until it becomes
 * a builtin type.
 * 
 * - Note: this initialization is as a bit-field representation of \p ppu_bfloat16,
 * and not a conversion from \p short to \p ppu_bfloat16.
 * Such representation will be deprecated in a future version of HGGC.
 * 
 * - Note: this is visible to non-nvcc compilers, including C-only compilations
 */
typedef struct __HGGC_ALIGN__(2) {
    unsigned short x;
} __ppu_bfloat16_raw;

/**

 * \brief __ppu_bfloat162_raw data type
 * \details Type allows static initialization of \p ppu_bfloat162 until it becomes
 * a builtin type.
 * 
 * - Note: this initialization is as a bit-field representation of \p ppu_bfloat162,
 * and not a conversion from \p short2 to \p ppu_bfloat162.
 * Such representation will be deprecated in a future version of HGGC.
 * 
 * - Note: this is visible to non-nvcc compilers, including C-only compilations
 */
typedef struct __HGGC_ALIGN__(4) {
    unsigned short x;
    unsigned short y;
} __ppu_bfloat162_raw;

/* All other definitions in this file are only visible to C++ compilers */
#if defined(__cplusplus)

/* Hide GCC member initialization list warnings because of host/device in-function init requirement */
#if defined(__GNUC__)
#if __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#pragma GCC diagnostic ignored "-Weffc++"
#endif /* __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6) */
#endif /* defined(__GNUC__) */

/**

 * \brief ppu_bfloat16 datatype 
 * 
 * \details This structure implements the datatype for storing 
 * ppu_bfloat16 floating-point numbers. The structure implements 
 * assignment operators and type conversions. 16 bits are being 
 * used in total: 1 sign bit, 8 bits for the exponent, and 
 * the significand is being stored in 7 bits. The total 
 * precision is 8 bits.
 * 
 */
struct __HGGC_ALIGN__(2) __ppu_bfloat16 {
protected:
    /**
     * Protected storage variable contains the bits of floating-point data.
     */
    unsigned short __x;

public:

    /**
     * Constructor by default.
     */
#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
    __ppu_bfloat16() = default;
#else
    __HGGC_HOSTDEVICE__ __ppu_bfloat16();
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */

    /* Convert to/from __ppu_bfloat16_raw */
    /**
     * Constructor from \p __ppu_bfloat16_raw.
     */
    __HGGC_HOSTDEVICE__ __HGGC_BF16_CONSTEXPR__ __ppu_bfloat16(const __ppu_bfloat16_raw &hr) : __x(hr.x) { }
    /**
     * Assignment operator from \p __ppu_bfloat16_raw.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(const __ppu_bfloat16_raw &hr);
    /**
     * Assignment operator from \p __ppu_bfloat16_raw to \p volatile \p __ppu_bfloat16.
     */
    __HGGC_HOSTDEVICE__ volatile __ppu_bfloat16 &operator=(const __ppu_bfloat16_raw &hr) volatile;
    /**
     * Assignment operator from \p volatile \p __ppu_bfloat16_raw to \p volatile \p __ppu_bfloat16.
     */
    __HGGC_HOSTDEVICE__ volatile __ppu_bfloat16 &operator=(const volatile __ppu_bfloat16_raw &hr) volatile;
    /**
     * Type cast to \p __ppu_bfloat16_raw operator.
     */
    __HGGC_HOSTDEVICE__ operator __ppu_bfloat16_raw() const;
    /**
     * Type cast to \p __ppu_bfloat16_raw operator with \p volatile input.
     */
    __HGGC_HOSTDEVICE__ operator __ppu_bfloat16_raw() const volatile;

#if !defined(__HGGC_NO_BFLOAT16_CONVERSIONS__)
#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
    /**
     * Construct \p __ppu_bfloat16 from \p __half input using default round-to-nearest-even rounding mode.
     */
    explicit __HGGC_HOSTDEVICE__ __ppu_bfloat16(const __half f);
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */

    /* Construct from float/double */
    /**
     * Construct \p __ppu_bfloat16 from \p float input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(const float f);
    /**
     * Construct \p __ppu_bfloat16 from \p double input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(const double f);
    /**
     * Type cast to \p float operator.
     */
    __HGGC_HOSTDEVICE__ operator float() const;
    /**
     * Type cast to \p __ppu_bfloat16 assignment operator from \p float input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(const float f);

    /* We omit "cast to double" operator, so as to not be ambiguous about up-cast */
    /**
     * Type cast to \p __ppu_bfloat16 assignment operator from \p double input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(const double f);

/*
 * Implicit type conversions to/from integer types were only available to nvcc compilation.
 * Introducing them for all compilers is a potentially breaking change that may affect
 * overloads resolution and will require users to update their code.
 * Define __HGGC_BF16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__ to opt-out.
 */
#if !(defined __HGGC_BF16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__)
    /* Allow automatic construction from types supported natively in hardware */
    /* Note we do avoid constructor init-list because of special host/device compilation rules */

    /**
     * Construct \p __ppu_bfloat16 from \p short integer input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(short val);
    /**
     * Construct \p __ppu_bfloat16 from \p unsigned \p short integer input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(unsigned short val);
    /**
     * Construct \p __ppu_bfloat16 from \p int input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(int val);
    /**
     * Construct \p __ppu_bfloat16 from \p unsigned \p int input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(unsigned int val);
    /**
     * Construct \p __ppu_bfloat16 from \p long input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(const long val);

    /**
     * Construct \p __ppu_bfloat16 from \p unsigned \p long input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(const unsigned long val);
    /**
     * Construct \p __ppu_bfloat16 from \p long \p long input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(long long val);
    /**
     * Construct \p __ppu_bfloat16 from \p unsigned \p long \p long input using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16(unsigned long long val);

    /* Allow automatic casts to supported builtin types, matching all that are permitted with float */

    /**
     * Conversion operator to \p signed \p char data type.
     * Using round-toward-zero rounding mode.
     * 
     * See __bfloat162char_rz(__ppu_bfloat16) for further details
     */
    __HGGC_HOSTDEVICE__ operator signed char() const;
    /**
     * Conversion operator to \p unsigned \p char data type.
     * Using round-toward-zero rounding mode.
     * 
     * See __bfloat162uchar_rz(__ppu_bfloat16) for further details
     */
    __HGGC_HOSTDEVICE__ operator unsigned char() const;
    /**
     * Conversion operator to an implementation defined \p char data type.
     * Using round-toward-zero rounding mode.
     * 
     * Detects signedness of the \p char type and proceeds accordingly, see
     * further details in signed and unsigned char operators.
     */
    __HGGC_HOSTDEVICE__ operator char() const;
    /**
     * Conversion operator to \p short data type.
     * Using round-toward-zero rounding mode.
     * 
     * See __bfloat162short_rz(__ppu_bfloat16) for further details
     */
    __HGGC_HOSTDEVICE__ operator short() const;
    /**
     * Conversion operator to \p unsigned \p short data type.
     * Using round-toward-zero rounding mode.
     * 
     * See __bfloat162ushort_rz(__ppu_bfloat16) for further details
     */
    __HGGC_HOSTDEVICE__ operator unsigned short() const;
    /**
     * Conversion operator to \p int data type.
     * Using round-toward-zero rounding mode.
     * 
     * See __bfloat162int_rz(__ppu_bfloat16) for further details
     */
    __HGGC_HOSTDEVICE__ operator int() const;
    /**
     * Conversion operator to \p unsigned \p int data type.
     * Using round-toward-zero rounding mode.
     * 
     * See __bfloat162uint_rz(__ppu_bfloat16) for further details
     */
    __HGGC_HOSTDEVICE__ operator unsigned int() const;
    /**
     * Conversion operator to \p long data type.
     * Using round-toward-zero rounding mode.
     */
    __HGGC_HOSTDEVICE__ operator long() const;
    /**
     * Conversion operator to \p unsigned \p long data type.
     * Using round-toward-zero rounding mode.
     */
    __HGGC_HOSTDEVICE__ operator unsigned long() const;
    /**
     * Conversion operator to \p long \p long data type.
     * Using round-toward-zero rounding mode.
     * 
     * See __bfloat162ll_rz(__ppu_bfloat16) for further details
     */
    __HGGC_HOSTDEVICE__ operator long long() const;
    /**
     * Conversion operator to \p unsigned \p long \p long data type.
     * Using round-toward-zero rounding mode.
     * 
     * See __bfloat162ull_rz(__ppu_bfloat16) for further details
     */
    __HGGC_HOSTDEVICE__ operator unsigned long long() const;
    /**
     * Type cast from \p short assignment operator, using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(short val);
    /**
     * Type cast from \p unsigned \p short assignment operator, using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(unsigned short val);
    /**
     * Type cast from \p int assignment operator, using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(int val);
   /**
     * Type cast from \p unsigned \p int assignment operator, using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(unsigned int val);
    /**
     * Type cast from \p long \p long assignment operator, using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(long long val);
    /**
     * Type cast from \p unsigned \p long \p long assignment operator, using default round-to-nearest-even rounding mode.
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat16 &operator=(unsigned long long val);
    /**
     * Conversion operator to \p bool data type.
     * +0 and -0 inputs convert to \p false.
     * Non-zero inputs convert to \p true.
     */
    __HGGC_HOSTDEVICE__ __HGGC_BF16_CONSTEXPR__ operator bool() const { return (__x & 0x7FFFU) != 0U; }
#endif /* #if !(defined __HGGC_BF16_DISABLE_IMPLICIT_INTEGER_CONVERTS_FOR_HOST_COMPILERS__) || (defined __HGGCCC__) */
#endif /* !defined(__HGGC_NO_BFLOAT16_CONVERSIONS__) */
};

#if !defined(__HGGC_NO_BFLOAT16_OPERATORS__)
/* Some basic arithmetic operations expected of a builtin */
/**
 
 * Performs \p ppu_bfloat16 addition operation.
 * See also __hadd(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator+(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 subtraction operation.
 * See also __hsub(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator-(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 multiplication operation.
 * See also __hmul(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator*(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 division operation.
 * See also __hdiv(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator/(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);

/**
 
 * Performs \p ppu_bfloat16 compound assignment with addition operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator+=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 compound assignment with subtraction operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator-=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 compound assignment with multiplication operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator*=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 compound assignment with division operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator/=(__ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);

/* Note for increment and decrement we use the raw value 0x3F80U equating to ppu_bfloat16(1.0F), to avoid the extra conversion */
/**
 
 * Performs \p ppu_bfloat16 prefix increment operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator++(__ppu_bfloat16 &h);
/**
 
 * Performs \p ppu_bfloat16 prefix decrement operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 &operator--(__ppu_bfloat16 &h);
/**
 
 * Performs \p ppu_bfloat16 postfix increment operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16  operator++(__ppu_bfloat16 &h, const int ignored);
/**
 
 * Performs \p ppu_bfloat16 postfix decrement operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16  operator--(__ppu_bfloat16 &h, const int ignored);
/* Unary plus and inverse operators */
/**
 
 * Implements \p ppu_bfloat16 unary plus operator, returns input value.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator+(const __ppu_bfloat16 &h);
/**
 
 * Implements \p ppu_bfloat16 unary minus operator.
 * See also __hneg(__ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat16 operator-(const __ppu_bfloat16 &h);

/* Some basic comparison operations to make it look like a builtin */
/**
 
 * Performs \p ppu_bfloat16 ordered compare equal operation.
 * See also __heq(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator==(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 unordered compare not-equal operation.
 * See also __hneu(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator!=(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 ordered greater-than compare operation.
 * See also __hgt(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator> (const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 ordered less-than compare operation.
 * See also __hlt(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator< (const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 ordered greater-or-equal compare operation.
 * See also __hge(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator>=(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
/**
 
 * Performs \p ppu_bfloat16 ordered less-or-equal compare operation.
 * See also __hle(__ppu_bfloat16, __ppu_bfloat16)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator<=(const __ppu_bfloat16 &lh, const __ppu_bfloat16 &rh);
#endif /* !defined(__HGGC_NO_BFLOAT16_OPERATORS__) */

/**

 * \brief ppu_bfloat162 datatype
 * \details This structure implements the datatype for storing two 
 * ppu_bfloat16 floating-point numbers. 
 * The structure implements assignment, arithmetic and comparison
 * operators, and type conversions. 
 * 
 * - NOTE: __ppu_bfloat162 is visible to non-nvcc host compilers
 */
struct __HGGC_ALIGN__(4) __ppu_bfloat162 {
    /**
     * Storage field holding lower \p __ppu_bfloat16 part.
     */
    __ppu_bfloat16 x;
    /**
     * Storage field holding upper \p __ppu_bfloat16 part.
     */
    __ppu_bfloat16 y;

    // All construct/copy/assign/move
public:
    /**
     * Constructor by default.
     */
#if defined(__CPP_VERSION_AT_LEAST_11_BF16)
    __ppu_bfloat162() = default;
    /**
     * Move constructor, available for \p C++11 and later dialects
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat162(__ppu_bfloat162 &&src);
    /**
     * Move assignment operator, available for \p C++11 and later dialects
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat162 &operator=(__ppu_bfloat162 &&src);
#else
    __HGGC_HOSTDEVICE__ __ppu_bfloat162();
#endif /* defined(__CPP_VERSION_AT_LEAST_11_BF16) */

    /**
     * Constructor from two \p __ppu_bfloat16 variables
     */
    __HGGC_HOSTDEVICE__ __HGGC_BF16_CONSTEXPR__ __ppu_bfloat162(const __ppu_bfloat16 &a, const __ppu_bfloat16 &b) : x(a), y(b) { }
    /**
     * Copy constructor
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat162(const __ppu_bfloat162 &src);
    /**
     * Copy assignment operator
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat162 &operator=(const __ppu_bfloat162 &src);

    /* Convert to/from __ppu_bfloat162_raw */
    /**
     * Constructor from \p __ppu_bfloat162_raw
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat162(const __ppu_bfloat162_raw &h2r );
    /**
     * Assignment operator from \p __ppu_bfloat162_raw
     */
    __HGGC_HOSTDEVICE__ __ppu_bfloat162 &operator=(const __ppu_bfloat162_raw &h2r);
    /**
     * Conversion operator to \p __ppu_bfloat162_raw
     */
    __HGGC_HOSTDEVICE__ operator __ppu_bfloat162_raw() const;
};

#if !defined(__HGGC_NO_BFLOAT162_OPERATORS__)
/**
 
 * Performs packed \p ppu_bfloat16 addition operation.
 * See also __hadd2(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator+(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 subtraction operation.
 * See also __hsub2(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator-(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 multiplication operation.
 * See also __hmul2(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator*(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 division operation.
 * See also __h2div(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator/(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 compound assignment with addition operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator+=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 compound assignment with subtraction operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator-=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 compound assignment with multiplication operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator*=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 compound assignment with division operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162& operator/=(__ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 prefix increment operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 &operator++(__ppu_bfloat162 &h);
/**
 
 * Performs packed \p ppu_bfloat16 prefix decrement operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 &operator--(__ppu_bfloat162 &h);
/**
 
 * Performs packed \p ppu_bfloat16 postfix increment operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162  operator++(__ppu_bfloat162 &h, const int ignored);
/**
 
 * Performs packed \p ppu_bfloat16 postfix decrement operation.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162  operator--(__ppu_bfloat162 &h, const int ignored);
/**
 
 * Implements packed \p ppu_bfloat16 unary plus operator, returns input value.
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator+(const __ppu_bfloat162 &h);
/**
 
 * Implements packed \p ppu_bfloat16 unary minus operator.
 * See also __hneg2(__ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ __ppu_bfloat162 operator-(const __ppu_bfloat162 &h);
/**
 
 * Performs packed \p ppu_bfloat16 ordered compare equal operation.
 * See also __hbeq2(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator==(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 unordered compare not-equal operation.
 * See also __hbneu2(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator!=(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 ordered greater-than compare operation.
 * See also __hbgt2(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator>(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 ordered less-than compare operation.
 * See also __hblt2(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator<(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 ordered greater-or-equal compare operation.
 * See also __hbge2(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator>=(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);
/**
 
 * Performs packed \p ppu_bfloat16 ordered less-or-equal compare operation.
 * See also __hble2(__ppu_bfloat162, __ppu_bfloat162)
 */
__HGGC_HOSTDEVICE__ __HGGC_BF16_FORCEINLINE__ bool operator<=(const __ppu_bfloat162 &lh, const __ppu_bfloat162 &rh);

#endif /* !defined(__HGGC_NO_BFLOAT162_OPERATORS__) */

#endif /* defined(__cplusplus) */

#include "hggc_bf16.hpp"

/* Define first-class types "ppu_bfloat16" and "ppu_bfloat162", unless user specifies otherwise via "#define HGGC_NO_BFLOAT16" */
/* C cannot ever have these types defined here, because __ppu_bfloat16 and __ppu_bfloat162 are C++ classes */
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
