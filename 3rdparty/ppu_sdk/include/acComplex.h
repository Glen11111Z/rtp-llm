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

#if !defined(AC_COMPLEX_H_)
#define AC_COMPLEX_H_
#if !defined(__HGGCCC_RTC__)
#if defined(__GNUC__) && (defined(__clang__) || (!defined(__PGIC__) && (__GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 2))))
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#endif

#if !defined(__HGGCCC__)
#include <math.h>
#endif

#if defined(__cplusplus)
extern "C" {
#endif

#include "vector_types.h"

/* ========================================================================= */
/*  Float precision                                                          */
/* ========================================================================= */

typedef float2 acFloatComplex;

__host__ __device__ static __inline__ float acCrealf(acFloatComplex x) { return x.x; }
__host__ __device__ static __inline__ float acCimagf(acFloatComplex x) { return x.y; }

__host__ __device__ static __inline__ acFloatComplex make_acFloatComplex(float r, float i)
{
    acFloatComplex res;
    res.x = r;
    res.y = i;
    return res;
}

__host__ __device__ static __inline__ acFloatComplex acConjf(acFloatComplex x)
{
    return make_acFloatComplex(acCrealf(x), -acCimagf(x));
}

__host__ __device__ static __inline__ acFloatComplex acCaddf(acFloatComplex x, acFloatComplex y)
{
    return make_acFloatComplex(acCrealf(x) + acCrealf(y), acCimagf(x) + acCimagf(y));
}

__host__ __device__ static __inline__ acFloatComplex acCsubf(acFloatComplex x, acFloatComplex y)
{
    return make_acFloatComplex(acCrealf(x) - acCrealf(y), acCimagf(x) - acCimagf(y));
}

__host__ __device__ static __inline__ acFloatComplex acCmulf(acFloatComplex x, acFloatComplex y)
{
    return make_acFloatComplex((acCrealf(x) * acCrealf(y)) - (acCimagf(x) * acCimagf(y)),
                               (acCrealf(x) * acCimagf(y)) + (acCimagf(x) * acCrealf(y)));
}

__host__ __device__ static __inline__ acFloatComplex acCdivf(acFloatComplex x, acFloatComplex y)
{
    float s   = fabsf(acCrealf(y)) + fabsf(acCimagf(y));
    float oos = 1.0f / s;
    float ars = acCrealf(x) * oos;
    float ais = acCimagf(x) * oos;
    float brs = acCrealf(y) * oos;
    float bis = acCimagf(y) * oos;
    s   = (brs * brs) + (bis * bis);
    oos = 1.0f / s;
    return make_acFloatComplex(((ars * brs) + (ais * bis)) * oos,
                               ((ais * brs) - (ars * bis)) * oos);
}

__host__ __device__ static __inline__ float acCabsf(acFloatComplex x)
{
    float a = fabsf(acCrealf(x));
    float b = fabsf(acCimagf(x));
    if (a < b) { float tmp = a; a = b; b = tmp; }
    if (a == 0.0f) return 0.0f;
    float t = b / a;
    t = 1.0f + t * t;
    t = a * sqrtf(t);
    if (a > 3.402823466e38f || b > 3.402823466e38f) t = a + b;
    return t;
}

/* ========================================================================= */
/*  Double precision                                                         */
/* ========================================================================= */

typedef double2 acDoubleComplex;

__host__ __device__ static __inline__ double acCreal(acDoubleComplex x) { return x.x; }
__host__ __device__ static __inline__ double acCimag(acDoubleComplex x) { return x.y; }

__host__ __device__ static __inline__ acDoubleComplex make_acDoubleComplex(double r, double i)
{
    acDoubleComplex res;
    res.x = r;
    res.y = i;
    return res;
}

__host__ __device__ static __inline__ acDoubleComplex acConj(acDoubleComplex x)
{
    return make_acDoubleComplex(acCreal(x), -acCimag(x));
}

__host__ __device__ static __inline__ acDoubleComplex acCadd(acDoubleComplex x, acDoubleComplex y)
{
    return make_acDoubleComplex(acCreal(x) + acCreal(y), acCimag(x) + acCimag(y));
}

__host__ __device__ static __inline__ acDoubleComplex acCsub(acDoubleComplex x, acDoubleComplex y)
{
    return make_acDoubleComplex(acCreal(x) - acCreal(y), acCimag(x) - acCimag(y));
}

__host__ __device__ static __inline__ acDoubleComplex acCmul(acDoubleComplex x, acDoubleComplex y)
{
    return make_acDoubleComplex((acCreal(x) * acCreal(y)) - (acCimag(x) * acCimag(y)),
                                (acCreal(x) * acCimag(y)) + (acCimag(x) * acCreal(y)));
}

__host__ __device__ static __inline__ acDoubleComplex acCdiv(acDoubleComplex x, acDoubleComplex y)
{
    double s   = fabs(acCreal(y)) + fabs(acCimag(y));
    double oos = 1.0 / s;
    double ars = acCreal(x) * oos;
    double ais = acCimag(x) * oos;
    double brs = acCreal(y) * oos;
    double bis = acCimag(y) * oos;
    s   = (brs * brs) + (bis * bis);
    oos = 1.0 / s;
    return make_acDoubleComplex(((ars * brs) + (ais * bis)) * oos,
                                ((ais * brs) - (ars * bis)) * oos);
}

__host__ __device__ static __inline__ double acCabs(acDoubleComplex x)
{
    double a = fabs(acCreal(x));
    double b = fabs(acCimag(x));
    if (a < b) { double tmp = a; a = b; b = tmp; }
    if (a == 0.0) return 0.0;
    double t = b / a;
    t = 1.0 + t * t;
    t = a * sqrt(t);
    if (a > 1.79769313486231570e+308 || b > 1.79769313486231570e+308) t = a + b;
    return t;
}

#if defined(__cplusplus)
}
#endif

/* ========================================================================= */
/*  Aliases                                                                  */
/* ========================================================================= */

typedef acFloatComplex acComplex;

__host__ __device__ static __inline__ acComplex make_acComplex(float x, float y)
{
    return make_acFloatComplex(x, y);
}

__host__ __device__ static __inline__ acDoubleComplex acComplexFloatToDouble(acFloatComplex c)
{
    return make_acDoubleComplex((double)acCrealf(c), (double)acCimagf(c));
}

__host__ __device__ static __inline__ acFloatComplex acComplexDoubleToFloat(acDoubleComplex c)
{
    return make_acFloatComplex((float)acCreal(c), (float)acCimag(c));
}

__host__ __device__ static __inline__ acComplex acCfmaf(acComplex x, acComplex y, acComplex d)
{
    float real_res = (acCrealf(x) * acCrealf(y)) + acCrealf(d);
    float imag_res = (acCrealf(x) * acCimagf(y)) + acCimagf(d);
    real_res = -(acCimagf(x) * acCimagf(y)) + real_res;
    imag_res = (acCimagf(x) * acCrealf(y)) + imag_res;
    return make_acComplex(real_res, imag_res);
}

__host__ __device__ static __inline__ acDoubleComplex acCfma(acDoubleComplex x, acDoubleComplex y, acDoubleComplex d)
{
    double real_res = (acCreal(x) * acCreal(y)) + acCreal(d);
    double imag_res = (acCreal(x) * acCimag(y)) + acCimag(d);
    real_res = -(acCimag(x) * acCimag(y)) + real_res;
    imag_res = (acCimag(x) * acCreal(y)) + imag_res;
    return make_acDoubleComplex(real_res, imag_res);
}

/* ========================================================================= */
/*  C++ generic templates                                                    */
/* ========================================================================= */

#if defined(__cplusplus)

template<typename realT, typename complexT>
__host__ __device__ static __inline__ realT acReal(complexT x) { return x.x; }

template<typename realT, typename complexT>
__host__ __device__ static __inline__ realT acImag(complexT x) { return x.y; }

template<typename realT, typename complexT>
__host__ __device__ static __inline__ complexT make_acComplex(realT r, realT i)
{
    complexT res;
    res.x = r;
    res.y = i;
    return res;
}

template<typename realT, typename complexT>
__host__ __device__ static __inline__ complexT acConj(complexT x)
{
    return make_acComplex<realT, complexT>(acReal<realT, complexT>(x),
                                          -acImag<realT, complexT>(x));
}

template<typename realT, typename complexT>
__host__ __device__ static __inline__ complexT acAdd(complexT x, complexT y)
{
    return make_acComplex<realT, complexT>(acReal<realT, complexT>(x) + acReal<realT, complexT>(y),
                                           acImag<realT, complexT>(x) + acImag<realT, complexT>(y));
}

template<typename realT, typename complexT>
__host__ __device__ static __inline__ complexT acSub(complexT x, complexT y)
{
    return make_acComplex<realT, complexT>(acReal<realT, complexT>(x) - acReal<realT, complexT>(y),
                                           acImag<realT, complexT>(x) - acImag<realT, complexT>(y));
}

template<typename realT, typename complexT>
__host__ __device__ static __inline__ complexT acMul(complexT x, complexT y)
{
    return make_acComplex<realT, complexT>(
        (acReal<realT, complexT>(x) * acReal<realT, complexT>(y)) - (acImag<realT, complexT>(x) * acImag<realT, complexT>(y)),
        (acReal<realT, complexT>(x) * acImag<realT, complexT>(y)) + (acImag<realT, complexT>(x) * acReal<realT, complexT>(y)));
}

template<typename realT, typename complexT>
__host__ __device__ static __inline__ complexT acFma(complexT x, complexT y, complexT d)
{
    realT real_res = (acReal<realT, complexT>(x) * acReal<realT, complexT>(y)) + acReal<realT, complexT>(d);
    realT imag_res = (acReal<realT, complexT>(x) * acImag<realT, complexT>(y)) + acImag<realT, complexT>(d);
    real_res = -(acImag<realT, complexT>(x) * acImag<realT, complexT>(y)) + real_res;
    imag_res = (acImag<realT, complexT>(x) * acReal<realT, complexT>(y)) + imag_res;
    return make_acComplex<realT, complexT>(real_res, imag_res);
}
#endif /* __cplusplus */

#endif /* !defined(AC_COMPLEX_H_) */
