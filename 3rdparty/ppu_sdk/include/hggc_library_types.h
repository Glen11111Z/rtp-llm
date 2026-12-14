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
#if !defined(__HGGC_LIBRARY_TYPES_H__)
#define __HGGC_LIBRARY_TYPES_H__

typedef enum hggcLibraryPropertyType_t
{
    HGGC_MAJOR_VERSION,
    HGGC_MINOR_VERSION,
    HGGC_PATCH_LEVEL
} hggcLibraryPropertyType;


typedef enum hggcDataType_t
{
    HGGC_R_4I   = 16, /* real as a signed 4-bit int */
    HGGC_C_4I   = 17, /* complex as a pair of signed 4-bit int numbers */
    HGGC_R_4U   = 18, /* real as a unsigned 4-bit int */
    HGGC_C_4U   = 19, /* complex as a pair of unsigned 4-bit int numbers */
    HGGC_R_8I   =  3, /* real as a signed 8-bit int */
    HGGC_C_8I   =  7, /* complex as a pair of signed 8-bit int numbers */
    HGGC_R_8U   =  8, /* real as a unsigned 8-bit int */
    HGGC_C_8U   =  9, /* complex as a pair of unsigned 8-bit int numbers */
    HGGC_R_8F_E4M3 = 28, /* real as a fp8_e4m3 */
    HGGC_R_8F_UE4M3 = HGGC_R_8F_E4M3, /* real as an unsigned fp8_e4m3 */
    HGGC_R_8F_E5M2 = 29, /* real as a fp8_e5m2 */
    HGGC_R_8F_UE8M0 = 30,  /* real as an exponent-only unsigned fp8_e8m0 */
    HGGC_R_6F_E2M3  = 31,  /* real as a fp6_e2m3 */
    HGGC_R_6F_E3M2  = 32,  /* real as a fp6_e3m2 */
    HGGC_R_4F_E2M1  = 33,  /* real as a fp4_e2m1 */
    HGGC_R_16F  =  2, /* real as a half */
    HGGC_C_16F  =  6, /* complex as a pair of half numbers */
    HGGC_R_16BF = 14, /* real as a bfloat16 */
    HGGC_C_16BF = 15, /* complex as a pair of bfloat16 numbers */
    HGGC_R_16I  = 20, /* real as a signed 16-bit int */
    HGGC_C_16I  = 21, /* complex as a pair of signed 16-bit int numbers */
    HGGC_R_16U  = 22, /* real as a unsigned 16-bit int */
    HGGC_C_16U  = 23, /* complex as a pair of unsigned 16-bit int numbers */
    HGGC_R_32F  =  0, /* real as a float */
    HGGC_C_32F  =  4, /* complex as a pair of float numbers */
    HGGC_R_32I  = 10, /* real as a signed 32-bit int */
    HGGC_C_32I  = 11, /* complex as a pair of signed 32-bit int numbers */
    HGGC_R_32U  = 12, /* real as a unsigned 32-bit int */
    HGGC_C_32U  = 13, /* complex as a pair of unsigned 32-bit int numbers */
    HGGC_R_64F  =  1, /* real as a double */
    HGGC_C_64F  =  5, /* complex as a pair of double numbers */
    HGGC_R_64I  = 24, /* real as a signed 64-bit int */
    HGGC_C_64I  = 25, /* complex as a pair of signed 64-bit int numbers */
    HGGC_R_64U  = 26, /* real as a unsigned 64-bit int */
    HGGC_C_64U  = 27, /* complex as a pair of unsigned 64-bit int numbers */
} hggcDataType;


#ifndef __cplusplus
typedef enum hggcDataType_t hggcDataType_t;
typedef enum hggcLibraryPropertyType_t hggcLibraryPropertyType_t;
#endif

#endif /* !__HGGC_LIBRARY_TYPES_H__ */
