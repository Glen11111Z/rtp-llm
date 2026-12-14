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

#ifndef ___HGGC_FP16_EXTEND_H___
#define ___HGGC_FP16_EXTEND_H___

#if defined(__HGGCCC__)
#include "hgrt/details/hggc_fp16_libdevice_declares.h"
#ifndef __HGGC_FP16_DECL__
#define __HGGC_FP16_DECL__ static __device__ __inline__
#endif


__HGGC_FP16_DECL__ unsigned char __ppu_half2uchar_rd( __half x ) { return __ppukernel_half2uchar_rtn_u8(x); }
__HGGC_FP16_DECL__ unsigned char __ppu_half2uchar_rn( __half x ) { return __ppukernel_half2uchar_rte_u8(x); }
__HGGC_FP16_DECL__ unsigned char __ppu_half2uchar_ru( __half x ) { return __ppukernel_half2uchar_rtp_u8(x); }
__HGGC_FP16_DECL__ unsigned char __ppu_half2uchar_rz( __half x ) { return __ppukernel_half2uchar_rtz_u8(x); }
__HGGC_FP16_DECL__ char __ppu_half2char_rd( __half x ) { return __ppukernel_half2char_rtn_i8(x); }
__HGGC_FP16_DECL__ char __ppu_half2char_rn( __half x ) { return __ppukernel_half2char_rte_i8(x); }
__HGGC_FP16_DECL__ char __ppu_half2char_ru( __half x ) { return __ppukernel_half2char_rtp_i8(x); }
__HGGC_FP16_DECL__ char __ppu_half2char_rz( __half x ) { return __ppukernel_half2char_rtz_i8(x); }

__HGGC_FP16_DECL__ __half __ldce(const __half* ptr) { return __ppukernel_ldce_f16(ptr); }
__HGGC_FP16_DECL__ __half2 __ldce(const __half2* ptr) { return __ppukernel_ldce_2f16(ptr); }
__HGGC_FP16_DECL__ __half __ldbl(const __half* ptr) { return __ppukernel_ldbl_f16(ptr); }
__HGGC_FP16_DECL__ __half2 __ldbl(const __half2* ptr) { return __ppukernel_ldbl_2f16(ptr); }
__HGGC_FP16_DECL__ __half __ldba(const __half* ptr) { return __ppukernel_ldba_f16(ptr); }
__HGGC_FP16_DECL__ __half2 __ldba(const __half2* ptr) { return __ppukernel_ldba_2f16(ptr); }
__HGGC_FP16_DECL__ void __stbl(__half* ptr, __half value) { return __ppukernel_stbl_f16(ptr, value); }
__HGGC_FP16_DECL__ void __stbl(__half2* ptr, __half2 value) { return __ppukernel_stbl_2f16(ptr, value); }
__HGGC_FP16_DECL__ void __stba(__half* ptr, __half value) { return __ppukernel_stba_f16(ptr, value); }
__HGGC_FP16_DECL__ void __stba(__half2* ptr, __half2 value) { return __ppukernel_stba_2f16(ptr, value); }

__HGGC_FP16_DECL__ __half2 atomicAdd_block(__half2* address, __half2 val) { return __UI_AS_H2(__ppukernel_atomicAdd_2f16(__PH2_AS_PUI(address), __H2_AS_UI(val))); }
__HGGC_FP16_DECL__ __half atomicAdd_block(__half* address, __half val) { return __US_AS_H(__ppukernel_atomicAdd_f16(__PH_AS_PUS(address), __H_AS_US(val))); }

__HGGC_FP16_DECL__ __half2 atomicAdd_system(__half2* address, __half2 val) { return __UI_AS_H2(__ppukernel_atomicAdd_2f16(__PH2_AS_PUI(address), __H2_AS_UI(val))); }
__HGGC_FP16_DECL__ __half atomicAdd_system(__half* address, __half val) { return __US_AS_H(__ppukernel_atomicAdd_f16(__PH_AS_PUS(address), __H_AS_US(val))); }

#if !defined(__LIBPPUDEVICE_INTERNAL__) && !defined(__HGGC_NO_HALF_OPERATORS__) && !defined(__HGGC_NO_HALF_CONVERSIONS__)
REGISTER_FTZ_CMPOP(eq, ==, __half, f16)
REGISTER_FTZ_CMPOP(lt, <, __half, f16)
REGISTER_FTZ_CMPOP(le, <=, __half, f16)
REGISTER_FTZ_CMPOP(gt, >, __half, f16)
REGISTER_FTZ_CMPOP(ge, >=, __half, f16)
REGISTER_FTZ_UNIOP(isnan, __half, f16)
#endif

__HGGC_FP16_DECL__ __half __float2half_rn_relu(const float a)
{
    __half val;
    val = __ppukernel_float2half_rn_ctrl_f16(a, 4/*CNVT_CTRL_RELU*/);
    return val;
}
__HGGC_FP16_DECL__ __half __float2half_rz_relu(const float a)
{
    __half val;
    val = __ppukernel_float2half_rz_ctrl_f16(a, 4/*CNVT_CTRL_RELU*/);
    return val;
}
__HGGC_FP16_DECL__ __half2 __floats2half2_rn_relu(const float a, const float b)
{
    __half2 val;
    val = __ppukernel_floats2half2_rn_ctrl_2f16(b, a, 4/*CNVT_CTRL_RELU*/);
    return val;
}
__HGGC_FP16_DECL__ __half2 __floats2half2_rz_relu(const float a, const float b)
{
    __half2 val;
    val = __ppukernel_floats2half2_rz_ctrl_2f16(b, a, 4/*CNVT_CTRL_RELU*/);
    return val;
}

#ifdef __HGGC_FP16_DECL__
#undef __HGGC_FP16_DECL__
#endif

#endif // __HGGCCC__
#endif // ___HGGC_FP16_EXTEND_H___
