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

#pragma once

typedef enum {
  AC_BACKEND_CPU = 0,
  AC_BACKEND_GPU = 1,
  AC_BACKEND_PPU = 2,
} acBackend_t;

typedef enum {
  AC_FLAG_DEFAULT              = 0,
  AC_FLAG_FORCE_CPU_PATH       = 1u << 0,
  AC_FLAG_NO_DEFAULT_WORKSAPCE = 1u << 1,
  AC_FLAG_FORCE_CACHED_KERNEL  = 1u << 2,
  AC_FLAG_IN_TRAFFIC_WARMUP    = 1u << 3,
  AC_FLAG_USE_BY_HOLMES        = 1u << 4,
} acFlags_t;
