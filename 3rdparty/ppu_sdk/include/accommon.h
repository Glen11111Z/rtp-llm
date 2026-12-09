#pragma once

typedef enum {
  AC_BACKEND_CPU = 0,
  AC_BACKEND_CUDA = 1,
  AC_BACKEND_PPU = 2,
} acBackend_t;

typedef enum {
  AC_FLAG_DEFAULT              = 0,
  AC_FLAG_FORCE_CPU_PATH       = 1u << 0,
  AC_FLAG_NO_DEFAULT_WORKSAPCE = 1u << 1,
  AC_FLAG_FORCE_CACHED_KERNEL  = 1u << 2,
  AC_FLAG_IN_TRAFFIC_WARMUP    = 1u << 3,
} acFlags_t;
