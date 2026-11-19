// aie_arch_compat.h -- accumulator type and tile memory of the target AIE generation.
//
// Every int16 x int16 product reaches 2^30, and the kernels accumulate many of them before
// shifting down:
//     conv1d_w1        2 ch x 7 taps  =  14 terms -> ~2^34
//     conv1d_template  32 ch x 7 taps = 224 terms -> ~2^38
//     dense_w16        NSAMP = 256    = 256 terms -> ~2^38
//     dense_w17        NNODES = 64    =  64 terms -> ~2^36
// All exceed 32 bits. The AIE (VC1902) provides acc48 and acc80, the AIE-ML (VE2802) acc32
// and acc64, so the kernels accumulate in mac_acc_t: acc48 on the AIE, acc64 on the AIE-ML.
// dense_w18 accumulates in a scalar int64_t, and the pooling and concatenation kernels
// accumulate nothing.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

// __AIE_ARCH__ is defined by the AI Engine compiler: 10 for the AIE, 20 for the AIE-ML and
// 21 for the AIE-MLv2. AIE_COMPAT_FORCE_ACC64 selects acc64 regardless.
#if defined(AIE_COMPAT_FORCE_ACC64)
  using mac_acc_t = acc64;
#elif defined(__AIE_ARCH__) && (__AIE_ARCH__ >= 20)
  using mac_acc_t = acc64;
#else
  using mac_acc_t = acc48;
#endif

using conv_acc_t = mac_acc_t;

// Data memory of one tile.
#if defined(__AIE_ARCH__) && (__AIE_ARCH__ >= 20)
  static constexpr unsigned AIE_TILE_DATA_BYTES = 65536;
#else
  static constexpr unsigned AIE_TILE_DATA_BYTES = 32768;
#endif
