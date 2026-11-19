//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE: int16, node-major layout.
//
// Node-major layout means all time samples for a given node are contiguous.
// Because NSAMP is even, we never pool across a node boundary. 
// Thus, we can treat the entire invocation buffer as a flat stream of pairs.

#include <adf.h>
#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>
#include "max_pool1d_w2.h"

max_pool1d_w2::max_pool1d_w2(void)
{
  aie::set_rounding(aie::rounding_mode::symmetric_inf);
  aie::set_saturation(aie::saturation_mode::saturate);
}

void max_pool1d_w2::run(
    input_buffer<TT_DATA>&  __restrict data_i,
    output_buffer<TT_DATA>& __restrict data_o)
{
  auto p_data_i = aie::begin_vector<16>(data_i);
  auto p_data_o = aie::begin_restrict_vector<16>(data_o);

  // Total int16 elements per kernel firing
  static constexpr unsigned TOTAL_SAMPLES = (NSAMP / NSPLIT) * NNODES;
  static constexpr unsigned LOOP_ITERS    = TOTAL_SAMPLES / 32;

  for (unsigned i = 0; i < LOOP_ITERS; i++)
      chess_prepare_for_pipelining
  {
    aie::vector<TT_DATA, 16> v0 = *p_data_i++;
    aie::vector<TT_DATA, 16> v1 = *p_data_i++;
    
    // Unzip step=1 separates even/odd time samples
    auto [even, odd] = aie::interleave_unzip(v0, v1, 1);
    
    // Max pool the adjacent pairs and write sequentially
    *p_data_o++ = aie::max(even, odd);
  }
}