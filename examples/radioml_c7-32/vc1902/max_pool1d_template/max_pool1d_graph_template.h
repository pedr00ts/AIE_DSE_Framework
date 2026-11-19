//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for the AIE, with 32 KB of data memory per tile.
//
//    BUFFER_SIZE_MULTIPLE drives NSPLIT, which is the number of kernel invocations
//    needed to process one full input iteration while keeping every IO buffer within
//    the tile's local memory.
//
//    Buffer size accounting per direction (input or output):
//      bytes = (NSAMP / NSPLIT) × NNODES × 2 (bytes/int16) × 2 (ping-pong)
//    The ×2 margin below further ensures buffers occupy at most two memory banks,
//    leaving room for stack and other kernel data:
//      total_bytes = NSAMP × NNODES × 2 × 2 × 2 / NSPLIT ≤ 32768
//    → NSPLIT ≥ NSAMP × NNODES × 8 / 32768  (= BUFFER_SIZE_MULTIPLE)
//    → NSPLIT = ceil(BUFFER_SIZE_MULTIPLE)
//
//    Example — w4 (NSAMP=512, NNODES=32):
//      BUFFER_SIZE_MULTIPLE = 512 × 32 × 8 / 32768 = 4.0  → NSPLIT = 4
//
// Requires ceil_constexpr.h (constexpr ceiling-division helper).

#pragma once

#include <adf.h>
#include "max_pool1d_template.h"
#include "ceil_constexpr.h"

using namespace adf;

template <unsigned NSAMP, unsigned NNODES>
class max_pool1d_graph_template : public graph {
public:
  kernel kk;

  port<input>  data_i;
  port<output> data_o;

  // AIE1 local tile = 32 KB (32768 bytes).
  // Factor breakdown:
  //   NSAMP*NNODES : total int16 elements for this pool layer
  //   ×2           : 2 bytes per int16
  //   ×2           : ping-pong double buffering
  //   ×2           : two-bank margin
  //   /32768       : tile capacity in bytes (AIE1)
  static constexpr double   BUFFER_SIZE_MULTIPLE = NSAMP * NNODES * 2.0 * 2.0 * 2.0 / 32768.0;
  static constexpr unsigned NSPLIT               = ceil_constexpr(BUFFER_SIZE_MULTIPLE);

  max_pool1d_graph_template( void )
  {
    kk = kernel::create_object<max_pool1d_template<NSAMP, NNODES, NSPLIT>>();
    source(kk) = "max_pool1d_template.cpp";
    runtime<ratio>(kk) = 0.9;

    // The kernel is invoked NSPLIT times per app-level run() call.
    // Each invocation handles (NSAMP/NSPLIT) input sample-rows and
    // produces (NSAMP/NSPLIT/2) output sample-rows.
    repetition_count(kk) = NSPLIT;

    connect<>( data_i,    kk.in[0] );   dimensions(kk.in[0])  = { (NSAMP / NSPLIT)     * NNODES };
    connect<>( kk.out[0], data_o   );   dimensions(kk.out[0]) = { (NSAMP / NSPLIT / 2) * NNODES };
  }
};