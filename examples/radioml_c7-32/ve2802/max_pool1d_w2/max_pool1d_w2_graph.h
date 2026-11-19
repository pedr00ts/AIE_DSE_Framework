//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE: no memory tile, NNODES=32, NSPLIT=8.
//
// Buffer sizing (AIE1, 32 KB tile, NNODES=32, NSPLIT=8):
//   Input  per firing: NSAMP/NSPLIT × NNODES = 128 × 32 = 4096 int16 = 8 KB  ✓
//   Output per firing: (NSAMP/2)/NSPLIT × NNODES = 64 × 32 = 2048 int16 = 4 KB  ✓

#pragma once

#include <adf.h>
#include "max_pool1d_w2.h"

using namespace adf;

class max_pool1d_w2_graph : public graph {
public:
  kernel kk;

  port<input>  data_i;
  port<output> data_o;

  static constexpr unsigned NSAMP  = max_pool1d_w2::NSAMP;   // 1024
  static constexpr unsigned NNODES = max_pool1d_w2::NNODES;  // 32
  static constexpr unsigned NSPLIT = max_pool1d_w2::NSPLIT;  // 8

  max_pool1d_w2_graph( void )
  {
    kk = kernel::create_object<max_pool1d_w2>();
    source(kk) = "max_pool1d_w2.cpp";
    runtime<ratio>(kk) = 0.9;

    // Each run() triggers NSPLIT=8 kernel firings, consuming one full inference
    // (NSAMP × NNODES = 1024 × 32 = 32768 int16 input elements).
    repetition_count(kk) = NSPLIT;

    single_buffer(kk.in[0]);
    single_buffer(kk.out[0]);

    // Input per firing:  NSAMP/NSPLIT × NNODES = 128 × 32 = 4096 int16
    connect<> ( data_i,    kk.in[0] );
    dimensions(kk.in[0])  = {NSAMP / NSPLIT * NNODES};

    // Output per firing: (NSAMP/2)/NSPLIT × NNODES = 64 × 32 = 2048 int16
    connect<> ( kk.out[0], data_o );
    dimensions(kk.out[0]) = {NSAMP / 2 / NSPLIT * NNODES};
  }
};