//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE: int16 data, a scalar expf() softmax over the 24 classes,
// and ACT_SHIFT / ACT_SHIFT_BIAS as template parameters.

#pragma once

#include <adf.h>
#include <aie_api/aie.hpp>
#include <math.h>

using namespace adf;

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES,
         int ACT_SHIFT=0, int ACT_SHIFT_BIAS=0>
class dense_w18 {
public:
  typedef int16 TT_DATA;

public:
  // softmax: takes v32int16 (NNODES=24 valid values, 8 zeros padding),
  // computes softmax over the 24 valid values, writes NNODES int16 outputs.
  // Output probabilities are scaled to int16 range: p[i] = round(prob[i] * 32767).
  void softmax( aie::vector<TT_DATA,32> vecA, output_buffer<TT_DATA>& data_o );

  dense_w18( void );

  void run( input_buffer<TT_DATA>&  __restrict data_i,
            const TT_DATA              (&weights)[NWEIGHTS],
            const TT_DATA              (&biases)[NNODES],
            output_buffer<TT_DATA>& __restrict data_o);

  static void registerKernelClass( void )
  {
    REGISTER_FUNCTION( dense_w18::run );
  }
};