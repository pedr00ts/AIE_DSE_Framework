//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE: as dense_w16, with the SeLU scale passed to the constructor.

#pragma once

#include <adf.h>
#include <aie_api/aie.hpp>
#include <math.h>

using namespace adf;

template<unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, int ACT_SHIFT=0>
class dense_w17 {
public:
  typedef int16 TT_DATA;

  static constexpr float SELU_SCALE = 1.0507009873554805f;
  static constexpr float SELU_ALPHA = 1.6732632423543772f;

  float scale_act;

public:
  aie::vector<TT_DATA,16> SeLu( aie::vector<TT_DATA,16> v_in );

  dense_w17( float scale_act_val = 1.0f );

  void run( input_buffer<TT_DATA>&  __restrict data_i,
            const TT_DATA              (&weights)[NWEIGHTS],
            const TT_DATA              (&biases)[NNODES],
            output_buffer<TT_DATA>& __restrict data_o);

  static void registerKernelClass( void )
  {
    REGISTER_FUNCTION( dense_w17::run );
  }
};