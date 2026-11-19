//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE: int16 data with the accumulator of
// aie_arch_compat.h, the shift as a
// template parameter and the SeLU scale passed to the constructor.

#pragma once

#include <adf.h>
#include <aie_api/aie.hpp>
#include <math.h>

using namespace adf;

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES,
         int ACT_SHIFT=0>
class dense_w16 {
public:
  typedef int16 TT_DATA;

  static constexpr float SELU_SCALE = 1.0507009873554805f;
  static constexpr float SELU_ALPHA = 1.6732632423543772f;

  // Physical scale: 1 int16 count = scale_act in float units
  // = scale_i * scale_w * 2^ACT_SHIFT
  // Set by the constructor, from SCALE_ACT_W16 in act_shifts_top.h.
  float scale_act;

public:
  aie::vector<TT_DATA,16> SeLu( aie::vector<TT_DATA,16> v_in );

  dense_w16( float scale_act_val = 1.0f );

  void run( input_buffer<TT_DATA>&  __restrict data_i,
            const TT_DATA              (&weights_0)[NWEIGHTS/2],
            const TT_DATA              (&weights_1)[NWEIGHTS/2],
            const TT_DATA              (&biases)[NBIASES],
            output_buffer<TT_DATA>& __restrict data_o);

  static void registerKernelClass( void )
  {
    REGISTER_FUNCTION( dense_w16::run );
  }
};