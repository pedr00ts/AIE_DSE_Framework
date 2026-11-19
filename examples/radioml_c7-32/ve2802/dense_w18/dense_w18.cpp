//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE: scalar int64 accumulation per output node, which avoids
// the int16 overflow of reduce_add, and softmax on the raw int16 logits. The loops follow
// NSAMP = 64.

#include <adf.h>
#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>
#include <math.h>
#include "dense_w18.h"

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES,
         int ACT_SHIFT, int ACT_SHIFT_BIAS>
dense_w18<NSAMP,NNODES,NWEIGHTS,NBIASES,ACT_SHIFT,ACT_SHIFT_BIAS>::dense_w18(void)
{
  aie::set_rounding(aie::rounding_mode::symmetric_inf);
  aie::set_saturation(aie::saturation_mode::saturate);
}

// ------------------------------------------------------------
// softmax
// ------------------------------------------------------------

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES,
         int ACT_SHIFT, int ACT_SHIFT_BIAS>
void dense_w18<NSAMP,NNODES,NWEIGHTS,NBIASES,ACT_SHIFT,ACT_SHIFT_BIAS>::softmax(
    aie::vector<TT_DATA,32> vecA, output_buffer<TT_DATA>& data_o)
{
  // Softmax is scale-invariant: compute on raw int16 logits.
  float logits[24];
  for (unsigned i = 0; i < NNODES; i++)
    logits[i] = (float)vecA[i];

  float max_val = logits[0];
  for (unsigned i = 1; i < NNODES; i++)
    if (logits[i] > max_val) max_val = logits[i];

  float exp_vals[24];
  float exp_sum = 0.0f;
  for (unsigned i = 0; i < NNODES; i++)
  {
    exp_vals[i] = expf(logits[i] - max_val);
    exp_sum    += exp_vals[i];
  }

  auto itw = aie::begin_vector<8>(data_o);
  aie::vector<TT_DATA,8> out_chunk;
  unsigned out_idx = 0;
  for (unsigned chunk = 0; chunk < NNODES / 8; chunk++)
  {
    for (unsigned i = 0; i < 8; i++)
    {
      float prob   = exp_vals[out_idx] / exp_sum;
      float scaled = prob * 32767.0f;
      int32_t vi   = (int32_t)(scaled + 0.5f);
      if (vi > 32767) vi = 32767;
      out_chunk[i] = (TT_DATA)vi;
      out_idx++;
    }
    *itw++ = out_chunk;
  }
}

// ------------------------------------------------------------
// Run
// ------------------------------------------------------------

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES,
         int ACT_SHIFT, int ACT_SHIFT_BIAS>
void dense_w18<NSAMP,NNODES,NWEIGHTS,NBIASES,ACT_SHIFT,ACT_SHIFT_BIAS>::run(
    input_buffer<TT_DATA>&  __restrict data_i,
    const TT_DATA              (&weights)[NWEIGHTS],
    const TT_DATA              (&biases)[NNODES],
    output_buffer<TT_DATA>& __restrict data_o)
{
  auto p_data   = aie::begin_restrict_vector<16>(data_i);
  auto p_biases = aie::begin_restrict_vector<8>(biases);

  aie::vector<TT_DATA,32> v_reg0   = aie::zeros<TT_DATA,32>();
  aie::vector<TT_DATA,32> bias_reg = aie::zeros<TT_DATA,32>();

  // Load all NSAMP input samples into a local array for scalar dot-product.
  int16_t inp[NSAMP];
  for (unsigned j = 0; j < NSAMP / 16; j++)
  {
    aie::vector<TT_DATA,16> v = *p_data++;
    for (unsigned k = 0; k < 16; k++)
      inp[j*16 + k] = v[k];
  }

  // Compute dot product for each output node using int64 accumulator.
  // Shift once after full accumulation to avoid per-lane int16 overflow.
  for (unsigned iter = 0; iter < NNODES; iter++)
  {
    int64_t acc = 0;
    for (unsigned j = 0; j < NSAMP; j++)
      acc += (int64_t)inp[j] * (int64_t)weights[iter * NSAMP + j];

    int64_t shifted = acc >> ACT_SHIFT;
    if (shifted >  32767) shifted =  32767;
    if (shifted < -32768) shifted = -32768;
    v_reg0.set((TT_DATA)shifted, iter);
  }

  // Add bias and apply softmax.
  // bias_reg uses three 8-element inserts to cover 24 classes.
  bias_reg.insert<8>(0, *p_biases++);
  bias_reg.insert<8>(1, *p_biases++);
  bias_reg.insert<8>(2, *p_biases++);
  softmax(aie::add(v_reg0, bias_reg), data_o);
}