//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE-ML: int16 data, SeLU dequantised with scale_act, and the
// sizes of the 32-filter network (NSAMP = 256, NNODES = 64).

#include <adf.h>
#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>
#include <math.h>
#include "dense_w16.h"
#include "aie_arch_compat.h"   // mac_acc_t: acc48 on AIE1, acc64 on AIE-ML

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, int ACT_SHIFT>
dense_w16<NSAMP,NNODES,NWEIGHTS,NBIASES,ACT_SHIFT>::dense_w16(float scale_act_val)
{
  aie::set_rounding(aie::rounding_mode::symmetric_inf);
  aie::set_saturation(aie::saturation_mode::saturate);
  scale_act = scale_act_val;
}

// ------------------------------------------------------------
// SeLU
// ------------------------------------------------------------

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, int ACT_SHIFT>
aie::vector<typename dense_w16<NSAMP,NNODES,NWEIGHTS,NBIASES,ACT_SHIFT>::TT_DATA,16>
dense_w16<NSAMP,NNODES,NWEIGHTS,NBIASES,ACT_SHIFT>::SeLu(aie::vector<TT_DATA,16> v_in)
{
  const float inv_scale = scale_act;
  const float scale_out = 1.0f / scale_act;

  aie::vector<TT_DATA,16> result;
  for (int i = 0; i < 16; i++)
  {
    float x = (float)v_in[i] * inv_scale;
    float y = (x >= 0.0f)
            ? SELU_SCALE * x
            : SELU_SCALE * SELU_ALPHA * (expf(x) - 1.0f);
    float yq = y * scale_out;
    int32_t yi = (int32_t)(yq >= 0.0f ? yq + 0.5f : yq - 0.5f);
    if (yi >  32767) yi =  32767;
    if (yi < -32768) yi = -32768;
    result[i] = (TT_DATA)yi;
  }
  return result;
}

// ------------------------------------------------------------
// Run
// ------------------------------------------------------------

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, int ACT_SHIFT>
void dense_w16<NSAMP,NNODES,NWEIGHTS,NBIASES,ACT_SHIFT>::run(
    input_buffer<TT_DATA>&  __restrict data_i,
    const TT_DATA              (&weights_0)[NWEIGHTS/2],
    const TT_DATA              (&weights_1)[NWEIGHTS/2],
    const TT_DATA              (&biases)[NBIASES],
    output_buffer<TT_DATA>& __restrict data_o)
{
  auto p_data_i   = aie::begin_vector_circular<16>(data_i);
  auto p_data_o   = aie::begin_restrict_vector<16>(data_o);
  // The RTP arrays are not guaranteed 32-byte aligned on AIE-ML, so the weights and biases
  // are read through raw pointers with unaligned loads.
  const TT_DATA*  p_biases = biases;

  aie::vector<TT_DATA,16>  data_reg0, data_reg1, data_reg2;
  aie::vector<TT_DATA,16>  weights_reg;
  aie::accum<mac_acc_t,16>     acc_reg;

  // SG_SIZE: number of weight elements per sub-group.
  // Each sub-group computes 16 output nodes over all NSAMP input elements.
  // For each input element, 16 weights are loaded (one per output node).
  // Total per sub-group: NSAMP * 16 weights.
  // With NSAMP=256: SG_SIZE = 256*16 = 4096.
  static constexpr unsigned SG_SIZE = NSAMP * 16;

  // Number of sub-groups per half = (NNODES/2) / 16
  // With NNODES=64: 32/16 = 2.
  static constexpr unsigned N_SG_HALF = NNODES / 2 / 16;

  // ---- N_SG_HALF sub-groups from weights_0 (outputs 0..NNODES/2-1) ----
  for (unsigned sg = 0; sg < N_SG_HALF; sg++)
  {
    const TT_DATA* p_w = weights_0 + sg * SG_SIZE;
    acc_reg  = aie::zeros<mac_acc_t,16>();

    for ( unsigned iter=0; iter < NSAMP/16; iter++)
    {
      data_reg0 = *p_data_i++;
      data_reg1 = *p_data_i;

      for ( unsigned n=0; n < 8; n++)
          chess_loop_range(8,)
          chess_prepare_for_pipelining
      {
          data_reg2 = aie::shuffle_down_fill(data_reg0, data_reg1, n);
          weights_reg = aie::load_unaligned_v<16>(p_w); p_w += 16;
          acc_reg = aie::mac(acc_reg, data_reg2, weights_reg);
      }
      for ( unsigned n=0; n < 8; n++)
          chess_loop_range(8,)
          chess_prepare_for_pipelining
      {
          data_reg2 = aie::shuffle_down_fill(data_reg0, data_reg1, n+8);
          weights_reg = aie::load_unaligned_v<16>(p_w); p_w += 16;
          acc_reg = aie::mac(acc_reg, data_reg2, weights_reg);
      }
    }

    aie::vector<TT_DATA,16> vout = acc_reg.to_vector<TT_DATA>(ACT_SHIFT);
    vout = aie::add(vout, aie::load_unaligned_v<16>(p_biases)); p_biases += 16;
    *p_data_o++ = SeLu(vout);
  }

  // ---- N_SG_HALF sub-groups from weights_1 (outputs NNODES/2..NNODES-1) ----
  for (unsigned sg = 0; sg < N_SG_HALF; sg++)
  {
    const TT_DATA* p_w = weights_1 + sg * SG_SIZE;
    acc_reg  = aie::zeros<mac_acc_t,16>();

    for ( unsigned iter=0; iter < NSAMP/16; iter++)
    {
      data_reg0 = *p_data_i++;
      data_reg1 = *p_data_i;

      for ( unsigned n=0; n < 8; n++)
          chess_loop_range(8,)
          chess_prepare_for_pipelining
      {
          data_reg2 = aie::shuffle_down_fill(data_reg0, data_reg1, n);
          weights_reg = aie::load_unaligned_v<16>(p_w); p_w += 16;
          acc_reg = aie::mac(acc_reg, data_reg2, weights_reg);
      }
      for ( unsigned n=0; n < 8; n++)
          chess_loop_range(8,)
          chess_prepare_for_pipelining
      {
          data_reg2 = aie::shuffle_down_fill(data_reg0, data_reg1, n+8);
          weights_reg = aie::load_unaligned_v<16>(p_w); p_w += 16;
          acc_reg = aie::mac(acc_reg, data_reg2, weights_reg);
      }
    }

    aie::vector<TT_DATA,16> vout = acc_reg.to_vector<TT_DATA>(ACT_SHIFT);
    vout = aie::add(vout, aie::load_unaligned_v<16>(p_biases)); p_biases += 16;
    *p_data_o++ = SeLu(vout);
  }
}