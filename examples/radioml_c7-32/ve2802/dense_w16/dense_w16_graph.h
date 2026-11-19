//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE-ML: the shift and output scale of the trained network, ACT_SHIFT_W16 and
// SCALE_ACT_W16 in act_shifts_top.h.

#pragma once

#include <adf.h>
#include "dense_w16.h"
using namespace adf;

class dense_w16_graph : public graph {
public:
  kernel kk;

  port<input>         data_i;
  port<output>        data_o;
  port<direction::in> weights_0;
  port<direction::in> weights_1;
  port<direction::in> biases;

  // NSAMP  = flatten size = 8 time steps × 32 filters = 256
  // NNODES = dense hidden units = 64
  static constexpr unsigned NSAMP    = 256;
  static constexpr unsigned NNODES   = 64;
  static constexpr unsigned NWEIGHTS = NSAMP * NNODES;  // 256×64 = 16384
  static constexpr unsigned NBIASES  = NNODES;          // 64

  dense_w16_graph( void )
  {
    kk = kernel::create_object<dense_w16<NSAMP,NNODES,NWEIGHTS,NBIASES,16>>(2.8858311308e-02f);
    source(kk) = "dense_w16.cpp";
    runtime<ratio>(kk) = 0.9;
    repetition_count(kk) = 1;

    // Data ports single-buffered as well as the RTPs. With double buffers, the data of this
    // layer spread over three tiles on AIE-ML and the run-time faulted on a cross-tile access.
    // A dense layer then no longer overlaps with its neighbours.
    single_buffer(kk.in[0]);
    single_buffer(kk.in[1]);
    single_buffer(kk.in[2]);
    single_buffer(kk.in[3]);
    single_buffer(kk.out[0]);

    connect<> ( data_i,              kk.in[0] );  dimensions(kk.in[0])  = {NSAMP};
    connect<parameter> ( weights_0,  async(kk.in[1]) );
    connect<parameter> ( weights_1,  async(kk.in[2]) );
    connect<parameter> ( biases,     async(kk.in[3]) );
    connect<> ( kk.out[0],           data_o );    dimensions(kk.out[0]) = {NNODES};
  }
};