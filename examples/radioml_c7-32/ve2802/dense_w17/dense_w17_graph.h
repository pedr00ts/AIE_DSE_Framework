//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE-ML: the shift and output scale of the trained network, ACT_SHIFT_W17 and
// SCALE_ACT_W17 in act_shifts_top.h.

#pragma once

#include <adf.h>
#include "dense_w17.h"
using namespace adf;

class dense_w17_graph : public graph {
public:
  kernel kk;

  port<input>         data_i;
  port<output>        data_o;
  port<direction::in> weights;
  port<direction::in> biases;

  // NNODES = 64, both the input and the output dimension of this layer
  static constexpr unsigned NNODES   = 64;
  static constexpr unsigned NWEIGHTS = NNODES * NNODES;  // 64×64 = 4096
  static constexpr unsigned NBIASES  = NNODES;           // 64

  dense_w17_graph( void )
  {
    kk = kernel::create_object<dense_w17<NNODES,NWEIGHTS,NBIASES,14>>(9.3566911630e-03f);
    source(kk) = "dense_w17.cpp";
    runtime<ratio>(kk) = 0.9;
    repetition_count(kk) = 1;

    // Data ports single-buffered as well as the RTPs. With double buffers, the data of this
    // layer spread over three tiles on AIE-ML and the run-time faulted on a cross-tile access.
    // A dense layer then no longer overlaps with its neighbours.
    single_buffer(kk.in[0]);
    single_buffer(kk.in[1]);
    single_buffer(kk.in[2]);
    single_buffer(kk.out[0]);

    connect<> ( data_i,           kk.in[0] );  dimensions(kk.in[0])  = {NNODES};
    connect<parameter> ( weights, async(kk.in[1]) );
    connect<parameter> ( biases,  async(kk.in[2]) );
    connect<> ( kk.out[0],        data_o );    dimensions(kk.out[0]) = {NNODES};
  }
};