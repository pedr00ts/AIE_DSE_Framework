//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for C7-32 on the AIE-ML: the shift of the trained network, ACT_SHIFT_W18 in act_shifts_top.h.

#pragma once

#include <adf.h>
#include "dense_w18.h"
using namespace adf;

class dense_w18_graph : public graph {
public:
  kernel kk;

  port<input>         data_i;
  port<output>        data_o;
  port<direction::in> weights;
  port<direction::in> biases;

  // NSAMP  = w17 output = 64
  // NNODES = 24 classes
  static constexpr unsigned NSAMP    = 64;
  static constexpr unsigned NNODES   = 24;
  static constexpr unsigned NWEIGHTS = NSAMP * NNODES;  // 64×24 = 1536
  static constexpr unsigned NBIASES  = NNODES;          // 24

  dense_w18_graph( void )
  {
    kk = kernel::create_object<dense_w18<NSAMP,NNODES,NWEIGHTS,NBIASES,15>>();
    source(kk) = "dense_w18.cpp";
    runtime<ratio>(kk) = 0.9;
    repetition_count(kk) = 1;

    // Data ports single-buffered as well as the RTPs. With double buffers, the data of this
    // layer spread over three tiles on AIE-ML and the run-time faulted on a cross-tile access.
    // A dense layer then no longer overlaps with its neighbours.
    single_buffer(kk.in[0]);
    single_buffer(kk.in[1]);
    single_buffer(kk.in[2]);
    single_buffer(kk.out[0]);

    connect<> ( data_i,           kk.in[0] );  dimensions(kk.in[0])  = {NSAMP};
    connect<parameter> ( weights, async(kk.in[1]) );
    connect<parameter> ( biases,  async(kk.in[2]) );
    connect<> ( kk.out[0],        data_o );    dimensions(kk.out[0]) = {NNODES};
  }
};