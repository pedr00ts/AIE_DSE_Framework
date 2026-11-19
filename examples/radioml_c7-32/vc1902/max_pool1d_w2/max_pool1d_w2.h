//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for C7-32 on the AIE: int16, node-major layout.

#pragma once

#include <adf.h>
#include <aie_api/aie.hpp>

using namespace adf;

class max_pool1d_w2 {
public:
  typedef int16 TT_DATA;

  static constexpr unsigned NSAMP  = 1024;
  static constexpr unsigned NNODES = 32;

  // AIE1 local tile = 32KB
  static constexpr double   BUFFER_SIZE_MULTIPLE = NSAMP*NNODES*2*2*2.0/32768;
  static constexpr unsigned NSPLIT = (unsigned)BUFFER_SIZE_MULTIPLE;  // = 8

public:
  max_pool1d_w2( void );

  void run( input_buffer<TT_DATA>&  __restrict data_i,
            output_buffer<TT_DATA>& __restrict data_o);

  static void registerKernelClass( void )
  {
    REGISTER_FUNCTION( max_pool1d_w2::run );
  }
};