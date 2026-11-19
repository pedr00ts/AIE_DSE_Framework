//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for C7-32: int16, node-major layout.

#pragma once

#include <adf.h>
#include <aie_api/aie.hpp>
#include "aie_arch_compat.h"

using namespace adf;

class max_pool1d_w2 {
public:
  typedef int16 TT_DATA;

  static constexpr unsigned NSAMP  = 1024;
  static constexpr unsigned NNODES = 32;

  // NSPLIT sets the buffer of each firing, which must stay consistent with the output of w1.
  // It is derived from a 32 KB tile, as on the AIE, so the AIE-ML design keeps the same
  // firings and leaves part of its 64 KB unused. MAX_POOL1D_W2_NSPLIT overrides it.
  static constexpr unsigned REF_TILE_BYTES = 32768;

#ifdef MAX_POOL1D_W2_NSPLIT
  static constexpr unsigned NSPLIT = MAX_POOL1D_W2_NSPLIT;
#else
  static constexpr double   BUFFER_SIZE_MULTIPLE = NSAMP * NNODES * 2 * 2 * 2.0 / REF_TILE_BYTES;
  static constexpr unsigned NSPLIT = (unsigned)BUFFER_SIZE_MULTIPLE;   // = 8
#endif

  // The input buffer of one firing must fit the data memory of a tile.
  static_assert((NSAMP / NSPLIT) * NNODES * sizeof(TT_DATA) <= AIE_TILE_DATA_BYTES,
                "max_pool1d_w2 input window exceeds the target tile's data memory");

public:
  max_pool1d_w2( void );

  void run( input_buffer<TT_DATA>&  __restrict data_i,
            output_buffer<TT_DATA>& __restrict data_o);

  static void registerKernelClass( void )
  {
    REGISTER_FUNCTION( max_pool1d_w2::run );
  }
};