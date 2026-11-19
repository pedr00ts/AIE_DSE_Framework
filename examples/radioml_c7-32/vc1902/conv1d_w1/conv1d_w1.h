// conv1d_w1.h
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

using namespace adf;

template<unsigned NSAMP, unsigned NNODES, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT,
         int ACT_SHIFT=0, int ACT_SHIFT_BIAS=0>
class conv1d_w1 {
public:
  typedef int16 TT_DATA;
private:
  static constexpr int NSAMP_REAL = NSAMP / (2 * NSPLIT); 
  static constexpr int NZERO_PAD  = 3;         
  static constexpr int NSAMP_PAD  = NSAMP_REAL + 2 * NZERO_PAD;

  alignas(32) TT_DATA local_iq_padded[2 * NSAMP_PAD];
  alignas(16) TT_DATA left_ctx[2 * NZERO_PAD];
  int invoke_cnt;

public:
  conv1d_w1( void );
  void run( input_buffer<TT_DATA>&         __restrict data_iq,
            const TT_DATA                 (&weights)[NWEIGHTS],
            const TT_DATA                 (&biases)[NNODES],
            output_buffer<TT_DATA>&        __restrict data_o);

  static void registerKernelClass( void ) { REGISTER_FUNCTION( conv1d_w1::run ); }
};