// conv1d_template.cpp
#include <adf.h>
#include <aie_api/aie.hpp>
#include "conv1d_template.h"
#include "aie_arch_compat.h"   // conv_acc_t: acc48 on AIE1, acc64 on AIE-ML

template<unsigned NSAMP, unsigned IN_CHANNELS, unsigned OUT_CHANNELS, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT>
conv1d_template<NSAMP,IN_CHANNELS,OUT_CHANNELS,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT>::conv1d_template(void) {
  aie::set_rounding(aie::rounding_mode::symmetric_inf);
  aie::set_saturation(aie::saturation_mode::saturate);
  invoke_cnt = 0;
  for (int i = 0; i < (int)(IN_CHANNELS * NZERO_PAD); i++) left_ctx[i] = 0;
}

template<unsigned NSAMP, unsigned IN_CHANNELS, unsigned OUT_CHANNELS, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT>
void conv1d_template<NSAMP,IN_CHANNELS,OUT_CHANNELS,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT>::run(
    input_buffer<TT_DATA>&        __restrict data_i,
    const TT_DATA              (&weights)[NWEIGHTS],
    const TT_DATA              (&biases)[OUT_CHANNELS],
    output_buffer<TT_DATA>&       __restrict data_o)
{
  for (int i = 0; i < (int)(IN_CHANNELS * NSAMP_PAD); i++) this->local_padded_buf[i] = 0;

  const TT_DATA* p_in = data_i.data();

  if (this->invoke_cnt > 0) {
      for (unsigned k = 0; k < IN_CHANNELS; k++) {
          TT_DATA* dst = this->local_padded_buf + k * NSAMP_PAD;
          const TT_DATA* ctx = this->left_ctx + k * NZERO_PAD;
          for (unsigned j = 0; j < NZERO_PAD; j++) dst[j] = ctx[j];
      }
  }

  for (unsigned k = 0; k < IN_CHANNELS; k++) {
      TT_DATA* dst = this->local_padded_buf + k * NSAMP_PAD + NZERO_PAD;
      if (NSAMP >= 128) {
          unsigned chunk_len = NSAMP_S / 2;
          unsigned chunk_stride = chunk_len * IN_CHANNELS;
          const TT_DATA* src0 = p_in + 0 * chunk_stride + k * chunk_len;
          const TT_DATA* src1 = p_in + 1 * chunk_stride + k * chunk_len;
          for (unsigned j = 0; j < chunk_len; j++) {
              dst[j]             = src0[j];
              dst[j + chunk_len] = src1[j];
          }
      } else {
          const TT_DATA* src = p_in + k * NSAMP_S;
          for (unsigned j = 0; j < NSAMP_S; j++) dst[j] = src[j];
      }
  }

  for (unsigned k = 0; k < IN_CHANNELS; k++) {
      TT_DATA* dst_payload = this->local_padded_buf + k * NSAMP_PAD + NZERO_PAD;
      TT_DATA* ctx = this->left_ctx + k * NZERO_PAD;
      for (unsigned j = 0; j < NZERO_PAD; j++) {
          ctx[j] = dst_payload[NSAMP_S - NZERO_PAD + j];
      }
  }

  this->invoke_cnt = (this->invoke_cnt + 1) % NSPLIT;

  auto p_out = aie::begin_restrict_vector<16>(data_o);
  for (unsigned out_n = 0; out_n < OUT_CHANNELS; out_n++) {
    // Weights of output channel out_n: IN_CHANNELS x KERNEL_SIZE, input channel by input channel.
    const TT_DATA* p_w_out = weights + out_n * IN_CHANNELS * KERNEL_SIZE; 
    
    for (unsigned s = 0; s < NSAMP_S; s += 16) {
      aie::accum<conv_acc_t,16> acc = aie::zeros<conv_acc_t,16>();
      
      // Accumulate over all input channels.
      for (unsigned in_k = 0; in_k < IN_CHANNELS; in_k++) { 
        const TT_DATA* p_in_pad = this->local_padded_buf + in_k * NSAMP_PAD + s;
        aie::vector<TT_DATA,16> v_lo = aie::load_v<16>(p_in_pad);
        aie::vector<TT_DATA,16> v_hi = aie::load_v<16>(p_in_pad + 16);
        for (unsigned t = 0; t < KERNEL_SIZE; t++) {
          aie::vector<TT_DATA,16> in_vec = (t == 0) ? v_lo : aie::shuffle_down_fill(v_lo, v_hi, t);
          TT_DATA w = p_w_out[in_k * KERNEL_SIZE + t];
          acc = aie::mac(acc, in_vec, aie::broadcast<TT_DATA,16>(w));
        }
      }
      aie::vector<TT_DATA,16> vout = aie::add(
          acc.to_vector<TT_DATA>(ACT_SHIFT),
          aie::broadcast<TT_DATA,16>(biases[out_n]));
      *p_out++ = aie::max(vout, TT_DATA(0));
    }
  }
}