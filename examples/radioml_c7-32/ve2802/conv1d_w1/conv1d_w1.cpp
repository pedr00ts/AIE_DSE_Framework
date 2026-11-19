// conv1d_w1.cpp
#include <adf.h>
#include <aie_api/aie.hpp>
#include "conv1d_w1.h"

template<unsigned NSAMP, unsigned NNODES, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT, int ACT_SHIFT_BIAS>
conv1d_w1<NSAMP,NNODES,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT,ACT_SHIFT_BIAS>::conv1d_w1(void) {
    aie::set_rounding(aie::rounding_mode::symmetric_inf);
    aie::set_saturation(aie::saturation_mode::saturate);
    invoke_cnt = 0;
    for (int i = 0; i < 2 * NZERO_PAD; i++) left_ctx[i] = 0;
}

template<unsigned NSAMP, unsigned NNODES, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT, int ACT_SHIFT_BIAS>
void conv1d_w1<NSAMP,NNODES,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT,ACT_SHIFT_BIAS>::run(
    input_buffer<TT_DATA>&         __restrict data_iq,
    const TT_DATA                 (&weights)[NWEIGHTS],
    const TT_DATA                 (&biases)[NNODES],
    output_buffer<TT_DATA>&        __restrict data_o)
{
    // -----------------------------------------------------------------------
    // 1. Build the padded buffer: the last samples of the previous firing, then this one.
    // -----------------------------------------------------------------------
    for (int i = 0; i < 2 * NSAMP_PAD; i++) this->local_iq_padded[i] = 0;

    if (this->invoke_cnt > 0) {
        for (int i = 0; i < 2 * NZERO_PAD; i++)
            this->local_iq_padded[i] = this->left_ctx[i];
    }

    int16* ptr_in = data_iq.data();

    for (int i = 0; i < NZERO_PAD; i++) {
        this->left_ctx[2*i]     = ptr_in[2*(NSAMP_REAL - NZERO_PAD + i)];
        this->left_ctx[2*i + 1] = ptr_in[2*(NSAMP_REAL - NZERO_PAD + i) + 1];
    }

    for (int i = 0; i < NSAMP_REAL; i++) {
        this->local_iq_padded[2*(i + NZERO_PAD)]     = ptr_in[2*i];
        this->local_iq_padded[2*(i + NZERO_PAD) + 1] = ptr_in[2*i + 1];
    }

    this->invoke_cnt = (this->invoke_cnt + 1) % NSPLIT;

    // -----------------------------------------------------------------------
    // 2. Convolve using vectorised I/Q deinterleave.
    //
    // local_iq_padded layout: [I0,Q0, I1,Q1, ..., I_{NSAMP_PAD-1},Q_{NSAMP_PAD-1}]
    //
    // For each output position s (16 at a time) and output node out_n:
    //
    //   a. Load 64 int16 (32 IQ pairs) starting at 2*s.
    //      Two 32-element vectors cover samples s..s+15 and s+16..s+31.
    //
    //   b. Deinterleave once:
    //        filter_even → contiguous I channel: [I_s, I_{s+1}, ..., I_{s+15}]
    //        filter_odd  → contiguous Q channel: [Q_s, Q_{s+1}, ..., Q_{s+15}]
    //      Same for the high half (s+16..s+31).
    //
    //   c. For each kernel tap t, use shuffle_down_fill(lo, hi, t) to shift
    //      the window by t positions — gives [I_{s+t}, ..., I_{s+t+15}].
    //
    // This matches the idiom used in conv1d_template and lets the compiler
    // pipeline the inner loop over taps using the AIE vector MAC unit.
    // -----------------------------------------------------------------------

    auto p_out = aie::begin_restrict_vector<16>(data_o);

    for (int out_n = 0; out_n < NNODES; out_n++) {
        // Weight layout: [I_t0..I_t6, Q_t0..Q_t6] for this output node
        const int16* p_wI = weights + out_n * 2 * KERNEL_SIZE;
        const int16* p_wQ = p_wI + KERNEL_SIZE;

        for (int s = 0; s < NSAMP_REAL; s += 16) {
            aie::accum<acc48, 16> acc = aie::zeros<acc48, 16>();

            const int16* base = this->local_iq_padded + 2 * s;

            aie::vector<int16, 32> viq_lo = aie::load_v<32>(base);
            aie::vector<int16, 32> viq_hi;
            
            // The last chunk would read past the padded buffer, so its tail is copied first.
            if (s < NSAMP_REAL - 16) {
                // Safe to load full 32 elements natively
                viq_hi = aie::load_v<32>(base + 32);
            } else {
                // Last chunk: Safely grab the tail without crossing memory boundaries
                alignas(32) int16 safe_tail[32] = {0};
                for (int i = 0; i < 2 * NZERO_PAD; i++) {
                    safe_tail[i] = *(base + 32 + i);
                }
                viq_hi = aie::load_v<32>(safe_tail);
            }

            // Deinterleave: filter_even/odd
            aie::vector<int16, 16> vI_lo = aie::filter_even(viq_lo, 1);
            aie::vector<int16, 16> vI_hi = aie::filter_even(viq_hi, 1);
            aie::vector<int16, 16> vQ_lo = aie::filter_odd(viq_lo,  1);
            aie::vector<int16, 16> vQ_hi = aie::filter_odd(viq_hi,  1);

            // I channel: accumulate K taps
            for (int t = 0; t < KERNEL_SIZE; t++) {
                aie::vector<int16, 16> in_vec = (t == 0)
                    ? vI_lo
                    : aie::shuffle_down_fill(vI_lo, vI_hi, t);
                acc = aie::mac(acc, in_vec, aie::broadcast<int16, 16>(p_wI[t]));
            }

            // Q channel: accumulate K taps
            for (int t = 0; t < KERNEL_SIZE; t++) {
                aie::vector<int16, 16> in_vec = (t == 0)
                    ? vQ_lo
                    : aie::shuffle_down_fill(vQ_lo, vQ_hi, t);
                acc = aie::mac(acc, in_vec, aie::broadcast<int16, 16>(p_wQ[t]));
            }

            aie::vector<int16, 16> vout = aie::add(
                acc.to_vector<int16>(ACT_SHIFT),
                aie::broadcast<int16, 16>(biases[out_n]));
            *p_out++ = aie::max(vout, int16(0));
        }
    }
}