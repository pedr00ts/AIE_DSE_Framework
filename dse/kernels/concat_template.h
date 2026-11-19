// concat_template.h -- concatenation kernel of the DSE framework.
#pragma once
#include <adf.h>
using namespace adf;

// Joins two input buffers of ELEMENTS_PER_TILE elements, A then B, into one output buffer
// of twice that size. For layouts that store each channel contiguously, this places the
// channels of one instance after those of the other.
template <unsigned ELEMENTS_PER_TILE, typename TT_DATA = int16>
class concat_template {
public:
    void run(input_buffer<TT_DATA>& in_A, input_buffer<TT_DATA>& in_B, output_buffer<TT_DATA>& out);
    static void registerKernelClass( void ) {
        REGISTER_FUNCTION( concat_template::run );
    }
};
