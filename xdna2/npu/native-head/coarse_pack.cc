#include <aie_api/aie.hpp>

extern "C" void ppmatting_pack_bfp(const bfloat16 *__restrict source, bfloat16 *__restrict output)
{
#ifdef PP_PACK_PANELS
    constexpr int panels = PP_PACK_PANELS;
#else
    constexpr int panels = 2 * 9 * (136 / 8);
#endif
    // Biases remain in BF16 and precede the compressed panel stream.
    aie::store_v(output, aie::load_v<64>(source));
    aie::store_v(output + 64, aie::load_v<64>(source + 64));
    source += 128;
    output += 128;

    aie::set_rounding(aie::rounding_mode::conv_even);
    {
        aie::block_vector_output_buffer_stream<bfp16ebs8, 64> stream(reinterpret_cast<bfp16ebs8 *>(output));
        const auto one = ::broadcast_one_to_v32bfloat16();
        const auto ones = ::concat(one, one);
        for (int i = 0; i < panels; ++i) {
            const auto weight = aie::load_v<64>(source + i * 64);
            const auto packed = ::to_v64bfp16ebs8(::mul_elem_64(weight, ones));
            stream << aie::block_vector<bfp16ebs8, 64>(packed);
        }
        // Supply readable guard bytes for the input stream's last refill.
        for (int i = 0; i < 2; ++i)
            stream << aie::accum<accfloat, 64>(aie::zeros<bfloat16, 64>());
    }
}
