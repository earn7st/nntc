#pragma once
#include "model.h"
#include "astcenc_internal.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace nntc_astc
{
inline void check(astcenc_error error)
{
    if (error != ASTCENC_SUCCESS)
        throw std::runtime_error(astcenc_get_error_string(error));
}

struct Codec
{
    int side;
    std::unique_ptr<block_size_descriptor> layout;
    std::unique_ptr<astcenc_context, decltype(&astcenc_context_free)> context;
    unsigned workers;
    explicit Codec(int size, unsigned threads = 1)
        : side(size), layout(new block_size_descriptor), context(nullptr, astcenc_context_free), workers(threads)
    {
        init_block_size_descriptor(size, size, 1, false, 4, 1.0f, *layout);
        astcenc_config config;
        check(astcenc_config_init(ASTCENC_PRF_LDR, size, size, 1, 60, 0, &config));
        astcenc_context* ptr = nullptr;
        check(astcenc_context_alloc(&config, workers, &ptr));
        context.reset(ptr);
    }

    void seed(const Model& m, size_t level, std::vector<uint8_t>& blocks)
    {
        const auto& p = m.planes[level];
        std::vector<uint8_t> rgba(size_t(p.w0) * p.h0 * 4, 0);
        for (size_t t = 0; t < rgba.size() / 4; ++t)
        {
            rgba[t * 4 + 3] = 255;
            std::copy_n(&m.k0[level][t * m.c0], m.c0, &rgba[t * 4]);
        }
        compress_rgba(p.w0, p.h0, rgba, blocks);
    }

    void compress_rgba(int width, int height, std::vector<uint8_t>& rgba, std::vector<uint8_t>& blocks)
    {
        void* slice = rgba.data();
        astcenc_image image{unsigned(width), unsigned(height), 1, ASTCENC_TYPE_U8, &slice};
        astcenc_swizzle swizzle{ASTCENC_SWZ_R, ASTCENC_SWZ_G, ASTCENC_SWZ_B, ASTCENC_SWZ_A};
        blocks.resize(size_t((width + side - 1) / side) * ((height + side - 1) / side) * 16);
        std::vector<astcenc_error> errors(workers);
        std::vector<std::thread> pool;
        auto compress = [&](unsigned id) {
            errors[id] = astcenc_compress_image(context.get(), &image, &swizzle, blocks.data(), blocks.size(), id);
        };
        for (unsigned id = 1; id < workers; ++id)
            pool.emplace_back(compress, id);
        compress(0);
        for (auto& thread : pool)
            thread.join();
        for (auto error : errors)
            check(error);
        check(astcenc_compress_reset(context.get()));
    }
};

// Match the U8 LDR decode used by the Unity comparison baker.
inline void decode(const Codec& codec, const symbolic_compressed_block& block, const Model& m,
                   std::vector<float>& values, std::vector<uint8_t>& indices)
{
    image_block pixels;
    pixels.decode_unorm8 = true;
    decompress_symbolic_block(ASTCENC_PRF_LDR, *codec.layout, 0, 0, 0, block, pixels);
    const float* lanes[] = {pixels.data_r, pixels.data_g, pixels.data_b, pixels.data_a};
    for (int t = 0; t < codec.side * codec.side; ++t)
        for (int c = 0; c < m.c0; ++c)
        {
            int i = t * m.c0 + c;
            indices[i] = uint8_t(std::lround(lanes[c][t] * 255.0f));
            values[i] = float(double(m.lo0[c]) + indices[i] / 255.0 * (double(m.hi0[c]) - m.lo0[c]));
        }
}

}
