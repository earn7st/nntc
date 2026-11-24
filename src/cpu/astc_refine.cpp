#include "cpu/astc_refine.h"
#include "cpu/block_objective.h"
#include "cpu/cpu_backend.h"
#include "astcenc_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace nntc_cpu
{
namespace
{
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check(astcenc_error error)
{
    if (error != ASTCENC_SUCCESS)
        throw std::runtime_error(astcenc_get_error_string(error));
}

struct Codec
{
    int side;
    std::unique_ptr<block_size_descriptor> layout;
    std::unique_ptr<astcenc_context, decltype(&astcenc_context_free)> context;
    explicit Codec(int size) : side(size), layout(new block_size_descriptor), context(nullptr, astcenc_context_free)
    {
        init_block_size_descriptor(size, size, 1, false, 4, 1.0f, *layout);
        astcenc_config config;
        check(astcenc_config_init(ASTCENC_PRF_LDR, size, size, 1, 60, 0, &config));
        astcenc_context *ptr = nullptr;
        check(astcenc_context_alloc(&config, 1, &ptr));
        context.reset(ptr);
    }

    void seed(const CpuPlane &p, const Model &m, size_t level, std::vector<uint8_t> &blocks)
    {
        std::vector<uint8_t> rgba(size_t(p.w0) * p.h0 * 4, 0);
        for (size_t t = 0; t < rgba.size() / 4; ++t)
        {
            rgba[t * 4 + 3] = 255;
            std::copy_n(&m.k0[level][t * m.c0], m.c0, &rgba[t * 4]);
        }
        void *slice = rgba.data();
        astcenc_image image{unsigned(p.w0), unsigned(p.h0), 1, ASTCENC_TYPE_U8, &slice};
        astcenc_swizzle swizzle{ASTCENC_SWZ_R, ASTCENC_SWZ_G, ASTCENC_SWZ_B, ASTCENC_SWZ_A};
        blocks.resize(size_t((p.w0 + side - 1) / side) * ((p.h0 + side - 1) / side) * 16);
        check(astcenc_compress_image(context.get(), &image, &swizzle, blocks.data(), blocks.size(), 0));
        check(astcenc_compress_reset(context.get()));
    }
};

// Match the U8 LDR decode used by the Unity comparison baker.
void decode(const Codec &codec, const symbolic_compressed_block &block, const Model &m, std::vector<float> &values,
            std::vector<uint8_t> &indices)
{
    image_block pixels;
    pixels.decode_unorm8 = true;
    decompress_symbolic_block(ASTCENC_PRF_LDR, *codec.layout, 0, 0, 0, block, pixels);
    const float *lanes[] = {pixels.data_r, pixels.data_g, pixels.data_b, pixels.data_a};
    for (int t = 0; t < codec.side * codec.side; ++t)
        for (int c = 0; c < m.c0; ++c)
        {
            int i = t * m.c0 + c;
            indices[i] = uint8_t(std::lround(lanes[c][t] * 255.0f));
            values[i] = float(double(m.lo0[c]) + indices[i] / 255.0 * (double(m.hi0[c]) - m.lo0[c]));
        }
}

void install(CpuPlane &p, const Model &m, int gx, int gy, const std::vector<float> &values,
             const std::vector<uint8_t> &indices)
{
    int side = m.astc_block;
    for (int y = 0; y < side && gy * side + y < p.h0; ++y)
        for (int x = 0; x < side && gx * side + x < p.w0; ++x)
            for (int c = 0; c < m.c0; ++c)
            {
                size_t i = (size_t(gy * side + y) * p.w0 + gx * side + x) * m.c0 + c;
                int j = (y * side + x) * m.c0 + c;
                p.v0[i] = values[j];
                p.k0[i] = indices[j];
                p.cg0_x[i] = double(values[j]) - p.q0_prev[i];
            }
}

void pack_error(CpuModel *d, const Model &m, double &psnr, size_t &count)
{
    double se = 0;
    count = 0;
    for (size_t l = 0; l < m.planes.size(); ++l)
        for (size_t i = 0; i < m.k0[l].size(); ++i)
        {
            double e = int(d->planes[l].k0[i]) - int(m.k0[l][i]);
            se += e * e;
            ++count;
        }
    psnr = se ? 10 * std::log10(255.0 * 255 * count / se) : 100;
}

double improve(const Codec &codec, CpuPlane &p, const Model &m, int gx, int gy, uint8_t *bytes)
{
    symbolic_compressed_block block{};
    physical_to_symbolic(*codec.layout, bytes, block);
    if (block.block_type != SYM_BTYPE_NONCONST)
        return 0;
    int side = codec.side, n = side * side * m.c0;
    std::vector<double> matrix(size_t(n) * n), grad(n), dv(n), uv(n), change(n);
    assemble_block_objective(side, p.stencil0.data(), p.grad0.data(), p.q0_prev.data(), p.w0, p.h0, m.c0, gx, gy,
                             p.cg0_x.data(), p.v0.data(), matrix.data(), grad.data(), dv.data(), uv.data());
    std::vector<float> original(n), candidate(n);
    std::vector<uint8_t> indices(n);
    decode(codec, block, m, original, indices);
    // Every candidate is measured against the block at entry. Only stencil neighbours contribute.
    std::vector<int> columns, offsets(n + 1);
    std::vector<double> coefficients;
    for (int i = 0; i < n; ++i)
    {
        grad[i] += uv[i];
        for (int j = 0; j < n; ++j)
            if (matrix[i * n + j] != 0)
            {
                columns.push_back(j);
                coefficients.push_back(matrix[i * n + j]);
            }
        offsets[i + 1] = int(columns.size());
    }
    double best = 0;
    auto evaluate = [&]() {
        decode(codec, block, m, candidate, indices);
        for (int i = 0; i < n; ++i)
            change[i] = double(candidate[i]) - original[i];
        double energy = 0;
        for (int i = 0; i < n; ++i)
            if (change[i] != 0)
            {
                double row = 2 * grad[i];
                for (int k = offsets[i]; k < offsets[i + 1]; ++k)
                    row += coefficients[k] * change[columns[k]];
                energy += change[i] * row;
            }
        return energy;
    };
    auto search = [&](uint8_t &field, const uint8_t *alphabet, unsigned count, bool endpoint) {
        const int center = field;
        uint8_t selected = field;
        auto try_value = [&](int value) {
            field = uint8_t(value);
            const double energy = evaluate();
            if (energy < best)
            {
                best = energy;
                selected = field;
            }
            return energy;
        };
        if (endpoint)
        {
            int low = -1, high = 256;
            for (unsigned k = 0; k < count; ++k)
            {
                const int value = alphabet[k];
                if (value < center)
                    low = std::max(low, value);
                if (value > center)
                    high = std::min(high, value);
            }
            const double base = best;
            double left = base, right = base;
            if (low >= 0)
                left = try_value(low);
            if (high <= 255)
                right = try_value(high);
            // Fit the 1D quadratic through the decoded neighbours. Endpoint modes can
            // change interpretation, so its quantized vertex is only a proposal.
            if (low >= 0 && high <= 255)
            {
                const double a = (base - left) / (center - low), b = (right - base) / (high - center);
                const double curvature = (b - a) / (high - low);
                if (curvature > 0)
                {
                    const double vertex = (center + low) * 0.5 - a / (2 * curvature);
                    int nearest = alphabet[0];
                    for (unsigned k = 1; k < count; ++k)
                        if (std::abs(alphabet[k] - vertex) < std::abs(nearest - vertex))
                            nearest = alphabet[k];
                    if (nearest != center && nearest != low && nearest != high)
                        try_value(nearest);
                }
            }
        }
        else
        {
            for (unsigned k = 0; k < count; ++k)
                if (alphabet[k] != center)
                    try_value(alphabet[k]);
        }
        field = selected;
    };
    auto &mode = codec.layout->get_block_mode(block.block_mode);
    for (unsigned part = 0; part < block.partition_count; ++part)
        for (unsigned i = 0; i < 2 * (block.color_formats[part] / 4 + 1u); ++i)
            search(block.color_values[part][i], color_scrambled_pquant_to_uquant_tables[block.quant_mode - QUANT_6],
                   get_quant_level(block.quant_mode), true);
    auto &weights = quant_and_xfer_tables[mode.quant_mode];
    unsigned count = codec.layout->get_decimation_info(mode.decimation_mode).weight_count;
    for (int plane = 0; plane <= mode.is_dual_plane; ++plane)
        for (unsigned i = 0; i < count; ++i)
            search(block.weights[plane * WEIGHTS_PLANE2_OFFSET + i], weights.unscramble_and_unquant_map,
                   get_quant_level(quant_method(mode.quant_mode)), false);
    if (best < 0)
    {
        symbolic_to_physical(*codec.layout, block, bytes);
        physical_to_symbolic(*codec.layout, bytes, block);
        decode(codec, block, m, candidate, indices);
        install(p, m, gx, gy, candidate, indices);
    }
    return best;
}
}

double astc_prepare(CpuModel *d, Model &m, int k, bool seed, double &psnr, size_t &count)
{
    auto start = Clock::now();
    assemble_level0_for_refine(d, m, k);
    Codec codec(m.astc_block);
    m.astc_blocks.resize(m.planes.size());
    int side = codec.side, n = side * side * m.c0;
    std::vector<float> values(n);
    std::vector<uint8_t> indices(n);
    for (size_t l = 0; l < m.planes.size(); ++l)
    {
        auto &p = d->planes[l];
        auto &bytes = m.astc_blocks[l];
        if (seed)
            codec.seed(p, m, l, bytes);
        int bx = (p.w0 + side - 1) / side;
        for (size_t b = 0; b < bytes.size() / 16; ++b)
        {
            symbolic_compressed_block block{};
            physical_to_symbolic(*codec.layout, &bytes[b * 16], block);
            decode(codec, block, m, values, indices);
            install(p, m, int(b % bx), int(b / bx), values, indices);
        }
    }
    pack_error(d, m, psnr, count);
    return milliseconds(start);
}

double astc_refine(CpuModel *d, Model &m, int passes, std::vector<BcRefineReport> &reports, double &psnr, size_t &count)
{
    reports.clear();
    if (!passes)
        return 0;
    auto start = Clock::now();
    Codec codec(m.astc_block);
    for (int pass = 0; pass < passes; ++pass)
    {
        auto tick = Clock::now();
        BcRefineReport report{};
        report.pass = pass + 1;
        for (size_t l = 0; l < m.planes.size(); ++l)
        {
            auto &p = d->planes[l];
            int bx = (p.w0 + codec.side - 1) / codec.side, by = (p.h0 + codec.side - 1) / codec.side;
            report.blocks += static_cast<long long>(bx) * by;
            std::vector<double> rows(by);
            std::vector<int> improved(by);
            for (int color = 0; color < 4; ++color)
                d->pool->run((by + 1 - (color >> 1)) / 2, [&](int row) {
                    int y = row * 2 + (color >> 1);
                    for (int x = color & 1; x < bx; x += 2)
                    {
                        double e = improve(codec, p, m, x, y, &m.astc_blocks[l][16 * (size_t(y) * bx + x)]);
                        rows[y] += e;
                        improved[y] += e < 0;
                    }
                });
            for (int y = 0; y < by; ++y)
            {
                report.delta_e += rows[y];
                report.improved += improved[y];
            }
        }
        report.ms = milliseconds(tick);
        reports.push_back(report);
    }
    pack_error(d, m, psnr, count);
    return milliseconds(start);
}
}
