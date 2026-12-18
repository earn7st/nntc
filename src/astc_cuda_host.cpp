#include "astc_cuda.h"
#include "astc_codec.h"
#include <cstring>

namespace
{
nntc_astc::Codec& cuda_codec(int side)
{
    static thread_local std::unique_ptr<nntc_astc::Codec> codec;
    if (!codec || codec->side != side)
        codec.reset(new nntc_astc::Codec(side, std::clamp(std::thread::hardware_concurrency(), 1u, 16u)));
    return *codec;
}
}

void astc_host_seed(Model& m, int level)
{
    cuda_codec(m.astc_block).seed(m, level, m.astc_blocks[level]);
}

void astc_host_tables(AstcColorTables& tables)
{
    for (int q = 0; q < 17; ++q)
    {
        auto codes = color_scrambled_pquant_to_uquant_tables[q];
        unsigned count = get_quant_level(quant_method(QUANT_6 + q));
        for (int x = 0; x < 256; ++x)
        {
            int low = -1, high = 256, nearest = codes[0];
            for (unsigned i = 0; i < count; ++i)
            {
                int v = codes[i];
                if (v < x)
                    low = std::max(low, v);
                if (v > x)
                    high = std::min(high, v);
                if (std::abs(v - x) < std::abs(nearest - x))
                    nearest = v;
            }
            tables.below[q][x] = uint8_t(low < 0 ? x : low);
            tables.above[q][x] = uint8_t(high > 255 ? x : high);
            tables.nearest[q][x] = uint8_t(nearest);
        }
    }
}

void astc_host_unpack(const Model& m, int level, std::vector<AstcSearchBlock>& blocks, std::vector<uint8_t>* decoded, bool level1)
{
    int side = level1 ? m.astc_block1 : m.astc_block;
    auto& codec = cuda_codec(side);
    const auto& bytes = (level1 ? m.astc_blocks1 : m.astc_blocks)[level];
    const auto& p = m.planes[level];
    const int width = level1 ? p.w1 : p.w0;
    int bx = (width + side - 1) / side;
    if (!decoded)
        blocks.assign(bytes.size() / 16, {});
    if (decoded)
        decoded->resize(size_t(p.w0) * p.h0 * m.c0);
    std::vector<float> values(side * side * m.c0);
    std::vector<uint8_t> indices(values.size());
    for (size_t b = 0; b < bytes.size() / 16; ++b)
    {
        symbolic_compressed_block scb{};
        physical_to_symbolic(*codec.layout, bytes.data() + 16 * b, scb);
        if (decoded)
        {
            nntc_astc::decode(codec, scb, m, values, indices);
            for (int t = 0; t < side * side; ++t)
            {
                int x = int(b % bx) * side + t % side, y = int(b / bx) * side + t / side;
                if (x < p.w0 && y < p.h0)
                    std::copy_n(indices.data() + t * m.c0, m.c0, decoded->data() + (size_t(y) * p.w0 + x) * m.c0);
            }
            continue;
        }
        if (scb.block_type != SYM_BTYPE_NONCONST)
            continue;
        auto& out = blocks[b];
        auto& mode = codec.layout->get_block_mode(scb.block_mode);
        auto& di = codec.layout->get_decimation_info(mode.decimation_mode);
        auto& pi = codec.layout->get_partition_info(scb.partition_count, scb.partition_index);
        out.parts = scb.partition_count;
        out.second_channel = mode.is_dual_plane ? scb.plane2_component : -1;
        out.weight_count = di.weight_count;
        out.weight_levels = uint8_t(get_quant_level(mode.get_weight_quant_mode()));
        out.color_quant = uint8_t(scb.quant_mode - QUANT_6);
        std::copy_n(quant_and_xfer_tables[mode.quant_mode].unscramble_and_unquant_map, out.weight_levels,
                    out.weight_codes);
        memcpy(out.formats, scb.color_formats, sizeof(out.formats));
        memcpy(out.ep, scb.color_values, sizeof(out.ep));
        memcpy(out.weights, scb.weights, sizeof(out.weights));
        for (int t = 0; t < side * side; ++t)
        {
            out.partition[t] = pi.partition_of_texel[t];
            for (unsigned j = 0; j < di.texel_weight_count[t]; ++j)
            {
                out.index[t][j] = di.texel_weights_tr[j][t];
                out.coefficient[t][j] = di.texel_weight_contribs_int_tr[j][t];
            }
        }
    }
}

void astc_host_pack(Model& m, int level, const std::vector<AstcSearchBlock>& blocks, bool level1)
{
    auto& layout = *cuda_codec(level1 ? m.astc_block1 : m.astc_block).layout;
    for (size_t b = 0; b < blocks.size(); ++b)
    {
        if (!blocks[b].parts)
            continue;
        auto* bytes = (level1 ? m.astc_blocks1 : m.astc_blocks)[level].data() + b * 16;
        symbolic_compressed_block scb{};
        physical_to_symbolic(layout, bytes, scb);
        memcpy(scb.color_values, blocks[b].ep, sizeof(blocks[b].ep));
        memcpy(scb.weights, blocks[b].weights, sizeof(blocks[b].weights));
        symbolic_to_physical(layout, scb, bytes);
    }
}
