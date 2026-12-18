#include "astc_report.h"
#include "astc_codec.h"
#include "astc_cuda.h"

namespace
{
// Reconstruct the actual payload using the existing LDR UNORM8 convention.
std::vector<uint8_t> unpack(const nntc_astc::Codec& codec, const Model& m,
                            const std::vector<uint8_t>& blocks, int w, int h)
{
    int side = codec.side, nx = (w + side - 1) / side;
    if (blocks.size() != size_t(nx) * ((h + side - 1) / side) * 16)
        throw std::runtime_error("unexpected ASTC payload length");
    std::vector<uint8_t> result(size_t(w) * h * 4), indices(side * side * 4);
    std::vector<float> scratch(indices.size());
    for (size_t b = 0; b < blocks.size()/16; ++b)
    {
        symbolic_compressed_block scb{};
        physical_to_symbolic(*codec.layout, blocks.data() + b * 16, scb);
        if (scb.block_type == SYM_BTYPE_ERROR) throw std::runtime_error("invalid ASTC block");
        nntc_astc::decode(codec, scb, m, scratch, indices);
        for (int t = 0; t < side * side; ++t)
        {
            int x = int(b % nx) * side + t % side, y = int(b / nx) * side + t / side;
            if (x < w && y < h)
                std::copy_n(indices.data() + t * 4, 4, result.data() + (size_t(y) * w + x) * 4);
        }
    }
    return result;
}
}

void run_astc_pipeline(be::Device* d, Model& m, const Options& o, const std::vector<Image>& chain,
                       const std::vector<double>& sites, std::chrono::steady_clock::time_point start)
{
    AstcReport report;
    using Clock = std::chrono::steady_clock;
    auto record = [&](const char* name) {
        report.seconds += std::chrono::duration<double>(Clock::now() - start).count();
        report.record(name, d, m, o, chain, sites);
        start = Clock::now();
    };
    nntc_astc::Codec l0(m.astc_block);
    auto check_level0 = [&]() {
        for (size_t i = 0; i < m.planes.size(); ++i)
        {
            const auto& p = m.planes[i];
            auto bytes = unpack(l0, m, m.astc_blocks[i], p.w0, p.h0);
            std::vector<float> values;
            be::level0_download_values(d, m, int(i), values);
            for (size_t j = 0; j < bytes.size(); ++j)
                if (values[j] != level1_value(m.lo0[j%4], m.hi0[j%4], 8, bytes[j]))
                    throw std::runtime_error("level0 solver and physical ASTC differ");
        }
    };
    check_level0();
    record("legacy");
    if (o.astc_refine != "legacy")
    {
        m.astc_block1 = o.astc_block1 ? o.astc_block1 : m.astc_block;
        nntc_astc::Codec codec(m.astc_block1, std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
        m.astc_blocks1.resize(m.planes.size());
        for (size_t i = 0; i < m.planes.size(); ++i)
        {
            const auto& p = m.planes[i];
            codec.compress_rgba(p.w1, p.h1, m.k1[i], m.astc_blocks1[i]);
            auto& k = m.k1[i];
            k = unpack(codec, m, m.astc_blocks1[i], p.w1, p.h1);
            std::vector<float> v(k.size());
            for (size_t j = 0; j < k.size(); ++j)
                v[j] = level1_value(m.lo1[j%4], m.hi1[j%4], 8, k[j]);
            be::level1_upload_indices(d, m, int(i), k);
            be::level1_upload(d, m, int(i), v);
        }
        record("baseline");
        if (o.astc_refine == "a" || o.astc_refine == "b" || o.astc_refine == "c")
        {
            be::solve_decoder(d, m, o.k, sites);
            record("a");
        }
        if (o.astc_refine == "b" || o.astc_refine == "c")
        {
            auto objective = [&]() {
                Objective obj;
                be::objective_eval(d, m, o.k, sites, obj);
                return obj.e;
            };
            double best = objective();
            auto restore_l0 = [&]() {
                be::upload_decoder_to_device(d, m);
                double metric = 0;
                size_t count = 0;
                be::bc_pack_prepare(d, m, o.k, false, metric, count);
                check_level0();
            };
            auto sync_l1 = [&](bool restore) {
                for (size_t l = 0; l < m.planes.size(); ++l)
                {
                    const auto& p = m.planes[l];
                    auto& bytes = m.k1[l];
                    bytes = unpack(codec, m, m.astc_blocks1[l], p.w1, p.h1);
                    std::vector<float> values(bytes.size());
                    if (!restore) be::level1_download(d, m, int(l), values);
                    for (size_t j = 0; j < bytes.size(); ++j)
                    {
                        float v = level1_value(m.lo1[j%4], m.hi1[j%4], 8, bytes[j]);
                        if (!restore && values[j] != v) throw std::runtime_error("L1 physical decode mismatch");
                        values[j] = v;
                    }
                    if (restore)
                    {
                        be::level1_upload_indices(d, m, int(l), bytes);
                        be::level1_upload(d, m, int(l), values);
                    }
                }
            };
            auto iterate = [&](bool joint, int number) {
                auto saved_blocks = m.astc_blocks;
                decltype(m.astc_blocks1) saved_l1;
                const auto saved_decoder = m.dec;
                if (joint)
                {
                    saved_l1 = m.astc_blocks1;
                    const double predicted = astc_cuda_refine_level1(d->cuda, m, o.k, o.astc_refine_rounds, sites);
                    sync_l1(false);
                    const double actual = objective() - best;
                    if (!o.quiet) printf("L1 predicted %.10e actual %.10e\n", predicted, actual);
                    if (!std::isfinite(actual) || !std::isfinite(predicted) ||
                        std::abs(predicted - actual) > 1e-10 + 1e-4 * std::abs(actual))
                        throw std::runtime_error("L1 stencil and measured objective disagree");
                }
                double psnr = 0;
                size_t texels = 0;
                std::vector<BcRefineReport> passes;
                be::bc_pack_prepare(d, m, o.k, false, psnr, texels);
                be::bc_refine(d, m, o.astc_refine_rounds, passes, psnr, texels);
                check_level0();
                be::solve_decoder(d, m, o.k, sites);
                const double candidate = objective();
                const bool accepted = std::isfinite(candidate) && candidate < best;
                if (!o.quiet)
                    printf("ASTC %c iteration %d E %.10e -> %.10e %s\n", joint ? 'C' : 'B', number, best,
                           candidate, accepted ? "accepted" : "rejected");
                if (accepted) best = candidate;
                else
                {
                    m.astc_blocks.swap(saved_blocks);
                    m.dec = saved_decoder;
                    if (joint)
                    {
                        m.astc_blocks1.swap(saved_l1);
                        sync_l1(true);
                    }
                    restore_l0();
                }
                return accepted;
            };
            for (int i = 0; i < o.astc_b_iters; ++i)
            {
                const bool done = !iterate(false, i+1) || i+1 == o.astc_b_iters;
                record(done ? (o.astc_compare_b3 ? "b1" : "b") : ("b_iter_" + std::to_string(i+1)).c_str());
                if (done) break;
            }
            if (o.astc_compare_b3)
            {
                // Control branch. Both paths inherit exactly the B1 asset and elapsed time.
                auto b1 = m.astc_blocks;
                const auto decoder = m.dec;
                const double elapsed = report.seconds, cost = best;
                start = Clock::now();
                if (iterate(false, 2)) iterate(false, 3);
                record("b3");
                m.astc_blocks.swap(b1);
                m.dec = decoder;
                restore_l0();
                best = cost;
                if (std::abs(objective() - best) > 1e-12) throw std::runtime_error("B1 restore failed");
                report.seconds = elapsed;
                start = Clock::now();
            }
            if (o.astc_refine == "c")
                for (int i = 0; i < o.astc_c_iters; ++i)
                {
                    const bool done = !iterate(true, i+1) || i+1 == o.astc_c_iters;
                    record(done ? "c" : ("c_iter_" + std::to_string(i+1)).c_str());
                    if (done) break;
                }
        }
    }
    report.save(m, o);
}

#include "nntc_json.h"
#include <fstream>
#include <filesystem>

// Payloads have already been decoded for the solver. Check exact equality on
// disk, including all float parameters after JSON round-trip.
void verify_astc_export(const Model& m, const Options& o)
{
    auto path = std::filesystem::u8path(o.desc);
    std::ifstream input(path);
    std::string text((std::istreambuf_iterator<char>(input)), {});
    JParser parser(text);
    auto root = parser.parse();
    auto field = [](const JVal& v, const char* key) -> const JVal& {
        if (!v.get(key)) throw std::runtime_error(key);
        return *v.get(key);
    };
    auto check = [](const JVal& v, const auto& ref) {
        if (v.arr.size() != ref.size()) throw std::runtime_error("array length");
        for (size_t i = 0; i < ref.size(); ++i)
            if (v.arr[i].kind != JVal::NUM || float(v.arr[i].num) != ref[i])
                throw std::runtime_error("float mismatch");
    };
    const auto& layer = field(field(root, "decoder"), "layers").arr.at(0);
    check(field(layer, "weights"), m.dec.w);
    check(field(layer, "bias"), m.dec.b);
    for (int l = 0; l < 2; ++l)
    {
        const auto& tex = field(root, "textures").arr.at(l);
        const auto& dq = field(tex, "dequantise");
        check(field(dq, "lo"), l ? m.lo1 : m.lo0);
        check(field(dq, "hi"), l ? m.hi1 : m.hi0);
        std::ifstream file(path.parent_path() / std::filesystem::u8path(tex.string("file")), std::ios::binary);
        file.seekg(64);
        for (const auto& bytes : (l ? m.astc_blocks1 : m.astc_blocks))
        {
            unsigned char size[4]{};
            file.read(reinterpret_cast<char*>(size), 4);
            std::vector<uint8_t> actual(bytes.size());
            file.read(reinterpret_cast<char*>(actual.data()), actual.size());
            if (!file || actual != bytes || bytes.size() != (size[0] | size[1]<<8 | size[2]<<16 | unsigned(size[3])<<24))
                throw std::runtime_error("KTX mip mismatch");
        }
        if (file.peek() != EOF) throw std::runtime_error("trailing KTX bytes");
    }
}
