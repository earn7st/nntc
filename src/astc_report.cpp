#include "astc_report.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>

void AstcReport::record(const char* name, be::Device* d, const Model& m, const Options& o,
                        const std::vector<Image>& chain, const std::vector<double>& sites)
{
    Objective obj;
    be::objective_eval(d, m, o.k, sites, obj);
    auto db = [](double mse) { return mse > 0 ? 10 * std::log10(1.0 / mse) : 100.0; };
    if (!o.quiet)
    {
        printf("ASTC %-9s centre %.5f dB", name, db(obj.centre_mse));
        if (o.k) printf(" sampled %.5f dB", db(obj.sampled_mse));
        printf("\n");
    }
    if (o.astc_report.empty()) return;
    std::vector<std::vector<uint8_t>> recon;
    be::reconstruct_levels(d, m, recon);
    if (rows.tellp() > 0) rows << ",\n";
    if (o.astc_refine == "c") rows << std::setprecision(15) << "{\"encode_seconds\":" << seconds << ",";
    else rows << "{";
    rows << std::setprecision(15) << "\"stage\":\"" << name << "\",\"centre\":" << db(obj.centre_mse)
         << ",\"objective\":" << obj.e << ",\"sampled\":";
    if (o.k) rows << db(obj.sampled_mse); else rows << "null";
    rows << ",\"texture_psnr_by_mip\":[";
    for (size_t i = 0; i < m.planes.size(); ++i)
    {
        const auto& p = m.planes[i];
        rows << (i ? ",[" : "[");
        for (int t = 0; t < m.textures; ++t)
            rows << (t ? "," : "") << image_psnr_texture(chain[i], recon[i].data(), p.w0, m.nout, t,
                                                         i ? p.w0 : m.source_width, i ? p.h0 : m.source_height);
        rows << "]";
    }
    rows << "]}";
}

void AstcReport::save(const Model& m, const Options& o)
{
    if (o.astc_report.empty()) return;
    auto path = std::filesystem::u8path(o.astc_report);
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    out << "{";
    if (o.astc_refine == "c")
        out << "\"c_iters\":" << o.astc_c_iters << ",";
    if (o.astc_refine == "b" || o.astc_refine == "c")
        out << "\"b_iters\":" << o.astc_b_iters << ",\"refine_rounds\":" << o.astc_refine_rounds << ",";
    out << "\"block0\":" << m.astc_block << ",\"block1\":" << m.astc_block1
        << ",\"k\":" << o.k << ",\"stages\":[\n" << rows.str() << "]}\n";
    out.close();
    if (!out) throw std::runtime_error("cannot write ASTC report");
}
