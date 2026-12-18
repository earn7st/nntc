#pragma once
#include "astc_pipeline.h"
#include <sstream>

struct AstcReport
{
    std::ostringstream rows;
    double seconds = 0;
    void record(const char*, be::Device*, const Model&, const Options&, const std::vector<Image>&,
                const std::vector<double>&);
    void save(const Model&, const Options&);
};
