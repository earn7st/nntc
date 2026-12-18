#pragma once
#include <chrono>
#include "backend.h"
#include "image.h"
#include "options.h"

void run_astc_pipeline(be::Device*, Model&, const Options&, const std::vector<Image>&, const std::vector<double>&,
                       std::chrono::steady_clock::time_point);

void verify_astc_export(const Model&, const Options&);
