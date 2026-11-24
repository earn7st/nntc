#pragma once
#include "cpu/cpu_refine_bc.h"
namespace nntc_cpu
{
double astc_prepare(CpuModel *, Model &, int, bool, double &, size_t &);
double astc_refine(CpuModel *, Model &, int, std::vector<BcRefineReport> &, double &, size_t &);
}
