#pragma once
#include "model.h"

// Transfer format for one ASTC block. The CPU owns physical packing and the
// layout tables; CUDA owns the searches over legal endpoint and weight codes.
struct AstcSearchBlock
{
    uint8_t parts, formats[4], ep[4][8], weights[64];
    int8_t second_channel;
    uint8_t weight_count, weight_levels, weight_codes[32], color_quant;
    uint8_t partition[64], index[64][4], coefficient[64][4];
};

struct AstcColorTables
{
    uint8_t below[17][256], above[17][256], nearest[17][256];
};

void astc_host_seed(Model& m, int level);
void astc_host_unpack(const Model& m, int level, std::vector<AstcSearchBlock>& blocks, std::vector<uint8_t>* decoded);
void astc_host_pack(Model& m, int level, const std::vector<AstcSearchBlock>& blocks);
void astc_host_tables(AstcColorTables& tables);

double astc_cuda_prepare(DeviceModel*, Model&, int, bool, double&, size_t&);
double astc_cuda_refine(DeviceModel*, Model&, int, std::vector<BcRefineReport>&, double&, size_t&);
