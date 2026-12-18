#include "device.cuh"
#include "astc_cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>

namespace
{
__constant__ AstcColorTables color_codes;

__device__ inline int byte_clamp(int n)
{
    return min(255, max(0, n));
}

// Decode the linear LDR endpoint modes used by astcenc. Endpoints remain in
// byte units until interpolation, where ASTC requires UNORM16 replication.
__device__ void endpoints(const unsigned char* e, int format, int* a, int* b)
{
    if (format <= 5)
    {
        int l = e[0], h = e[1], al = 255, ah = 255;
        if (format == 1)
        {
            l = (e[0] >> 2) | (e[1] & 192);
            h = min(255, l + (e[1] & 63));
        }
        if (format == 4 || format == 5)
        {
            al = e[2];
            ah = e[3];
        }
        if (format == 5)
        {
            l = (l >> 1) | (h & 128);
            h = byte_clamp(l + ((((h & 127) ^ 64) - 64) >> 1));
            al = (al >> 1) | (ah & 128);
            ah = byte_clamp(al + ((((ah & 127) ^ 64) - 64) >> 1));
        }
        for (int c = 0; c < 3; ++c)
        {
            a[c] = l;
            b[c] = h;
        }
        a[3] = al;
        b[3] = ah;
        return;
    }
    if (format == 6 || format == 10)
    {
        for (int c = 0; c < 3; ++c)
        {
            a[c] = (e[c] * e[3]) >> 8;
            b[c] = e[c];
        }
        a[3] = format == 10 ? e[4] : 255;
        b[3] = format == 10 ? e[5] : 255;
        return;
    }
    bool alpha = format >= 12, delta = format == 9 || format == 13;
    int sum = 0;
    for (int c = 0; c < 4; ++c)
    {
        if (c == 3 && !alpha)
        {
            a[c] = b[c] = 255;
            break;
        }
        int x = e[2 * c], y = e[2 * c + 1];
        if (delta)
        {
            x = (x >> 1) | (y & 128);
            y = x + ((((y >> 1) & 63) ^ 32) - 32);
        }
        a[c] = x;
        b[c] = y;
        if (c < 3)
            sum += y - x;
    }
    if (sum < 0)
    {
        for (int c = 0; c < 2; ++c)
        {
            a[c] = (a[c] + a[2]) >> 1;
            b[c] = (b[c] + b[2]) >> 1;
        }
        for (int c = 0; c < 4; ++c)
        {
            int tmp = a[c];
            a[c] = b[c];
            b[c] = tmp;
        }
    }
    for (int c = 0; c < 4; ++c)
    {
        a[c] = byte_clamp(a[c]);
        b[c] = byte_clamp(b[c]);
    }
}

__device__ inline float latent(float lo, float hi, int byte)
{
    return float(__dadd_rn(double(lo), __dmul_rn(double(byte) / 255.0, double(hi) - lo)));
}

__global__ void install_seed(float* values, const uint8_t* indices, double* delta, const float* prev, const float* lo,
                             const float* hi, int channels, size_t count)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
    {
        float v = latent(lo[i % channels], hi[i % channels], indices[i]);
        values[i] = v;
        delta[i] = double(v) - prev[i];
    }
}

template <int C> struct Workspace
{
    AstcSearchBlock block;
    double h[5 * C * C][64], change[C][64], warp_sum[2];
};

// One lane per texel. Directed stencil edges are counted twice off the
// diagonal. External edges contribute only to the gradient at block entry.
template <int C> struct BlockSearch
{
    Workspace<C>& s;
    int t, part, neighbour[5];
    bool inside;
    float lo[C], hi[C], original[C];
    double gradient[C];
    int a[4], b[4];

    __device__ void update_endpoints()
    {
        endpoints(s.block.ep[part], s.block.formats[part], a, b);
    }
    __device__ void decode(int (&bytes)[C])
    {
        int w = 8, w2 = 8;
        for (int k = 0; k < 4; ++k)
        {
            int coef = s.block.coefficient[t][k], idx = s.block.index[t][k];
            w += coef * s.block.weights[idx];
            if (s.block.second_channel >= 0)
                w2 += coef * s.block.weights[idx + 32];
        }
        for (int c = 0; c < C; ++c)
        {
            int u = (c == s.block.second_channel ? w2 : w) >> 4;
            bytes[c] = ((a[c] * (64 - u) + b[c] * u) * 257 + 32) >> 14;
        }
    }
    __device__ double score(uint8_t& field, int code, bool endpoint)
    {
        if (t == 0)
            field = uint8_t(code);
        __syncthreads();
        if (endpoint)
            update_endpoints();
        int bytes[C];
        decode(bytes);
        for (int c = 0; c < C; ++c)
            s.change[c][t] = inside ? double(latent(lo[c], hi[c], bytes[c])) - original[c] : 0;
        __syncthreads();
        double e = 0;
        for (int i = 0; i < C; ++i)
        {
            double x = s.change[i][t];
            if (x == 0)
                continue;
            double row = 2 * gradient[i];
            for (int k = 0; k < 5; ++k)
                if (neighbour[k] >= 0)
                    for (int j = 0; j < C; ++j)
                        row += s.h[(k * C + i) * C + j][t] * s.change[j][neighbour[k]];
            e += x * row;
        }
        for (int step = 16; step; step /= 2)
            e += __shfl_down_sync(0xffffffff, e, step);
        if ((t & 31) == 0)
            s.warp_sum[t >> 5] = e;
        __syncthreads();
        e = s.warp_sum[0] + s.warp_sum[1];
        __syncthreads();
        return e;
    }
    __device__ double try_code(uint8_t& field, int code, bool endpoint, double& best, int& selected)
    {
        double e = score(field, code, endpoint);
        if (e < best)
        {
            best = e;
            selected = code;
        }
        return e;
    }
    __device__ void optimize(uint8_t& field, bool endpoint, double& best)
    {
        int center = field, selected = center;
        __syncthreads();
        if (endpoint)
        {
            int q = s.block.color_quant;
            int l = color_codes.below[q][center], r = color_codes.above[q][center];
            double base = best, left = base, right = base;
            if (l < center)
                left = try_code(field, l, true, best, selected);
            if (r > center)
                right = try_code(field, r, true, best, selected);
            if (l < center && r > center)
            {
                double slope = (base - left) / (center - l);
                double curve = ((right - base) / (r - center) - slope) / (r - l);
                if (curve > 0)
                {
                    double vertex = fmin(255., fmax(0., 0.5 * (center + l) - slope / (2 * curve)));
                    int x = color_codes.nearest[q][int(vertex)];
                    int y = color_codes.nearest[q][int(ceil(vertex))];
                    int v = fabs(x - vertex) <= fabs(y - vertex) ? x : y;
                    if (v != center && v != l && v != r)
                        try_code(field, v, true, best, selected);
                }
            }
        }
        else
            for (int k = 0; k < s.block.weight_levels; ++k)
            {
                int v = s.block.weight_codes[k];
                if (v != center)
                    try_code(field, v, false, best, selected);
            }
        if (t == 0)
            field = uint8_t(selected);
        __syncthreads();
    }
};

template <int C>
__global__ void refine_blocks(AstcSearchBlock* blocks, int side, int w, int h, int colour, const double* stencil,
                              const double* grad, const float* prev, const float* lo, const float* hi, double* delta,
                              float* v0, uint8_t* k0, double* stats)
{
    int gx = blockIdx.x * 2 + (colour & 1), gy = blockIdx.y * 2 + (colour >> 1);
    int id = gy * ((w + side - 1) / side) + gx, t = threadIdx.x;
    if (!blocks[id].parts)
        return;
    __shared__ Workspace<C> s;
    auto dst = reinterpret_cast<uint8_t*>(&s.block);
    auto src = reinterpret_cast<const uint8_t*>(&blocks[id]);
    for (int i = t; i < sizeof(AstcSearchBlock); i += 64)
        dst[i] = src[i];
    __syncthreads();
    int x = t % side, y = t / side, px = gx * side + x, py = gy * side + y;
    size_t ti = size_t(py) * w + px;
    BlockSearch<C> search{s, t, s.block.partition[t]};
    search.inside = t < side * side && px < w && py < h;
    for (int c = 0; c < C; ++c)
    {
        search.original[c] = search.inside ? v0[ti * C + c] : 0;
        search.gradient[c] = search.inside ? grad[ti * C + c] : 0;
        search.lo[c] = lo[c];
        search.hi[c] = hi[c];
    }
    for (int k = 0; k < 5; ++k)
    {
        int dx, dy;
        stencil_offset(k, dx, dy);
        int nx = px + dx, ny = py + dy;
        bool forward = search.inside && nx >= 0 && nx < w && ny < h;
        bool within = forward && x + dx >= 0 && x + dx < side && y + dy < side;
        search.neighbour[k] = within ? t + dy * side + dx : -1;
        for (int i = 0; i < C; ++i)
            for (int j = 0; j < C; ++j)
            {
                int slot = (k * C + i) * C + j;
                double a = forward ? stencil[ti * 5 * C * C + slot] : 0;
                s.h[slot][t] = k ? 2 * a : a;
                if (forward)
                    search.gradient[i] += a * delta[(size_t(ny) * w + nx) * C + j];
                int ax = px - dx, ay = py - dy;
                if (k && search.inside && ax >= 0 && ax < w && ay >= 0)
                {
                    size_t other = size_t(ay) * w + ax;
                    search.gradient[i] += stencil[other * 5 * C * C + (k * C + j) * C + i] * delta[other * C + j];
                }
            }
    }
    __syncthreads();
    double best = 0;
    for (int p = 0; p < s.block.parts; ++p)
        for (int i = 0; i < 2 * (s.block.formats[p] / 4 + 1); ++i)
            search.optimize(s.block.ep[p][i], true, best);
    search.update_endpoints();
    for (int plane = 0; plane < 1 + (s.block.second_channel >= 0); ++plane)
        for (int i = 0; i < s.block.weight_count; ++i)
            search.optimize(s.block.weights[32 * plane + i], false, best);
    if (best < 0)
    {
        int bytes[C];
        search.decode(bytes);
        if (search.inside)
            for (int c = 0; c < C; ++c)
            {
                size_t i = ti * C + c;
                k0[i] = uint8_t(bytes[c]);
                v0[i] = latent(lo[c], hi[c], bytes[c]);
                delta[i] = double(v0[i]) - prev[i];
            }
        if (t == 0)
        {
            blocks[id] = s.block;
            atomicAdd(stats, best);
            atomicAdd(stats + 1, 1.);
        }
    }
}

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void pack_quality(DeviceModel* d, const Model& m, double& psnr, size_t& count)
{
    double se = 0;
    count = 0;
    for (size_t l = 0; l < m.planes.size(); ++l)
    {
        std::vector<uint8_t> decoded(m.k0[l].size());
        CUDA_CHECK(cudaMemcpy(decoded.data(), d->planes[l].k0, decoded.size(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < decoded.size(); ++i)
        {
            int x = int(decoded[i]) - m.k0[l][i];
            se += x * x;
        }
        count += decoded.size();
    }
    psnr = se ? 10 * std::log10(255. * 255 * count / se) : 100;
}
}

double astc_cuda_prepare(DeviceModel* d, Model& m, int k, bool seed, double& psnr, size_t& count)
{
    auto start = Clock::now();
    assemble_level0_for_refine(d, m, k);
    m.astc_blocks.resize(m.planes.size());
    for (size_t l = 0; l < m.planes.size(); ++l)
    {
        if (seed)
            astc_host_seed(m, int(l));
        std::vector<AstcSearchBlock> blocks;
        std::vector<uint8_t> bytes;
        astc_host_unpack(m, int(l), blocks, &bytes);
        auto& p = d->planes[l];
        CUDA_CHECK(cudaMemcpyAsync(p.k0, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, p.stream));
        install_seed<<<unsigned((bytes.size() + 255) / 256), 256, 0, p.stream>>>(p.v0, p.k0, p.cg0_x, p.q0_prev, d->lo0,
                                                                                 d->hi0, m.c0, bytes.size());
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(p.stream));
    }
    pack_quality(d, m, psnr, count);
    return elapsed(start);
}

static double search_astc(DeviceModel* d, Model& m, int passes, std::vector<BcRefineReport>& rep,
                          const std::vector<double>* l1_sites, double& predicted)
{
    const bool level1 = l1_sites != nullptr;
    double denom = 0.0;
    predicted = 0.0;
    rep.clear();
    if (!passes)
        return 0;
    auto start = Clock::now();
    AstcColorTables tables;
    astc_host_tables(tables);
    CUDA_CHECK(cudaMemcpyToSymbol(color_codes, &tables, sizeof(tables)));
    rep.resize(passes);
    for (size_t l = 0; l < m.planes.size(); ++l)
    {
        auto& p = d->planes[l];
        const PlaneWork view = plane_work(d, m, p, !level1);
        int side = level1 ? m.astc_block1 : m.astc_block;
        int bx = (view.w + side - 1) / side, by = (view.h + side - 1) / side;
        if (level1) denom += (*l1_sites)[l] * double(p.w0) * p.h0;
        std::vector<AstcSearchBlock> blocks;
        astc_host_unpack(m, int(l), blocks, nullptr, level1);
        size_t size = blocks.size() * sizeof(AstcSearchBlock);
        AstcSearchBlock* device;
        CUDA_CHECK(cudaMalloc(&device, size));
        CUDA_CHECK(cudaMemcpy(device, blocks.data(), size, cudaMemcpyHostToDevice));
        for (int pass = 0; pass < passes; ++pass)
        {
            auto tick = Clock::now();
            CUDA_CHECK(cudaMemsetAsync(p.bc_stats, 0, 2 * sizeof(double), p.stream));
            for (int colour = 0; colour < 4; ++colour)
            {
                dim3 grid((bx + 1 - (colour & 1)) / 2, (by + 1 - (colour >> 1)) / 2);
                if (!grid.x || !grid.y)
                    continue;
#define LAUNCH(C)                                                                                                      \
    refine_blocks<C><<<grid, 64, 0, p.stream>>>(device, side, view.w, view.h, colour, view.stencil, view.grad, view.prev,      \
                                                view.lo, view.hi, view.cg_x, view.v, view.k, p.bc_stats)
                switch (view.c)
                {
                case 1:
                    LAUNCH(1);
                    break;
                case 2:
                    LAUNCH(2);
                    break;
                case 3:
                    LAUNCH(3);
                    break;
                case 4:
                    LAUNCH(4);
                    break;
                }
#undef LAUNCH
                CUDA_CHECK(cudaGetLastError());
            }
            double stats[2];
            CUDA_CHECK(cudaMemcpyAsync(stats, p.bc_stats, sizeof(stats), cudaMemcpyDeviceToHost, p.stream));
            CUDA_CHECK(cudaStreamSynchronize(p.stream));
            rep[pass].pass = pass + 1;
            rep[pass].blocks += blocks.size();
            rep[pass].improved += static_cast<long long>(stats[1]);
            rep[pass].ms += elapsed(tick);
            rep[pass].delta_e += stats[0];
            if (level1) predicted += (*l1_sites)[l] * stats[0];
        }
        CUDA_CHECK(cudaMemcpy(blocks.data(), device, size, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(device));
        astc_host_pack(m, int(l), blocks, level1);
    }
    if (level1 && denom > 0) predicted /= denom;
    return elapsed(start);
}

double astc_cuda_refine_level1(DeviceModel* d, Model& m, int k, int passes, const std::vector<double>& sites)
{
    assemble_level1_for_refine(d, m, k);
    std::vector<BcRefineReport> rep;
    double predicted;
    search_astc(d, m, passes, rep, &sites, predicted);
    double sum = 0;
    for (float weight : m.cw) sum += weight;
    return predicted / ((1 + k) * sum);
}

double astc_cuda_refine(DeviceModel* d, Model& m, int passes, std::vector<BcRefineReport>& rep, double& psnr,
                        size_t& count)
{
    auto start = Clock::now();
    double unused;
    search_astc(d, m, passes, rep, nullptr, unused);
    pack_quality(d, m, psnr, count);
    return elapsed(start);
}
