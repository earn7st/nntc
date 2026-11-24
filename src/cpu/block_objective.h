#pragma once
#include "cpu/cpu_constants.h"

namespace nntc_cpu
{
inline void assemble_block_objective(int side, const double* stencil, const double* grad, const float* prev,
                                     int w0, int h0, int c0, int gx, int gy, const double* delta, const float* v0,
                                     double* a2, double* a1, double* dv, double* uv)
{
    const int n = side * side * c0;
    for (int i = 0; i < n * n; i++)
        a2[i] = 0.0;
    for (int i = 0; i < n; i++)
    {
        a1[i] = 0.0;
        dv[i] = 0.0;
        uv[i] = 0.0;
    }

    // ---- the block's quadratic, texel by texel (the device's thread per texel). A texel outside the plane keeps the
    // zero rows it was given, so its selector never moves. Every entry of a2 receives at most one addition, onto its
    // zero - the negative of a slot offset is never itself a slot offset, bar the diagonal - so the order the texels
    // are walked in cannot show in it.
    const size_t bstride = (size_t)(STENCIL_BLOCKS * c0 * c0);
    for (int tid = 0; tid < side * side; tid++)
    {
        const int px = gx * side + (tid % side), py = gy * side + (tid / side);
        if (!(px < w0 && py < h0))
            continue;
        const size_t ti = (size_t)py * w0 + px;
        const double* own = stencil + ti * bstride;
        double acc[MAX_CHANNELS];
        for (int i = 0; i < c0; i++)
            acc[i] = grad[ti * (size_t)c0 + (size_t)i];
        for (int slot = 0; slot < STENCIL_BLOCKS; slot++)
        {
            int dx, dy;
            stencil_offset(slot, dx, dy);
            const int fx = px + dx, fy = py + dy;
            if (fx >= 0 && fx < w0 && fy >= 0 && fy < h0)
            {
                const double* blk = own + (size_t)slot * c0 * c0;
                const int lx = fx - gx * side, ly = fy - gy * side;
                if (lx >= 0 && lx < side && ly >= 0 && ly < side)
                {
                    // Inside the block: the pair belongs to A2, and its transpose with it.
                    const int ft = ly * side + lx;
                    for (int i = 0; i < c0; i++)
                        for (int j = 0; j < c0; j++)
                        {
                            a2[(size_t)(tid * c0 + i) * n + (ft * c0 + j)] += blk[i * c0 + j];
                            if (slot != 0)
                                a2[(size_t)(ft * c0 + j) * n + (tid * c0 + i)] += blk[i * c0 + j];
                        }
                }
                else
                {
                    const double* xn = delta + ((size_t)fy * w0 + fx) * (size_t)c0;
                    for (int i = 0; i < c0; i++)
                        for (int j = 0; j < c0; j++)
                            acc[i] += blk[i * c0 + j] * xn[j];
                }
            }
            if (slot == 0)
                continue;
            // The four directions the texel does not own, read as the transpose of the neighbour's block. A neighbour
            // inside the block is skipped: that pair is the neighbour's own forward one and is already in A2.
            const int ax = px - dx, ay = py - dy;
            const int lx = ax - gx * side, ly = ay - gy * side;
            if (ax < 0 || ax >= w0 || ay < 0 || ay >= h0 || (lx >= 0 && lx < side && ly >= 0 && ly < side))
                continue;
            const size_t nt = (size_t)ay * w0 + ax;
            const double* blk = stencil + nt * bstride + (size_t)slot * c0 * c0;
            const double* xn = delta + nt * (size_t)c0;
            for (int i = 0; i < c0; i++)
                for (int j = 0; j < c0; j++)
                    acc[i] += blk[j * c0 + i] * xn[j];
        }
        for (int i = 0; i < c0; i++)
        {
            a1[tid * c0 + i] = acc[i];
            dv[tid * c0 + i] = (double)v0[ti * (size_t)c0 + (size_t)i] - (double)prev[ti * (size_t)c0 + (size_t)i];
        }
    }

    for (int r = 0; r < n; r++)
    {
        double s = 0.0;
        for (int j = 0; j < n; j++)
            s += a2[(size_t)r * n + j] * dv[j];
        uv[r] = s;
    }
}
}
