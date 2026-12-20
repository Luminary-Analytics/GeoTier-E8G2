#!/usr/bin/env python3
"""Apply native Apple Silicon Metal and NVIDIA CUDA GGML_TYPE_E8G2 kernels to llama.cpp.

Idempotent patcher targeting upstream ggml-org/llama.cpp (tested on HEAD 98c03e14).
Requires apply_e8g2_core_cpu.py and export_e8g2_cb_header.py to have been run first.
"""
from __future__ import annotations

from pathlib import Path
import sys


def replace_once(path: Path, old: str, new: str, guard: str | None = None) -> None:
    text = path.read_text(encoding="utf-8")
    if guard and guard in text:
        print(f"[skip] {path} already contains {guard!r}")
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {count} for:\n{old[:240]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


CUDA_E8G2_CUH = r"""#pragma once

#include "common-context.cuh"
#include "convert.cuh"
#include "mm.cuh"

void ggml_cuda_mul_mat_vec_e8g2(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

bool ggml_cuda_should_fuse_mul_mat_vec_e8g2(const ggml_tensor * up, const ggml_tensor * gate);

template <typename dst_t>
void dequantize_row_e8g2_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream);

template <typename dst_t>
void get_rows_cuda_e8g2(
    const void * src0_d, const int32_t * src1_d, dst_t * dst_d,
    const int64_t ne00, const size_t nb01, const size_t nb02, const size_t nb03,
    const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const size_t nb10, const size_t nb11, const size_t nb12,
    const size_t nb1, const size_t nb2, const size_t nb3,
    cudaStream_t stream);
"""


CUDA_E8G2_CU = r"""#include "e8g2.cuh"
#include "unary.cuh"
#include "../ggml-e8g2-cb.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Universal 4 KB FP16 abs-codebook + 32-byte RHT-256 sign bits in global read-only L1 cache
// (NOT __constant__, which 32-way serializes divergent per-lane lookups!).
static __device__ const uint16_t __align__(16) d_e8g2_cb_f16[256 * 8] = {
#define _E8G2_ROW(r) \
    ggml_e8g2_cb_f16_bits[r][0], ggml_e8g2_cb_f16_bits[r][1], ggml_e8g2_cb_f16_bits[r][2], ggml_e8g2_cb_f16_bits[r][3], \
    ggml_e8g2_cb_f16_bits[r][4], ggml_e8g2_cb_f16_bits[r][5], ggml_e8g2_cb_f16_bits[r][6], ggml_e8g2_cb_f16_bits[r][7]
#define _E8G2_16(b) \
    _E8G2_ROW((b)+0),  _E8G2_ROW((b)+1),  _E8G2_ROW((b)+2),  _E8G2_ROW((b)+3), \
    _E8G2_ROW((b)+4),  _E8G2_ROW((b)+5),  _E8G2_ROW((b)+6),  _E8G2_ROW((b)+7), \
    _E8G2_ROW((b)+8),  _E8G2_ROW((b)+9),  _E8G2_ROW((b)+10), _E8G2_ROW((b)+11), \
    _E8G2_ROW((b)+12), _E8G2_ROW((b)+13), _E8G2_ROW((b)+14), _E8G2_ROW((b)+15)
    _E8G2_16(0),   _E8G2_16(16),  _E8G2_16(32),  _E8G2_16(48),
    _E8G2_16(64),  _E8G2_16(80),  _E8G2_16(96),  _E8G2_16(112),
    _E8G2_16(128), _E8G2_16(144), _E8G2_16(160), _E8G2_16(176),
    _E8G2_16(192), _E8G2_16(208), _E8G2_16(224), _E8G2_16(240)
#undef _E8G2_16
#undef _E8G2_ROW
};

static __device__ const uint8_t d_e8g2_rht_bits[32] = {
    ggml_e8g2_rht_bits[0],  ggml_e8g2_rht_bits[1],  ggml_e8g2_rht_bits[2],  ggml_e8g2_rht_bits[3],
    ggml_e8g2_rht_bits[4],  ggml_e8g2_rht_bits[5],  ggml_e8g2_rht_bits[6],  ggml_e8g2_rht_bits[7],
    ggml_e8g2_rht_bits[8],  ggml_e8g2_rht_bits[9],  ggml_e8g2_rht_bits[10], ggml_e8g2_rht_bits[11],
    ggml_e8g2_rht_bits[12], ggml_e8g2_rht_bits[13], ggml_e8g2_rht_bits[14], ggml_e8g2_rht_bits[15],
    ggml_e8g2_rht_bits[16], ggml_e8g2_rht_bits[17], ggml_e8g2_rht_bits[18], ggml_e8g2_rht_bits[19],
    ggml_e8g2_rht_bits[20], ggml_e8g2_rht_bits[21], ggml_e8g2_rht_bits[22], ggml_e8g2_rht_bits[23],
    ggml_e8g2_rht_bits[24], ggml_e8g2_rht_bits[25], ggml_e8g2_rht_bits[26], ggml_e8g2_rht_bits[27],
    ggml_e8g2_rht_bits[28], ggml_e8g2_rht_bits[29], ggml_e8g2_rht_bits[30], ggml_e8g2_rht_bits[31]
};

static __device__ __forceinline__ void e8g2_warp_fwht256(float v[8], const int lane) {
    // Stage h = 1
    {
        float a, b;
        a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
        a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
        a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
        a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;
    }
    // Stage h = 2
    {
        float a, b;
        a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
        a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
        a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
        a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;
    }
    // Stage h = 4
    {
        float a, b;
        a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
        a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
        a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
        a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;
    }
    // Stages h = 8, 16, 32, 64, 128 via 5 warp shuffle_xor rounds
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        const int mask = 1 << step;
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
}

template <typename dst_t>
static __device__ __forceinline__ dst_t e8g2_cast_out(float x) {
    return ggml_cuda_cast<dst_t>(x);
}

template <typename dst_t>
static __global__ void dequantize_block_e8g2_kernel(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t nb) {
    __shared__ uint16_t s_cb[256 * 8];
    const uint4 * src_cb = (const uint4 *) d_e8g2_cb_f16;
    uint4 * dst_cb = (uint4 *) s_cb;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        dst_cb[i] = src_cb[i];
    }
    __syncthreads();

    const int64_t ib = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (ib >= nb) {
        return;
    }

    const block_e8g2 * xb = (const block_e8g2 *) vx + ib;
    const uint16_t code = xb->qs[lane];
    const int idx = (int) (code & 0xFFu) * 8;
    const uint32_t sgn = code >> 8;
    const float d = __half2float(xb->d) * 0.0625f;

    float v[8];
    const uint4 cw = *(const uint4 *) (s_cb + idx);
    const uint32_t words[4] = { cw.x, cw.y, cw.z, cw.w };
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t m = (((sgn >> (2 * p)) & 1u) << 15) | (((sgn >> (2 * p + 1)) & 1u) << 31);
        const uint32_t xw = words[p] ^ m;
        const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&xw));
        v[2 * p + 0] = f2.x * d;
        v[2 * p + 1] = f2.y * d;
    }

    e8g2_warp_fwht256(v, lane);

    const uint8_t rht = d_e8g2_rht_bits[lane];
    dst_t * out = y + ib * QK_E8G2 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = (rht & (1u << j)) ? -v[j] : v[j];
        out[j] = e8g2_cast_out<dst_t>(val);
    }
}

template <typename dst_t>
void dequantize_row_e8g2_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_E8G2;
    constexpr int warps_per_block = 8;
    const int64_t grid = (nb + warps_per_block - 1) / warps_per_block;
    dequantize_block_e8g2_kernel<dst_t><<<grid, warps_per_block * 32, 0, stream>>>(vx, y, nb);
}

template void dequantize_row_e8g2_cuda<float>      (const void *, float       *, const int64_t, cudaStream_t);
template void dequantize_row_e8g2_cuda<half>       (const void *, half        *, const int64_t, cudaStream_t);
template void dequantize_row_e8g2_cuda<nv_bfloat16>(const void *, nv_bfloat16 *, const int64_t, cudaStream_t);

template <typename dst_t>
static __global__ void get_rows_e8g2_kernel(
        const char * __restrict__ src0, const char * __restrict__ src1, char * __restrict__ dst,
        const int64_t nb_row, const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne10, const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3) {
    const int64_t i10 = blockIdx.x;
    const int64_t i11 = blockIdx.y;
    const int64_t i12 = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    const int32_t row = *(const int32_t *) (src1 + i10 * nb10 + i11 * nb11 + i12 * nb12);
    const block_e8g2 * x_row = (const block_e8g2 *) (src0 + (size_t) row * nb01 + i11 * nb02 + i12 * nb03);
    dst_t * y_row = (dst_t *) (dst + i10 * nb1 + i11 * nb2 + i12 * nb3);

    const uint8_t rht = d_e8g2_rht_bits[lane];
    for (int64_t ib = warp; ib < nb_row; ib += nwarps) {
        const block_e8g2 * xb = x_row + ib;
        const uint16_t code = xb->qs[lane];
        const int idx = (int) (code & 0xFFu) * 8;
        const uint8_t sgn = (uint8_t) (code >> 8);
        const float d = __half2float(xb->d) * 0.0625f;

        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = __half2float(__ushort_as_half(d_e8g2_cb_f16[idx + j]));
            v[j] = ((sgn & (1u << j)) ? -w : w) * d;
        }
        e8g2_warp_fwht256(v, lane);

        dst_t * out = y_row + ib * QK_E8G2 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = e8g2_cast_out<dst_t>((rht & (1u << j)) ? -v[j] : v[j]);
        }
    }
}

template <typename dst_t>
void get_rows_cuda_e8g2(
        const void * src0_d, const int32_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {
    const int64_t nb_row = ne00 / QK_E8G2;
    const dim3 grid((unsigned int) ne10, (unsigned int) ne11, (unsigned int) ne12);
    const int threads = (int) std::min<int64_t>(nb_row * 32, 256);
    get_rows_e8g2_kernel<dst_t><<<grid, threads, 0, stream>>>(
        (const char *) src0_d, (const char *) src1_d, (char *) dst_d,
        nb_row, nb01, nb02, nb03, ne10, nb10, nb11, nb12, nb1, nb2, nb3);
}

template void get_rows_cuda_e8g2<float>      (const void *, const int32_t *, float       *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);
template void get_rows_cuda_e8g2<half>       (const void *, const int32_t *, half        *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);
template void get_rows_cuda_e8g2<nv_bfloat16>(const void *, const int32_t *, nv_bfloat16 *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);
template void get_rows_cuda_e8g2<int32_t>    (const void *, const int32_t *, int32_t     *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);

// Fused warp-RHT-256 + 4 KB shared codebook E8G2 GEMV / small-batch GEMM (MUL_MAT & MUL_MAT_ID).
// Supports optional fused gate + up + GLU (SWIGLU, GEGLU, SWIGLU_OAI, SWIGLU_CLAMP), reusing the
// rotated input xr[0..7] in registers across BOTH up and gate projections (3x fewer launches, 2x less RHT!).
template <typename src1_t, typename dst_t, int NCOLS, bool HAS_IDS, bool HAS_GATE>
static __global__ void mul_mat_vec_e8g2_kernel(
        const char * __restrict__ src0,
        const char * __restrict__ src0_gate,
        const char * __restrict__ src1,
        const int32_t * __restrict__ ids,
        char * __restrict__ dst,
        const int64_t ne00, const int64_t ne01,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne11, const int64_t ne12,
        const size_t nb11, const size_t nb12, const size_t nb13,
        const size_t nb1,  const size_t nb2,  const size_t nb3,
        const int64_t r2,  const int64_t r3,
        const int64_t ids_nb0, const int64_t ids_nb1,
        const ggml_glu_op glu_op, const float glu_limit) {
    constexpr int NWARPS = 2;
    constexpr int NR0    = 2;

    __shared__ uint16_t s_cb[256 * 8];
    const uint4 * src_cb = (const uint4 *) d_e8g2_cb_f16;
    uint4 * dst_cb = (uint4 *) s_cb;
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += NWARPS * 32) {
        dst_cb[i] = src_cb[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t first_row = ((int64_t) blockIdx.x * NWARPS + warp) * NR0;
    if (first_row >= ne01) {
        return;
    }

    const int64_t nb = ne00 / QK_E8G2;
    const uint8_t rht = d_e8g2_rht_bits[lane];

    const char * src0_base = nullptr;
    const char * gate_base = nullptr;
    const char * src1_base[NCOLS];
    dst_t      * dst_base[NCOLS];

    if constexpr (HAS_IDS) {
        const int64_t i_slot = blockIdx.y;
        const int64_t i_tok  = blockIdx.z;
        const int32_t expert = *(const int32_t *) ((const char *) ids + i_slot * ids_nb0 + i_tok * ids_nb1);
        if (expert < 0) {
            if (lane == 0) {
                dst_t * dptr = (dst_t *) (dst + i_slot * nb1 + i_tok * nb2);
                #pragma unroll
                for (int r = 0; r < NR0; ++r) {
                    if (first_row + r < ne01) {
                        dptr[first_row + r] = e8g2_cast_out<dst_t>(0.0f);
                    }
                }
            }
            return;
        }
        src0_base = src0 + (size_t) expert * nb02;
        if constexpr (HAS_GATE) {
            gate_base = src0_gate + (size_t) expert * nb02;
        }
        const int64_t i11 = i_slot % ne11;
        src1_base[0] = src1 + i11 * nb11 + i_tok * nb12;
        dst_base[0]  = (dst_t *) (dst + i_slot * nb1 + i_tok * nb2);
    } else {
        const int64_t im  = blockIdx.z;
        const int64_t i12 = im % ne12;
        const int64_t i13 = im / ne12;
        src0_base = src0 + (i12 / r2) * nb02 + (i13 / r3) * nb03;
        if constexpr (HAS_GATE) {
            gate_base = src0_gate + (i12 / r2) * nb02 + (i13 / r3) * nb03;
        }
        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            src1_base[c] = src1 + (size_t) c * nb11 + i12 * nb12 + i13 * nb13;
            dst_base[c]  = (dst_t *) (dst + (size_t) c * nb1 + i12 * nb2 + i13 * nb3);
        }
    }

    const block_e8g2 * x_row[NR0];
    const block_e8g2 * g_row[NR0];
    #pragma unroll
    for (int r = 0; r < NR0; ++r) {
        const int64_t rr = (first_row + r < ne01) ? (first_row + r) : (ne01 - 1);
        x_row[r] = (const block_e8g2 *) (src0_base + (size_t) rr * nb01);
        if constexpr (HAS_GATE) {
            g_row[r] = (const block_e8g2 *) (gate_base + (size_t) rr * nb01);
        }
    }

    float sumf[NCOLS][NR0];
    float sumg[NCOLS][NR0];
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            sumf[c][r] = 0.0f;
            if constexpr (HAS_GATE) {
                sumg[c][r] = 0.0f;
            }
        }
    }

    auto dot_block = [&](const block_e8g2 * xb, float xr_mat[NCOLS][8], float out_col[NCOLS][NR0], int r) {
        const uint16_t code = xb->qs[lane];
        const int idx = (int) (code & 0xFFu) * 8;
        const uint32_t sgn = code >> 8;
        const float d = __half2float(xb->d) * 0.0625f;

        const uint4 cw = *(const uint4 *) (s_cb + idx);
        const uint32_t words[4] = { cw.x, cw.y, cw.z, cw.w };
        float w[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t m = (((sgn >> (2 * p)) & 1u) << 15) | (((sgn >> (2 * p + 1)) & 1u) << 31);
            const uint32_t xw = words[p] ^ m;
            const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&xw));
            w[2 * p + 0] = f2.x;
            w[2 * p + 1] = f2.y;
        }
        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(w[j], xr_mat[c][j], acc);
            }
            out_col[c][r] = fmaf(d, acc, out_col[c][r]);
        }
    };

    for (int64_t ib = 0; ib < nb; ++ib) {
        float xr[NCOLS][8];
        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const src1_t * yptr = (const src1_t *) src1_base[c] + ib * QK_E8G2 + lane * 8;
            if constexpr (std::is_same_v<src1_t, float>) {
                const float4 f0 = *(const float4 *) (yptr + 0);
                const float4 f1 = *(const float4 *) (yptr + 4);
                xr[c][0] = (rht & 0x01u) ? -f0.x : f0.x;
                xr[c][1] = (rht & 0x02u) ? -f0.y : f0.y;
                xr[c][2] = (rht & 0x04u) ? -f0.z : f0.z;
                xr[c][3] = (rht & 0x08u) ? -f0.w : f0.w;
                xr[c][4] = (rht & 0x10u) ? -f1.x : f1.x;
                xr[c][5] = (rht & 0x20u) ? -f1.y : f1.y;
                xr[c][6] = (rht & 0x40u) ? -f1.z : f1.z;
                xr[c][7] = (rht & 0x80u) ? -f1.w : f1.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = ggml_cuda_cast<float>(yptr[j]);
                    xr[c][j] = (rht & (1u << j)) ? -val : val;
                }
            }
            e8g2_warp_fwht256(xr[c], lane);
        }

        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            dot_block(x_row[r] + ib, xr, sumf, r);
            if constexpr (HAS_GATE) {
                dot_block(g_row[r] + ib, xr, sumg, r);
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            float tot = sumf[c][r];
            float tot_g = 0.0f;
            if constexpr (HAS_GATE) {
                tot_g = sumg[c][r];
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
                if constexpr (HAS_GATE) {
                    tot_g += __shfl_xor_sync(0xFFFFFFFFu, tot_g, mask);
                }
            }
            if (lane == 0 && first_row + r < ne01) {
                float res = tot;
                if constexpr (HAS_GATE) {
                    switch (glu_op) {
                        case GGML_GLU_OP_SWIGLU:
                            res *= ggml_cuda_op_silu_single(tot_g);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            res *= ggml_cuda_op_gelu_single(tot_g);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            res = ggml_cuda_op_swiglu_oai_single(tot_g, res);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            res = ggml_cuda_op_swiglu_clamp_single(tot_g, res, glu_limit);
                            break;
                        default:
                            res = res * tot_g;
                            break;
                    }
                }
                dst_base[c][first_row + r] = e8g2_cast_out<dst_t>(res);
            }
        }
    }
}

bool ggml_cuda_should_fuse_mul_mat_vec_e8g2(const ggml_tensor * up, const ggml_tensor * gate) {
    if (!up || !gate) {
        return false;
    }
    const ggml_tensor * src0      = up->src[0];
    const ggml_tensor * src0_gate = gate->src[0];
    const ggml_tensor * src1      = up->src[1];
    if (!src0 || !src0_gate || !src1) {
        return false;
    }
    if (src0->type != GGML_TYPE_E8G2 || src0_gate->type != GGML_TYPE_E8G2) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) {
        return false;
    }
    if (up->type != GGML_TYPE_F32 && up->type != GGML_TYPE_BF16) {
        return false;
    }
    if (ggml_get_src_scale(up, 0) != nullptr || ggml_get_src_scale(gate, 0) != nullptr) {
        return false;
    }
    if (up->op == GGML_OP_MUL_MAT_ID) {
        return up->ne[2] <= 8;
    }
    return src1->ne[1] <= 8;
}

template <typename src1_t, typename dst_t, bool HAS_GATE>
static void launch_mul_mat_vec_e8g2_typed(
        const ggml_tensor * src0, const ggml_tensor * src0_gate,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {
    constexpr int NWARPS = 2;
    constexpr int NR0    = 2;
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t grid_x = (ne01 + NWARPS * NR0 - 1) / (NWARPS * NR0);
    const char * gate_ptr = HAS_GATE ? (const char *) src0_gate->data : nullptr;

    if (ids != nullptr) {
        const dim3 grid((unsigned int) grid_x, (unsigned int) dst->ne[1], (unsigned int) dst->ne[2]);
        mul_mat_vec_e8g2_kernel<src1_t, dst_t, 1, true, HAS_GATE><<<grid, NWARPS * 32, 0, stream>>>(
            (const char *) src0->data, gate_ptr, (const char *) src1->data, (const int32_t *) ids->data, (char *) dst->data,
            ne00, ne01, src0->nb[1], src0->nb[2], src0->nb[3],
            src1->ne[1], src1->ne[2], src1->nb[1], src1->nb[2], src1->nb[3],
            dst->nb[1], dst->nb[2], dst->nb[3], 1, 1, ids->nb[0], ids->nb[1], glu_op, glu_limit);
        return;
    }

    const int64_t ncols = src1->ne[1];
    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];
    const dim3 grid((unsigned int) grid_x, 1, (unsigned int) (src1->ne[2] * src1->ne[3]));

#define LAUNCH_NCOLS(N) \
    mul_mat_vec_e8g2_kernel<src1_t, dst_t, N, false, HAS_GATE><<<grid, NWARPS * 32, 0, stream>>>( \
        (const char *) src0->data, gate_ptr, (const char *) src1->data, nullptr, (char *) dst->data, \
        ne00, ne01, src0->nb[1], src0->nb[2], src0->nb[3], \
        src1->ne[1], src1->ne[2], src1->nb[1], src1->nb[2], src1->nb[3], \
        dst->nb[1], dst->nb[2], dst->nb[3], r2, r3, 0, 0, glu_op, glu_limit)

    switch (ncols) {
        case 1: LAUNCH_NCOLS(1); break;
        case 2: LAUNCH_NCOLS(2); break;
        case 3: LAUNCH_NCOLS(3); break;
        case 4: LAUNCH_NCOLS(4); break;
        case 5: LAUNCH_NCOLS(5); break;
        case 6: LAUNCH_NCOLS(6); break;
        case 7: LAUNCH_NCOLS(7); break;
        case 8: LAUNCH_NCOLS(8); break;
        default: GGML_ABORT("e8g2 mmvq ncols out of range");
    }
#undef LAUNCH_NCOLS
}

void ggml_cuda_mul_mat_vec_e8g2(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    cudaStream_t stream = ctx.stream();
    const bool has_gate = fusion != nullptr && fusion->gate != nullptr;
    const ggml_tensor * src0_gate = has_gate ? fusion->gate : nullptr;
    const ggml_glu_op glu_op = has_gate ? fusion->glu_op : GGML_GLU_OP_SWIGLU;
    const float glu_limit = has_gate ? fusion->glu_limit : 0.0f;

    auto dispatch = [&](auto tag) {
        constexpr bool HG = decltype(tag)::value;
        if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8g2_typed<float, float, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8g2_typed<nv_bfloat16, nv_bfloat16, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8g2_typed<nv_bfloat16, float, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8g2_typed<float, nv_bfloat16, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else {
            GGML_ABORT("unsupported src1/dst types for ggml_cuda_mul_mat_vec_e8g2");
        }
    };
    if (has_gate) {
        dispatch(std::true_type{});
    } else {
        dispatch(std::false_type{});
    }
}
"""


METAL_MUL_MV_E8G2 = r"""
static inline void ggml_metal_e8g2_warp_fwht256(thread float v[8], ushort tiisg) {
    // Stage h = 1
    {
        float a, b;
        a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
        a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
        a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
        a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;
    }
    // Stage h = 2
    {
        float a, b;
        a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
        a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
        a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
        a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;
    }
    // Stage h = 4
    {
        float a, b;
        a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
        a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
        a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
        a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;
    }
    // Stages h = 8, 16, 32, 64, 128 via 5 simd_shuffle_xor rounds
    FOR_UNROLL (ushort step = 0; step < 5; ++step) {
        const ushort mask = 1u << step;
        const bool hi = (tiisg & mask) != 0;
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            const float peer = simd_shuffle_xor(v[j], mask);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_e8g2_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    (void) shmem;
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_E8G2;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset1 = r1 * args.nb11 + (i12) * args.nb12 + (i13) * args.nb13;
    device const float * y = (device const float *) (src1 + offset1);

    device const block_e8g2 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8g2 *) ((device char *) src0 + offset0);
    }

    const uchar rht = ggml_e8g2_rht_bits[tiisg];
    const uint4 rht_m0 = uint4(
        uint(rht & 0x01u) << 31,
        uint(rht & 0x02u) << 30,
        uint(rht & 0x04u) << 29,
        uint(rht & 0x08u) << 28);
    const uint4 rht_m1 = uint4(
        uint(rht & 0x10u) << 27,
        uint(rht & 0x20u) << 26,
        uint(rht & 0x40u) << 25,
        uint(rht & 0x80u) << 24);
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8g2_cb_u16;

    float sumf[nr0] = { 0.f };

    for (int ib = 0; ib < nb; ++ib) {
        device const uint4 * yb4 = (device const uint4 *) (y + ib * QK_E8G2 + tiisg * 8);
        const float4 y0 = as_type<float4>(yb4[0] ^ rht_m0);
        const float4 y1 = as_type<float4>(yb4[1] ^ rht_m1);
        float v[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
        ggml_metal_e8g2_warp_fwht256(v, tiisg);
        const float4 vr0 = float4(v[0], v[1], v[2], v[3]);
        const float4 vr1 = float4(v[4], v[5], v[6], v[7]);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_e8g2 * xb = ax[row] + ib;
            const ushort code = xb->qs[tiisg];
            const ushort idx2 = (code & 0xFFu) * 2u;
            const ushort sgn  = code >> 8;
            const float  d    = float(xb->d) * 0.0625f;

            // Branchless 16-bit half4 sign-bit XOR before FP16->FP32 conversion
            const ushort4 m0 = ushort4(
                (sgn & 0x01u) << 15,
                (sgn & 0x02u) << 14,
                (sgn & 0x04u) << 13,
                (sgn & 0x08u) << 12);
            const ushort4 m1 = ushort4(
                (sgn & 0x10u) << 11,
                (sgn & 0x20u) << 10,
                (sgn & 0x40u) <<  9,
                (sgn & 0x80u) <<  8);

            const float4 w0 = float4(as_type<half4>(cb_u4[idx2 + 0] ^ m0));
            const float4 w1 = float4(as_type<half4>(cb_u4[idx2 + 1] ^ m1));

            const float acc = dot(w0, vr0) + dot(w1, vr1);
            sumf[row] = fma(d, acc, sumf[row]);
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_e8g2_f32")]]
kernel void kernel_mul_mv_e8g2_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8g2_f32_impl<N_R0_E8G2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}
"""


METAL_GET_ROWS_E8G2 = r"""
[[host_name("kernel_get_rows_e8g2")]]
kernel void kernel_get_rows_e8g2(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3               tgpig[[threadgroup_position_in_grid]],
        ushort              tiisg[[thread_index_in_simdgroup]]) {
    const int32_t ib  = tgpig.x / args.ne10;
    const int32_t i10 = tgpig.x % args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12 * args.nb12 + i11 * args.nb11 + i10 * args.nb10))[0];
    const device block_e8g2 * xb = (const device block_e8g2 *) ((const device char *) src0 + i12 * args.nb03 + i11 * args.nb02 + r * args.nb01) + ib;
    device float * pdst = (device float *) ((device char *) dst + i12 * args.nb3 + i11 * args.nb2 + i10 * args.nb1) + ib * QK_E8G2 + tiisg * 8;

    const ushort code = xb->qs[tiisg];
    const ushort idx  = (code & 0xFFu) * 8u;
    const uchar  sgn  = (uchar) (code >> 8);
    const float  d    = float(xb->d) * 0.0625f;

    float v[8];
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        const float w = float(as_type<half>(ggml_e8g2_cb_u16[idx + j]));
        v[j] = ((sgn & (1u << j)) ? -w : w) * d;
    }

    // Inverse FWHT-256 across 32 lanes
    {
        float a, b;
        a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
        a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
        a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
        a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;
        a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
        a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
        a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
        a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;
        a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
        a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
        a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
        a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;
    }
    FOR_UNROLL (ushort step = 0; step < 5; ++step) {
        const ushort mask = 1u << step;
        const bool hi = (tiisg & mask) != 0;
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            const float peer = simd_shuffle_xor(v[j], mask);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }

    const uchar rht = ggml_e8g2_rht_bits[tiisg];
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        pdst[j] = (rht & (1u << j)) ? -v[j] : v[j];
    }
}
"""


def apply(repo: Path) -> None:
    # =================== 1. APPLE SILICON METAL ===================
    metal_cmake = repo / "ggml/src/ggml-metal/CMakeLists.txt"
    replace_once(
        metal_cmake,
        "set(METALLIB_KERNELS_QUANTIZE   \"${CMAKE_CURRENT_SOURCE_DIR}/kernels/quantize.h\")",
        "set(METALLIB_KERNELS_QUANTIZE   \"${CMAKE_CURRENT_SOURCE_DIR}/kernels/quantize.h\")\n"
        "set(METALLIB_KERNELS_E8G2_CB    \"${CMAKE_CURRENT_SOURCE_DIR}/kernels/e8g2_cb.h\")",
        guard="METALLIB_KERNELS_E8G2_CB",
    )
    replace_once(
        metal_cmake,
        "        file(STRINGS ${SRC} _has_quantize   REGEX \"#include \\\"quantize\\\\.h\\\"\")\n"
        "        if(_has_dequantize)\n"
        "            list(APPEND HEADERS_FOR_SRC ${METALLIB_KERNELS_DEQUANTIZE})\n"
        "        endif()\n"
        "        if(_has_quantize)\n"
        "            list(APPEND HEADERS_FOR_SRC ${METALLIB_KERNELS_QUANTIZE})\n"
        "        endif()",
        "        file(STRINGS ${SRC} _has_quantize   REGEX \"#include \\\"quantize\\\\.h\\\"\")\n"
        "        file(STRINGS ${SRC} _has_e8g2_cb    REGEX \"#include \\\"e8g2_cb\\\\.h\\\"\")\n"
        "        if(_has_dequantize)\n"
        "            list(APPEND HEADERS_FOR_SRC ${METALLIB_KERNELS_DEQUANTIZE})\n"
        "        endif()\n"
        "        if(_has_quantize)\n"
        "            list(APPEND HEADERS_FOR_SRC ${METALLIB_KERNELS_QUANTIZE})\n"
        "        endif()\n"
        "        if(_has_e8g2_cb)\n"
        "            list(APPEND HEADERS_FOR_SRC ${METALLIB_KERNELS_E8G2_CB})\n"
        "        endif()",
        guard="_has_e8g2_cb",
    )
    replace_once(
        metal_cmake,
        "-e \"/\\#include \\\"quantize.h\\\"/d\" ",
        "-e \"/\\#include \\\"quantize.h\\\"/d\" -e \"/\\#include \\\"e8g2_cb.h\\\"/d\" ",
        guard="e8g2_cb.h\\\"/d",
    )

    metal_impl = repo / "ggml/src/ggml-metal/ggml-metal-impl.h"
    replace_once(
        metal_impl,
        "#define N_R0_Q1_0 8\n#define N_SG_Q1_0 2",
        "#define N_R0_Q1_0 8\n#define N_SG_Q1_0 2\n\n#define N_R0_E8G2 4\n#define N_SG_E8G2 2",
        guard="N_R0_E8G2",
    )

    metal_common = repo / "ggml/src/ggml-metal/ggml-metal-common.cpp"
    replace_once(
        metal_common,
        "    return !ggml_is_transposed(op->src[0]) &&\n"
        "           !ggml_is_transposed(op->src[1]) &&\n"
        "           has_simdgroup_mm && ne11 > 8 && ne00 >= 32;",
        "    return op->src[0]->type != GGML_TYPE_E8G2 &&\n"
        "           !ggml_is_transposed(op->src[0]) &&\n"
        "           !ggml_is_transposed(op->src[1]) &&\n"
        "           has_simdgroup_mm && ne11 > 8 && ne00 >= 32;",
        guard="op->src[0]->type != GGML_TYPE_E8G2 &&\n           !ggml_is_transposed",
    )
    replace_once(
        metal_common,
        "    return has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32;",
        "    return op->src[0]->type != GGML_TYPE_E8G2 && has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32;",
        guard="op->src[0]->type != GGML_TYPE_E8G2 && has_simdgroup_mm",
    )

    metal_dev_m = repo / "ggml/src/ggml-metal/ggml-metal-device.m"
    replace_once(
        metal_dev_m,
        "    if (op->src[0]->type == GGML_TYPE_F8_E4M3) {\n"
        "        return true;\n"
        "    }",
        "    if (op->src[0]->type == GGML_TYPE_F8_E4M3) {\n"
        "        return true;\n"
        "    }\n\n"
        "    if (op->src[0]->type == GGML_TYPE_E8G2) {\n"
        "        return op->src[1]->type == GGML_TYPE_F32;\n"
        "    }",
        guard="GGML_TYPE_E8G2",
    )

    metal_dev_cpp = repo / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    # Replace both occurrences (mul_mv and mul_mv_id)
    text = metal_dev_cpp.read_text(encoding="utf-8")
    if "GGML_TYPE_E8G2" not in text:
        old_blk = (
            "        case GGML_TYPE_Q1_0:\n"
            "            {\n"
            "                nsg = N_SG_Q1_0;\n"
            "                nr0 = N_R0_Q1_0;\n"
            "            } break;"
        )
        new_blk = (
            old_blk + "\n"
            "        case GGML_TYPE_E8G2:\n"
            "            {\n"
            "                nsg  = N_SG_E8G2;\n"
            "                nr0  = N_R0_E8G2;\n"
            "            } break;"
        )
        cnt = text.count(old_blk)
        if cnt != 2:
            raise RuntimeError(f"Expected 2 Q1_0 blocks in {metal_dev_cpp}, got {cnt}")
        metal_dev_cpp.write_text(text.replace(old_blk, new_blk), encoding="utf-8")
        print(f"[ok]   {metal_dev_cpp} (2 replacements)")
    else:
        print(f"[skip] {metal_dev_cpp}")

    metal_ops = repo / "ggml/src/ggml-metal/ggml-metal-ops.cpp"
    replace_once(
        metal_ops,
        "    const int nth = std::min(args.ne00t, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));\n"
        "\n"
        "    const int nw0 = (args.ne00t + nth - 1)/nth;",
        "    if (op->src[0]->type == GGML_TYPE_E8G2) {\n"
        "        args.ne00t = ne00 / ggml_blck_size(GGML_TYPE_E8G2);\n"
        "        ggml_metal_encoder_set_pipeline(enc, pipeline);\n"
        "        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);\n"
        "        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);\n"
        "        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);\n"
        "        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);\n"
        "        ggml_metal_encoder_dispatch_threadgroups(enc, args.ne00t * ne10, ne11, ne12, 32, 1, 1);\n"
        "        return 1;\n"
        "    }\n\n"
        "    const int nth = std::min(args.ne00t, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));\n"
        "\n"
        "    const int nw0 = (args.ne00t + nth - 1)/nth;",
        guard="op->src[0]->type == GGML_TYPE_E8G2",
    )

    mul_mv_metal = repo / "ggml/src/ggml-metal/kernels/mul_mv.metal"
    replace_once(
        mul_mv_metal,
        "#include \"common.h\"",
        "#include \"common.h\"\n#include \"e8g2_cb.h\"",
        guard="e8g2_cb.h",
    )
    replace_once(
        mul_mv_metal,
        "[[host_name(\"kernel_mul_mv_q1_0_f32\")]]",
        METAL_MUL_MV_E8G2 + "\n[[host_name(\"kernel_mul_mv_q1_0_f32\")]]",
        guard="kernel_mul_mv_e8g2_f32",
    )
    replace_once(
        mul_mv_metal,
        "template [[host_name(\"kernel_mul_mv_id_q1_0_f32\")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;",
        "template [[host_name(\"kernel_mul_mv_id_q1_0_f32\")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;\n"
        "template [[host_name(\"kernel_mul_mv_id_e8g2_f32\")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_e8g2_f32_impl<N_R0_E8G2>>>;",
        guard="kernel_mul_mv_id_e8g2_f32",
    )

    quantize_metal = repo / "ggml/src/ggml-metal/kernels/quantize.metal"
    replace_once(
        quantize_metal,
        "#include \"common.h\"",
        "#include \"common.h\"\n#include \"e8g2_cb.h\"",
        guard="e8g2_cb.h",
    )
    replace_once(
        quantize_metal,
        "template [[host_name(\"kernel_get_rows_q1_0\")]]    kernel get_rows_q_t kernel_get_rows_q<block_q1_0,    8, dequantize_q1_0>;",
        METAL_GET_ROWS_E8G2 + "\ntemplate [[host_name(\"kernel_get_rows_q1_0\")]]    kernel get_rows_q_t kernel_get_rows_q<block_q1_0,    8, dequantize_q1_0>;",
        guard="kernel_get_rows_e8g2",
    )

    # =================== 2. NVIDIA CUDA ===================
    (repo / "ggml/src/ggml-cuda/e8g2.cuh").write_text(CUDA_E8G2_CUH, encoding="utf-8")
    (repo / "ggml/src/ggml-cuda/e8g2.cu").write_text(CUDA_E8G2_CU, encoding="utf-8")
    print(f"[ok]   {repo / 'ggml/src/ggml-cuda/e8g2.cuh'}")
    print(f"[ok]   {repo / 'ggml/src/ggml-cuda/e8g2.cu'}")

    cuda_mm = repo / "ggml/src/ggml-cuda/mm.cu"
    replace_once(
        cuda_mm,
        "#include \"mmvq.cuh\"",
        "#include \"mmvq.cuh\"\n#include \"e8g2.cuh\"",
        guard="e8g2.cuh",
    )
    replace_once(
        cuda_mm,
        "    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {",
        "    if (src0->type == GGML_TYPE_E8G2 && ne11 <= MMVQ_MAX_BATCH_SIZE) {\n"
        "        ggml_cuda_mul_mat_vec_e8g2(ctx, src0, src1, nullptr, dst);\n"
        "        return false;\n"
        "    }\n"
        "    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {",
        guard="ggml_cuda_mul_mat_vec_e8g2(ctx, src0, src1, nullptr",
    )
    replace_once(
        cuda_mm,
        "    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {\n"
        "        if (ggml_is_quantized(src0->type)) {",
        "    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {\n"
        "        if (src0->type == GGML_TYPE_E8G2) {\n"
        "            return false;\n"
        "        }\n"
        "        if (ggml_is_quantized(src0->type)) {",
        guard="if (src0->type == GGML_TYPE_E8G2) {\n            return false;\n        }",
    )
    replace_once(
        cuda_mm,
        "        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {\n"
        "            if (ggml_is_quantized(src0->type)) {",
        "        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {\n"
        "            if (src0->type == GGML_TYPE_E8G2) {\n"
        "                ggml_cuda_mul_mat_vec_e8g2(ctx, src0, src1, ids, dst);\n"
        "                return false;\n"
        "            }\n"
        "            if (ggml_is_quantized(src0->type)) {",
        guard="ggml_cuda_mul_mat_vec_e8g2(ctx, src0, src1, ids",
    )

    cuda_convert = repo / "ggml/src/ggml-cuda/convert.cu"
    replace_once(
        cuda_convert,
        "#include \"convert.cuh\"",
        "#include \"convert.cuh\"\n#include \"e8g2.cuh\"",
        guard="e8g2.cuh",
    )
    text = cuda_convert.read_text(encoding="utf-8")
    if "GGML_TYPE_E8G2" not in text:
        old_conv = "        case GGML_TYPE_IQ2_XXS:\n            return dequantize_row_iq2_xxs_cuda;"
        new_conv = old_conv + "\n        case GGML_TYPE_E8G2:\n            return dequantize_row_e8g2_cuda;"
        cnt = text.count(old_conv)
        if cnt != 3:
            raise RuntimeError(f"Expected 3 IQ2_XXS cases in {cuda_convert}, got {cnt}")
        cuda_convert.write_text(text.replace(old_conv, new_conv), encoding="utf-8")
        print(f"[ok]   {cuda_convert} (3 replacements)")
    else:
        print(f"[skip] {cuda_convert}")

    cuda_getrows = repo / "ggml/src/ggml-cuda/getrows.cu"
    replace_once(
        cuda_getrows,
        "#include \"getrows.cuh\"",
        "#include \"getrows.cuh\"\n#include \"e8g2.cuh\"",
        guard="e8g2.cuh",
    )
    replace_once(
        cuda_getrows,
        "        case GGML_TYPE_IQ2_XXS:\n"
        "            get_rows_cuda_kq<32, dst_t, dequantize_iq2_xxs<dst_t>>(src0_d, src1_d, dst_d,\n"
        "                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);\n"
        "            break;",
        "        case GGML_TYPE_IQ2_XXS:\n"
        "            get_rows_cuda_kq<32, dst_t, dequantize_iq2_xxs<dst_t>>(src0_d, src1_d, dst_d,\n"
        "                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);\n"
        "            break;\n"
        "        case GGML_TYPE_E8G2:\n"
        "            get_rows_cuda_e8g2<dst_t>(src0_d, src1_d, dst_d,\n"
        "                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);\n"
        "            break;",
        guard="GGML_TYPE_E8G2",
    )

    cuda_cu = repo / "ggml/src/ggml-cuda/ggml-cuda.cu"
    text = cuda_cu.read_text(encoding="utf-8")
    if "GGML_TYPE_E8G2" not in text:
        old_s = "                    case GGML_TYPE_IQ2_XXS:"
        new_s = "                    case GGML_TYPE_IQ2_XXS:\n                    case GGML_TYPE_E8G2:"
        cnt = text.count(old_s)
        if cnt < 2:
            raise RuntimeError(f"Expected >= 2 IQ2_XXS cases in {cuda_cu}, got {cnt}")
        cuda_cu.write_text(text.replace(old_s, new_s), encoding="utf-8")
        print(f"[ok]   {cuda_cu} ({cnt} replacements)")
    else:
        print(f"[skip] {cuda_cu}")

    cuda_mmvq = repo / "ggml/src/ggml-cuda/mmvq.cu"
    replace_once(
        cuda_mmvq,
        "bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {\n"
        "    if (!ggml_is_quantized(type)) {",
        "bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {\n"
        "    if (!ggml_is_quantized(type) || type == GGML_TYPE_E8G2) {",
        guard="|| type == GGML_TYPE_E8G2",
    )

    cuda_fusion = repo / "ggml/src/ggml-cuda/fusion.cu"
    replace_once(
        cuda_fusion,
        "#include \"mmvq.cuh\"",
        "#include \"mmvq.cuh\"\n#include \"e8g2.cuh\"",
        guard="e8g2.cuh",
    )
    replace_once(
        cuda_fusion,
        "            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {\n"
        "                ggml_cuda_mm_fusion_args_host fusion_data{};\n"
        "                fusion_data.gate       = gate->src[0];\n"
        "                fusion_data.x_scale    = ggml_get_src_scale(up, 0);\n"
        "                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);\n"
        "                fusion_data.glu_op     = ggml_get_glu_op(glu);\n"
        "                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);\n"
        "\n"
        "                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);\n"
        "                fused_mul_mat_vec = true;\n"
        "                fused_node_count  = 3;\n"
        "                break;\n"
        "            }",
        "            if (ggml_cuda_should_fuse_mul_mat_vec_e8g2(up, gate)) {\n"
        "                ggml_cuda_mm_fusion_args_host fusion_data{};\n"
        "                fusion_data.gate      = gate->src[0];\n"
        "                fusion_data.glu_op    = ggml_get_glu_op(glu);\n"
        "                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);\n"
        "\n"
        "                ggml_cuda_mul_mat_vec_e8g2(*cuda_ctx, src0, src1, ids, glu, &fusion_data);\n"
        "                fused_mul_mat_vec = true;\n"
        "                fused_node_count  = 3;\n"
        "                break;\n"
        "            }\n\n"
        "            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {\n"
        "                ggml_cuda_mm_fusion_args_host fusion_data{};\n"
        "                fusion_data.gate       = gate->src[0];\n"
        "                fusion_data.x_scale    = ggml_get_src_scale(up, 0);\n"
        "                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);\n"
        "                fusion_data.glu_op     = ggml_get_glu_op(glu);\n"
        "                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);\n"
        "\n"
        "                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);\n"
        "                fused_mul_mat_vec = true;\n"
        "                fused_node_count  = 3;\n"
        "                break;\n"
        "            }",
        guard="ggml_cuda_should_fuse_mul_mat_vec_e8g2",
    )

    print("All Metal + CUDA E8G2 GPU kernels applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
