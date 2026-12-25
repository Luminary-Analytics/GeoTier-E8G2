#!/usr/bin/env python3
"""
GeoTier v13.3 Native CUDA Dispatch & Fused Kernels for GGML_TYPE_E8M_CLIFFS (1.0625 bpw, 34 B / 256w).

Wires complete end-to-end NVIDIA CUDA support for `GGML_TYPE_E8M_CLIFFS = 47` (zero codebook LUT,
zero shared memory, warp-register RHT-256 + sign-bit dot product) on top of the GeoTier v13.2
patch stack:
  1. Writes `ggml/src/ggml-cuda/e8m_cliffs.cuh` and `ggml/src/ggml-cuda/e8m_cliffs.cu`:
       - `dequantize_row_e8m_cliffs_cuda<float | half | nv_bfloat16>` (exact match to CPU ref;
         automatically enables cuBLAS large-batch fallback for any `N > 128`!)
       - `get_rows_cuda_e8m_cliffs<float | half | nv_bfloat16 | int32_t>`
       - `ggml_cuda_mul_mat_vec_e8m_cliffs`: native `MUL_MAT` (`ncols=1..8`) and `MUL_MAT_ID`
         (`ne2 <= 128`) in `F32`/`BF16` with optional fused `gate + up + GLU` (`SWIGLU`, `GEGLU`,
         `SWIGLU_OAI`, `SWIGLU_CLAMP`, and Kimi K3.1 `SITU`), reusing warp-rotated `xr[0..7]`
         in registers across both `gate` and `up` with ZERO shared memory.
  2. Hooks `GGML_TYPE_E8M_CLIFFS` cleanly into:
       - `ggml/src/ggml-cuda/mm.cu`
       - `ggml/src/ggml-cuda/convert.cu`
       - `ggml/src/ggml-cuda/getrows.cu`
       - `ggml/src/ggml-cuda/ggml-cuda.cu`
       - `ggml/src/ggml-cuda/mmvq.cu`
       - `ggml/src/ggml-cuda/fusion.cu`

Idempotent: safe to re-run on an already-patched tree.

Usage:
  python3 apply_e8m_cliffs_cuda_v13_3.py /path/to/llama-cpp-e8g2
"""
from __future__ import annotations

import sys
from pathlib import Path


def replace_once(path: Path, old: str, new: str, guard: str | None = None) -> None:
    text = path.read_text(encoding="utf-8")
    if guard and guard in text:
        print(f"[skip] {path.name} already contains {guard!r}")
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {count} for:\n{old[:260]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


CUDA_E8M_CLIFFS_CUH = r"""#pragma once

#include "common-context.cuh"
#include "convert.cuh"
#include "mm.cuh"

void ggml_cuda_mul_mat_vec_e8m_cliffs(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

bool ggml_cuda_should_fuse_mul_mat_vec_e8m_cliffs(const ggml_tensor * up, const ggml_tensor * gate);

template <typename dst_t>
void dequantize_row_e8m_cliffs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream);

template <typename dst_t>
void get_rows_cuda_e8m_cliffs(
    const void * src0_d, const int32_t * src1_d, dst_t * dst_d,
    const int64_t ne00, const size_t nb01, const size_t nb02, const size_t nb03,
    const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const size_t nb10, const size_t nb11, const size_t nb12,
    const size_t nb1, const size_t nb2, const size_t nb3,
    cudaStream_t stream);
"""


CUDA_E8M_CLIFFS_CU = r"""#include "e8m_cliffs.cuh"
#include "unary.cuh"
#include "../ggml-e8g2-cb.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef GGML_E8M_CB_RMS
#define GGML_E8M_CB_RMS 1.02299402f
#endif

static __device__ const uint8_t d_e8m_rht_bits[32] = {
    ggml_e8g2_rht_bits[0],  ggml_e8g2_rht_bits[1],  ggml_e8g2_rht_bits[2],  ggml_e8g2_rht_bits[3],
    ggml_e8g2_rht_bits[4],  ggml_e8g2_rht_bits[5],  ggml_e8g2_rht_bits[6],  ggml_e8g2_rht_bits[7],
    ggml_e8g2_rht_bits[8],  ggml_e8g2_rht_bits[9],  ggml_e8g2_rht_bits[10], ggml_e8g2_rht_bits[11],
    ggml_e8g2_rht_bits[12], ggml_e8g2_rht_bits[13], ggml_e8g2_rht_bits[14], ggml_e8g2_rht_bits[15],
    ggml_e8g2_rht_bits[16], ggml_e8g2_rht_bits[17], ggml_e8g2_rht_bits[18], ggml_e8g2_rht_bits[19],
    ggml_e8g2_rht_bits[20], ggml_e8g2_rht_bits[21], ggml_e8g2_rht_bits[22], ggml_e8g2_rht_bits[23],
    ggml_e8g2_rht_bits[24], ggml_e8g2_rht_bits[25], ggml_e8g2_rht_bits[26], ggml_e8g2_rht_bits[27],
    ggml_e8g2_rht_bits[28], ggml_e8g2_rht_bits[29], ggml_e8g2_rht_bits[30], ggml_e8g2_rht_bits[31]
};

static __device__ __forceinline__ void e8m_cliffs_warp_fwht256(float v[8], const int lane) {
    {
        float a, b;
        a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
        a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
        a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
        a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;
    }
    {
        float a, b;
        a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
        a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
        a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
        a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;
    }
    {
        float a, b;
        a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
        a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
        a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
        a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;
    }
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
static __device__ __forceinline__ dst_t e8m_cliffs_cast_out(float x) {
    return ggml_cuda_cast<dst_t>(x);
}

// ============================ Dequantize (Zero Codebook LUT, Zero Shared Mem)

template <typename dst_t>
static __global__ void dequantize_block_e8m_cliffs_kernel(
        const void * __restrict__ vx,
        dst_t * __restrict__ y,
        const int64_t nb) {
    const int64_t ib = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (ib >= nb) {
        return;
    }

    const block_e8m_cliffs * xb = (const block_e8m_cliffs *) vx + ib;
    const uint32_t sgn = (uint32_t) xb->sgn[lane];
    const float scale  = __half2float(xb->d) * (GGML_E8M_CB_RMS * 0.0625f);

    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = (sgn & (1u << j)) ? -scale : scale;
    }

    e8m_cliffs_warp_fwht256(v, lane);

    const uint8_t rht = d_e8m_rht_bits[lane];
    dst_t * out = y + ib * QK_E8M + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = (rht & (1u << j)) ? -v[j] : v[j];
        out[j] = e8m_cliffs_cast_out<dst_t>(val);
    }
}

template <typename dst_t>
void dequantize_row_e8m_cliffs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_E8M;
    constexpr int warps_per_block = 8;
    const int64_t grid = (nb + warps_per_block - 1) / warps_per_block;
    dequantize_block_e8m_cliffs_kernel<dst_t><<<grid, warps_per_block * 32, 0, stream>>>(vx, y, nb);
}

template void dequantize_row_e8m_cliffs_cuda<float>      (const void *, float       *, const int64_t, cudaStream_t);
template void dequantize_row_e8m_cliffs_cuda<half>       (const void *, half        *, const int64_t, cudaStream_t);
template void dequantize_row_e8m_cliffs_cuda<nv_bfloat16>(const void *, nv_bfloat16 *, const int64_t, cudaStream_t);

// ============================ get_rows

template <typename dst_t>
static __global__ void get_rows_e8m_cliffs_kernel(
        const char * __restrict__ src0, const char * __restrict__ src1, char * __restrict__ dst,
        const int64_t nb_row, const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne10, const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3) {
    const int64_t i10 = blockIdx.x;
    const int64_t i11 = blockIdx.y;
    const int64_t i12 = blockIdx.z;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    const int32_t row = *(const int32_t *) (src1 + i10 * nb10 + i11 * nb11 + i12 * nb12);
    const block_e8m_cliffs * x_row = (const block_e8m_cliffs *) (src0 + (size_t) row * nb01 + i11 * nb02 + i12 * nb03);
    dst_t * y_row = (dst_t *) (dst + i10 * nb1 + i11 * nb2 + i12 * nb3);

    const uint8_t rht = d_e8m_rht_bits[lane];
    for (int64_t ib = warp; ib < nb_row; ib += nwarps) {
        const block_e8m_cliffs * xb = x_row + ib;
        const uint32_t sgn = (uint32_t) xb->sgn[lane];
        const float scale  = __half2float(xb->d) * (GGML_E8M_CB_RMS * 0.0625f);

        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = (sgn & (1u << j)) ? -scale : scale;
        }
        e8m_cliffs_warp_fwht256(v, lane);

        dst_t * out = y_row + ib * QK_E8M + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = e8m_cliffs_cast_out<dst_t>((rht & (1u << j)) ? -v[j] : v[j]);
        }
    }
}

template <typename dst_t>
void get_rows_cuda_e8m_cliffs(
        const void * src0_d, const int32_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {
    const int64_t nb_row = ne00 / QK_E8M;
    const dim3 grid((unsigned int) ne10, (unsigned int) ne11, (unsigned int) ne12);
    const int threads = (int) std::min<int64_t>(nb_row * 32, 256);
    get_rows_e8m_cliffs_kernel<dst_t><<<grid, threads, 0, stream>>>(
        (const char *) src0_d, (const char *) src1_d, (char *) dst_d,
        nb_row, nb01, nb02, nb03, ne10, nb10, nb11, nb12, nb1, nb2, nb3);
}

template void get_rows_cuda_e8m_cliffs<float>      (const void *, const int32_t *, float       *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);
template void get_rows_cuda_e8m_cliffs<half>       (const void *, const int32_t *, half        *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);
template void get_rows_cuda_e8m_cliffs<nv_bfloat16>(const void *, const int32_t *, nv_bfloat16 *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);
template void get_rows_cuda_e8m_cliffs<int32_t>    (const void *, const int32_t *, int32_t     *, int64_t, size_t, size_t, size_t, int64_t, int64_t, int64_t, size_t, size_t, size_t, size_t, size_t, size_t, cudaStream_t);

// ============================ Fused Warp-RHT-256 E8M_CLIFFS GEMV / MUL_MAT_ID (Zero Shared Memory!)

template <typename src1_t, typename dst_t, int NCOLS, bool HAS_IDS, bool HAS_GATE>
static __global__ void mul_mat_vec_e8m_cliffs_kernel(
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
        const ggml_glu_op glu_op, const float glu_limit, const float glu_alpha) {
    constexpr int NWARPS = 4;
    constexpr int NR0    = 2;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t first_row = ((int64_t) blockIdx.x * NWARPS + warp) * NR0;
    if (first_row >= ne01) {
        return;
    }

    const int64_t nb = ne00 / QK_E8M;
    const uint8_t rht = d_e8m_rht_bits[lane];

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
                        dptr[first_row + r] = e8m_cliffs_cast_out<dst_t>(0.0f);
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

    const block_e8m_cliffs * x_row[NR0];
    const block_e8m_cliffs * g_row[NR0];
    #pragma unroll
    for (int r = 0; r < NR0; ++r) {
        const int64_t rr = (first_row + r < ne01) ? (first_row + r) : (ne01 - 1);
        x_row[r] = (const block_e8m_cliffs *) (src0_base + (size_t) rr * nb01);
        if constexpr (HAS_GATE) {
            g_row[r] = (const block_e8m_cliffs *) (gate_base + (size_t) rr * nb01);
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

    auto dot_block = [&](const block_e8m_cliffs * xb, float xr_mat[NCOLS][8], float out_col[NCOLS][NR0], int r) {
        const uint32_t sgn = (uint32_t) xb->sgn[lane];
        const float d = __half2float(xb->d) * (GGML_E8M_CB_RMS * 0.0625f);
        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            float acc = ((sgn & 0x01u) ? -xr_mat[c][0] : xr_mat[c][0])
                      + ((sgn & 0x02u) ? -xr_mat[c][1] : xr_mat[c][1])
                      + ((sgn & 0x04u) ? -xr_mat[c][2] : xr_mat[c][2])
                      + ((sgn & 0x08u) ? -xr_mat[c][3] : xr_mat[c][3])
                      + ((sgn & 0x10u) ? -xr_mat[c][4] : xr_mat[c][4])
                      + ((sgn & 0x20u) ? -xr_mat[c][5] : xr_mat[c][5])
                      + ((sgn & 0x40u) ? -xr_mat[c][6] : xr_mat[c][6])
                      + ((sgn & 0x80u) ? -xr_mat[c][7] : xr_mat[c][7]);
            out_col[c][r] = fmaf(d, acc, out_col[c][r]);
        }
    };

    for (int64_t ib = 0; ib < nb; ++ib) {
        float xr[NCOLS][8];
        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const src1_t * yptr = (const src1_t *) src1_base[c] + ib * QK_E8M + lane * 8;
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
            e8m_cliffs_warp_fwht256(xr[c], lane);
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
            float tot   = sumf[c][r];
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
                        case GGML_GLU_OP_SITU:
                            res = ggml_cuda_op_situ_single(tot_g, res, glu_alpha, glu_limit);
                            break;
                        default:
                            res = res * tot_g;
                            break;
                    }
                }
                dst_base[c][first_row + r] = e8m_cliffs_cast_out<dst_t>(res);
            }
        }
    }
}

bool ggml_cuda_should_fuse_mul_mat_vec_e8m_cliffs(const ggml_tensor * up, const ggml_tensor * gate) {
    if (!up || !gate) {
        return false;
    }
    const ggml_tensor * src0      = up->src[0];
    const ggml_tensor * src0_gate = gate->src[0];
    const ggml_tensor * src1      = up->src[1];
    if (!src0 || !src0_gate || !src1) {
        return false;
    }
    if (src0->type != GGML_TYPE_E8M_CLIFFS || src0_gate->type != GGML_TYPE_E8M_CLIFFS) {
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
        return up->ne[2] <= 128;
    }
    return src1->ne[1] <= 8;
}

template <typename src1_t, typename dst_t, bool HAS_GATE>
static void launch_mul_mat_vec_e8m_cliffs_typed(
        const ggml_tensor * src0, const ggml_tensor * src0_gate,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        ggml_glu_op glu_op, float glu_limit, float glu_alpha, cudaStream_t stream) {
    constexpr int NWARPS = 4;
    constexpr int NR0    = 2;
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t grid_x = (ne01 + NWARPS * NR0 - 1) / (NWARPS * NR0);
    const char * gate_ptr = HAS_GATE ? (const char *) src0_gate->data : nullptr;

    if (ids != nullptr) {
        const dim3 grid((unsigned int) grid_x, (unsigned int) dst->ne[1], (unsigned int) dst->ne[2]);
        mul_mat_vec_e8m_cliffs_kernel<src1_t, dst_t, 1, true, HAS_GATE><<<grid, NWARPS * 32, 0, stream>>>(
            (const char *) src0->data, gate_ptr, (const char *) src1->data, (const int32_t *) ids->data, (char *) dst->data,
            ne00, ne01, src0->nb[1], src0->nb[2], src0->nb[3],
            src1->ne[1], src1->ne[2], src1->nb[1], src1->nb[2], src1->nb[3],
            dst->nb[1], dst->nb[2], dst->nb[3], 1, 1, ids->nb[0], ids->nb[1], glu_op, glu_limit, glu_alpha);
        return;
    }

    const int64_t ncols = src1->ne[1];
    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];
    const dim3 grid((unsigned int) grid_x, 1, (unsigned int) (src1->ne[2] * src1->ne[3]));

#define LAUNCH_NCOLS_E8M(N) \
    mul_mat_vec_e8m_cliffs_kernel<src1_t, dst_t, N, false, HAS_GATE><<<grid, NWARPS * 32, 0, stream>>>( \
        (const char *) src0->data, gate_ptr, (const char *) src1->data, nullptr, (char *) dst->data, \
        ne00, ne01, src0->nb[1], src0->nb[2], src0->nb[3], \
        src1->ne[1], src1->ne[2], src1->nb[1], src1->nb[2], src1->nb[3], \
        dst->nb[1], dst->nb[2], dst->nb[3], r2, r3, 0, 0, glu_op, glu_limit, glu_alpha)

    switch (ncols) {
        case 1: LAUNCH_NCOLS_E8M(1); break;
        case 2: LAUNCH_NCOLS_E8M(2); break;
        case 3: LAUNCH_NCOLS_E8M(3); break;
        case 4: LAUNCH_NCOLS_E8M(4); break;
        case 5: LAUNCH_NCOLS_E8M(5); break;
        case 6: LAUNCH_NCOLS_E8M(6); break;
        case 7: LAUNCH_NCOLS_E8M(7); break;
        case 8: LAUNCH_NCOLS_E8M(8); break;
        default: GGML_ABORT("e8m_cliffs mmvq ncols out of range");
    }
#undef LAUNCH_NCOLS_E8M
}

void ggml_cuda_mul_mat_vec_e8m_cliffs(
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
    const float glu_alpha = has_gate ? fusion->glu_alpha : 0.0f;

    auto dispatch = [&](auto tag) {
        constexpr bool HG = decltype(tag)::value;
        if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8m_cliffs_typed<float, float, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8m_cliffs_typed<nv_bfloat16, nv_bfloat16, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8m_cliffs_typed<nv_bfloat16, float, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8m_cliffs_typed<float, nv_bfloat16, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else {
            GGML_ABORT("unsupported src1/dst types for ggml_cuda_mul_mat_vec_e8m_cliffs");
        }
    };
    if (has_gate) {
        dispatch(std::true_type{});
    } else {
        dispatch(std::false_type{});
    }
}
"""


def apply(repo: Path) -> None:
    cuda_dir = repo / "ggml/src/ggml-cuda"
    (cuda_dir / "e8m_cliffs.cuh").write_text(CUDA_E8M_CLIFFS_CUH, encoding="utf-8")
    (cuda_dir / "e8m_cliffs.cu").write_text(CUDA_E8M_CLIFFS_CU, encoding="utf-8")
    print(f"[ok]   {cuda_dir / 'e8m_cliffs.cuh'}")
    print(f"[ok]   {cuda_dir / 'e8m_cliffs.cu'}")

    # 1. ggml/src/ggml-cuda/mm.cu
    cuda_mm = cuda_dir / "mm.cu"
    replace_once(
        cuda_mm,
        '#include "e8rm13.cuh"',
        '#include "e8rm13.cuh"\n#include "e8m_cliffs.cuh"',
        guard='e8m_cliffs.cuh',
    )
    replace_once(
        cuda_mm,
        "    if (src0->type == GGML_TYPE_E8RM13 && ne11 <= MMVQ_MAX_BATCH_SIZE) {\n"
        "        ggml_cuda_mul_mat_vec_e8rm13(ctx, src0, src1, nullptr, dst);\n"
        "        return false;\n"
        "    }",
        "    if (src0->type == GGML_TYPE_E8RM13 && ne11 <= MMVQ_MAX_BATCH_SIZE) {\n"
        "        ggml_cuda_mul_mat_vec_e8rm13(ctx, src0, src1, nullptr, dst);\n"
        "        return false;\n"
        "    }\n"
        "    if (src0->type == GGML_TYPE_E8M_CLIFFS && ne11 <= MMVQ_MAX_BATCH_SIZE) {\n"
        "        ggml_cuda_mul_mat_vec_e8m_cliffs(ctx, src0, src1, nullptr, dst);\n"
        "        return false;\n"
        "    }",
        guard="ggml_cuda_mul_mat_vec_e8m_cliffs(ctx, src0, src1, nullptr",
    )
    replace_once(
        cuda_mm,
        "    if (src0->type == GGML_TYPE_E8RM13 && dst->ne[2] <= geotier_e8rm13_mmvq_max_n(cc)) {\n"
        "        return false;\n"
        "    }",
        "    if (src0->type == GGML_TYPE_E8RM13 && dst->ne[2] <= geotier_e8rm13_mmvq_max_n(cc)) {\n"
        "        return false;\n"
        "    }\n"
        "    if (src0->type == GGML_TYPE_E8M_CLIFFS && dst->ne[2] <= 128) {\n"
        "        return false;\n"
        "    }",
        guard="src0->type == GGML_TYPE_E8M_CLIFFS && dst->ne[2] <= 128",
    )
    replace_once(
        cuda_mm,
        "        if (src0->type == GGML_TYPE_E8RM13 && ne2 <= geotier_e8rm13_mmvq_max_n(cc)) {\n"
        "            ggml_cuda_mul_mat_vec_e8rm13(ctx, src0, src1, ids, dst);\n"
        "            return false;\n"
        "        }",
        "        if (src0->type == GGML_TYPE_E8RM13 && ne2 <= geotier_e8rm13_mmvq_max_n(cc)) {\n"
        "            ggml_cuda_mul_mat_vec_e8rm13(ctx, src0, src1, ids, dst);\n"
        "            return false;\n"
        "        }\n"
        "        if (src0->type == GGML_TYPE_E8M_CLIFFS && ne2 <= 128) {\n"
        "            ggml_cuda_mul_mat_vec_e8m_cliffs(ctx, src0, src1, ids, dst);\n"
        "            return false;\n"
        "        }",
        guard="ggml_cuda_mul_mat_vec_e8m_cliffs(ctx, src0, src1, ids",
    )

    # 2. ggml/src/ggml-cuda/convert.cu
    cuda_convert = cuda_dir / "convert.cu"
    replace_once(
        cuda_convert,
        '#include "e8rm13.cuh"',
        '#include "e8rm13.cuh"\n#include "e8m_cliffs.cuh"',
        guard='e8m_cliffs.cuh',
    )
    text = cuda_convert.read_text(encoding="utf-8")
    if "GGML_TYPE_E8M_CLIFFS" not in text:
        old_conv = "        case GGML_TYPE_E8RM13:\n            return dequantize_row_e8rm13_cuda;"
        new_conv = old_conv + "\n        case GGML_TYPE_E8M_CLIFFS:\n            return dequantize_row_e8m_cliffs_cuda;"
        cnt = text.count(old_conv)
        if cnt != 3:
            raise RuntimeError(f"Expected 3 E8RM13 cases in {cuda_convert}, got {cnt}")
        cuda_convert.write_text(text.replace(old_conv, new_conv), encoding="utf-8")
        print(f"[ok]   {cuda_convert} (3 replacements)")
    else:
        print(f"[skip] {cuda_convert.name} already contains GGML_TYPE_E8M_CLIFFS")

    # 3. ggml/src/ggml-cuda/getrows.cu
    cuda_getrows = cuda_dir / "getrows.cu"
    replace_once(
        cuda_getrows,
        '#include "e8rm13.cuh"',
        '#include "e8rm13.cuh"\n#include "e8m_cliffs.cuh"',
        guard='e8m_cliffs.cuh',
    )
    replace_once(
        cuda_getrows,
        "        case GGML_TYPE_E8RM13:\n"
        "            get_rows_cuda_e8rm13<dst_t>(src0_d, src1_d, dst_d,\n"
        "                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);\n"
        "            break;",
        "        case GGML_TYPE_E8RM13:\n"
        "            get_rows_cuda_e8rm13<dst_t>(src0_d, src1_d, dst_d,\n"
        "                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);\n"
        "            break;\n"
        "        case GGML_TYPE_E8M_CLIFFS:\n"
        "            get_rows_cuda_e8m_cliffs<dst_t>(src0_d, src1_d, dst_d,\n"
        "                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);\n"
        "            break;",
        guard="GGML_TYPE_E8M_CLIFFS",
    )

    # 4. ggml/src/ggml-cuda/ggml-cuda.cu
    cuda_cu = cuda_dir / "ggml-cuda.cu"
    text = cuda_cu.read_text(encoding="utf-8")
    if "GGML_TYPE_E8M_CLIFFS" not in text:
        old_s = "                    case GGML_TYPE_E8RM13:"
        new_s = "                    case GGML_TYPE_E8RM13:\n                    case GGML_TYPE_E8M_CLIFFS:"
        cnt = text.count(old_s)
        if cnt < 2:
            raise RuntimeError(f"Expected >= 2 E8RM13 cases in {cuda_cu}, got {cnt}")
        cuda_cu.write_text(text.replace(old_s, new_s), encoding="utf-8")
        print(f"[ok]   {cuda_cu} ({cnt} replacements)")
    else:
        print(f"[skip] {cuda_cu.name} already contains GGML_TYPE_E8M_CLIFFS")

    # 5. ggml/src/ggml-cuda/mmvq.cu
    cuda_mmvq = cuda_dir / "mmvq.cu"
    replace_once(
        cuda_mmvq,
        "    if (!ggml_is_quantized(type) || type == GGML_TYPE_E8G2 || type == GGML_TYPE_E8RM13) {",
        "    if (!ggml_is_quantized(type) || type == GGML_TYPE_E8G2 || type == GGML_TYPE_E8RM13 || type == GGML_TYPE_E8M_CLIFFS) {",
        guard="|| type == GGML_TYPE_E8M_CLIFFS",
    )

    # 6. ggml/src/ggml-cuda/fusion.cu
    cuda_fusion = cuda_dir / "fusion.cu"
    replace_once(
        cuda_fusion,
        '#include "e8rm13.cuh"',
        '#include "e8rm13.cuh"\n#include "e8m_cliffs.cuh"',
        guard='e8m_cliffs.cuh',
    )
    replace_once(
        cuda_fusion,
        "            if (ggml_cuda_should_fuse_mul_mat_vec_e8rm13(up, gate)) {\n"
        "                ggml_cuda_mm_fusion_args_host fusion_data{};\n"
        "                fusion_data.gate      = gate->src[0];\n"
        "                fusion_data.glu_op    = ggml_get_glu_op(glu);\n"
        "                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);\n"
        "                fusion_data.glu_alpha = ggml_get_op_params_f32(glu, 2);\n"
        "\n"
        "                ggml_cuda_mul_mat_vec_e8rm13(*cuda_ctx, src0, src1, ids, glu, &fusion_data);\n"
        "                fused_mul_mat_vec = true;\n"
        "                fused_node_count  = 3;\n"
        "                break;\n"
        "            }",
        "            if (ggml_cuda_should_fuse_mul_mat_vec_e8rm13(up, gate)) {\n"
        "                ggml_cuda_mm_fusion_args_host fusion_data{};\n"
        "                fusion_data.gate      = gate->src[0];\n"
        "                fusion_data.glu_op    = ggml_get_glu_op(glu);\n"
        "                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);\n"
        "                fusion_data.glu_alpha = ggml_get_op_params_f32(glu, 2);\n"
        "\n"
        "                ggml_cuda_mul_mat_vec_e8rm13(*cuda_ctx, src0, src1, ids, glu, &fusion_data);\n"
        "                fused_mul_mat_vec = true;\n"
        "                fused_node_count  = 3;\n"
        "                break;\n"
        "            }\n\n"
        "            if (ggml_cuda_should_fuse_mul_mat_vec_e8m_cliffs(up, gate)) {\n"
        "                ggml_cuda_mm_fusion_args_host fusion_data{};\n"
        "                fusion_data.gate      = gate->src[0];\n"
        "                fusion_data.glu_op    = ggml_get_glu_op(glu);\n"
        "                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);\n"
        "                fusion_data.glu_alpha = ggml_get_op_params_f32(glu, 2);\n"
        "\n"
        "                ggml_cuda_mul_mat_vec_e8m_cliffs(*cuda_ctx, src0, src1, ids, glu, &fusion_data);\n"
        "                fused_mul_mat_vec = true;\n"
        "                fused_node_count  = 3;\n"
        "                break;\n"
        "            }",
        guard="ggml_cuda_should_fuse_mul_mat_vec_e8m_cliffs",
    )

    print("SUCCESS: GeoTier v13.3 native CUDA E8M_CLIFFS (1.0625 bpw) kernels & dispatch applied cleanly!")


def apply_ggml_quantize_chunk(repo: Path) -> None:
    ggml_c = repo / "ggml/src/ggml.c"
    if not ggml_c.is_file():
        return
    txt = ggml_c.read_text(encoding="utf-8")
    if "case GGML_TYPE_E8M_CLIFFS: result = quantize_e8m_cliffs" in txt:
        print(f"[skip] {ggml_c.name} already handles GGML_TYPE_E8M_CLIFFS in ggml_quantize_chunk")
        return
    for line in txt.splitlines():
        if "GGML_TYPE_E8RM13" in line and "quantize_e8rm13" in line:
            new_line = (
                line
                + "\n        case GGML_TYPE_E8M_CLIFFS: result = quantize_e8m_cliffs(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;"
            )
            ggml_c.write_text(txt.replace(line, new_line, 1), encoding="utf-8")
            print(f"[ok]   {ggml_c} (ggml_quantize_chunk GGML_TYPE_E8M_CLIFFS)")
            return


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 apply_e8m_cliffs_cuda_v13_3.py /path/to/llama-cpp-e8g2")
        sys.exit(2)
    apply(Path(sys.argv[1]))
    apply_ggml_quantize_chunk(Path(sys.argv[1]))
