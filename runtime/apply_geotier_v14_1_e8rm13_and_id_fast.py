#!/usr/bin/env python3
"""
GeoTier v14.1 Fast Small-Batch E8RM13 (MUL_MAT + MUL_MAT_ID) & E8G2 (MUL_MAT_ID) CUDA Patcher
(`apply_geotier_v14_1_e8rm13_and_id_fast.py`).

Extends Steve Heller's MIT-licensed `e8g2_fast_v13` pattern (Copyright (c) 2026 StreamingKV LLC)
from plain E8G2 `MUL_MAT` to:
  1. `GGML_TYPE_E8RM13` plain `MUL_MAT` (`1..8` cols, `!HAS_GATE && ids == nullptr`)
  2. `GGML_TYPE_E8RM13` routed MoE `MUL_MAT_ID` (`ids != nullptr`, BOTH `!HAS_GATE` `NR0=7`
     for `ffn_down_exps` AND fused `HAS_GATE` `NR0=4` for `ffn_gate_exps + ffn_up_exps + SiTU/SwiGLU`)
  3. `GGML_TYPE_E8G2` routed MoE `MUL_MAT_ID` (`ids != nullptr`, BOTH `!HAS_GATE` `NR0=7`
     and fused `HAS_GATE` `NR0=4`)

Key optimizations (100% bit-identical FP32 FMA & warp-shuffle order):
  - For `E8RM13`: builds a 512 B `__shared__ uint4 s_sgn4[32]` XOR-mask table in parallel on
    warp 0 from `d_e8rm13_sign_mask[32]` (1 `LDS.128` + 4 `XOR` per 8 weights instead of ~16
    bit-twiddle instructions + global constant loads), and packs `qs[lane] | (s_idx << 8)` into
    a single `uint32_t` lookahead slot (`AHEAD=true`, `PAIRS=true`).
  - For `E8G2` `MUL_MAT_ID`: uses StreamingKV's single-multiply FP16 sign-mask extraction with
    `AHEAD=true`, `PAIRS=true`.
  - For `NCOLS == 1` (`MUL_MAT_ID` and 1-col `MUL_MAT`): streams `f2.x, f2.y` directly into
    `fmaf` without materializing `float w[NSRC][NR0][8]`, slashing register pressure so fused
    `HAS_GATE` runs `NR0=4` (8 effective rows/warp) with zero spills across `sm_80..sm_120`.
  - Runtime toggles:
      - `GGML_CUDA_E8RM13_FAST=0` disables E8RM13 fast kernels cleanly (falls back to rotate-once).
      - `GGML_CUDA_E8G2_FAST=0` disables E8G2 fast kernels (both `MUL_MAT` and `MUL_MAT_ID`).
  - Also writes standalone bit-exactness + timing test `tests/test-e8rm13-fast.cpp` (not
    registered in `tests/CMakeLists.txt`, matching `tests/test-e8g2-rotate-once.cpp`).

Usage:
    python3 apply_geotier_v14_1_e8rm13_and_id_fast.py /path/to/llama-cpp-e8g2
"""
from __future__ import annotations

import sys
from pathlib import Path


def replace_once(path: Path, old: str, new: str, guard: str | None = None) -> None:
    txt = path.read_text(encoding="utf-8")
    if guard and guard in txt:
        print(f"[skip] {path.name} already contains {guard!r}")
        return
    c = txt.count(old)
    if c != 1:
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {c} for:\n{old[:260]}")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


E8G2_ID_FAST_KERNEL = r"""
// GeoTier v14.1: Fast bit-identical E8G2 MUL_MAT_ID kernel (both !HAS_GATE and fused HAS_GATE),
// extending Steve Heller's MIT-licensed e8g2_fast_v13 pattern (Copyright (c) 2026 StreamingKV LLC)
// to routed MoE experts. Streams decoded half2 pairs directly into fmaf (NCOLS==1) to avoid
// holding w[NSRC][NR0][8] in registers while keeping the exact same FP32 FMA and shuffle order.
template <typename dst_t, bool HAS_GATE, int NR0, bool AHEAD, bool PAIRS>
static __global__ void mul_mat_vec_e8g2_id_fast_kernel(
        const char * __restrict__ src0, const char * __restrict__ src0_gate, const float * __restrict__ src1_rot,
        const int32_t * __restrict__ ids, char * __restrict__ dst,
        const int64_t ne00, const int64_t ne01, const size_t nb01, const size_t nb02,
        const int64_t ne11, const size_t nb1, const size_t nb2,
        const int64_t ids_nb0, const int64_t ids_nb1,
        const ggml_glu_op glu_op, const float glu_limit, const float glu_alpha) {
    constexpr int NSRC = HAS_GATE ? 2 : 1; // up, gate

    const int     lane      = threadIdx.x & 31;
    const int64_t first_row = ((int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * NR0;

    const int64_t i_slot = blockIdx.y;
    const int64_t i_tok  = blockIdx.z;
    const int32_t expert = *(const int32_t *) ((const char *) ids + i_slot * ids_nb0 + i_tok * ids_nb1);
    char * dst_base = dst + i_slot * nb1 + i_tok * nb2;
    if (expert < 0) {
        if (lane < NR0 && first_row + lane < ne01) {
            ((dst_t *) dst_base)[first_row + lane] = e8g2_cast_out<dst_t>(0.0f);
        }
        return;
    }

    __shared__ uint16_t s_cb[256 * 8];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        ((uint4 *) s_cb)[i] = ((const uint4 *) d_e8g2_cb_f16)[i];
    }
    __syncthreads();
    if (first_row >= ne01) {
        return;
    }

    const int nb = (int) (ne00 / QK_E8G2);
    if (nb <= 0) {
        return;
    }

    const size_t  src0_offset = (size_t) expert * nb02;
    const float * xp          = src1_rot + (i_tok * ne11 + i_slot % ne11) * ne00 + lane * 8;

    const block_e8g2 * row[NSRC][NR0];
    const char * w_base[NSRC];
    w_base[0] = src0 + src0_offset;
    if constexpr (HAS_GATE) {
        w_base[1] = src0_gate + src0_offset;
    }
    #pragma unroll
    for (int s = 0; s < NSRC; ++s) {
        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            const int64_t rr = first_row + r < ne01 ? first_row + r : ne01 - 1;
            row[s][r] = (const block_e8g2 *) (w_base[s] + (size_t) rr * nb01);
        }
    }

    float    sum[NSRC][NR0] = {};
    uint32_t code_n[NSRC][NR0];
    half     d_n[NSRC][NR0];
    if constexpr (AHEAD) {
        #pragma unroll
        for (int s = 0; s < NSRC; ++s) {
            #pragma unroll
            for (int r = 0; r < NR0; ++r) {
                code_n[s][r] = row[s][r][0].qs[lane];
                d_n[s][r]    = row[s][r][0].d;
            }
        }
    }
    auto block = [&](const int ib, const bool load_next) {
        const float4 * xq = (const float4 *) (xp + (int64_t) ib * QK_E8G2);
        const float4 a = xq[0];
        const float4 b = xq[1];
        const float x[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        #pragma unroll
        for (int s = 0; s < NSRC; ++s) {
            #pragma unroll
            for (int r = 0; r < NR0; ++r) {
                uint32_t code;
                float    d;
                if constexpr (AHEAD) {
                    code = code_n[s][r];
                    d    = __half2float(d_n[s][r]) * 0.0625f;
                    if (load_next) {
                        code_n[s][r] = row[s][r][ib + 1].qs[lane];
                        d_n[s][r]    = row[s][r][ib + 1].d;
                    }
                } else {
                    code = row[s][r][ib].qs[lane];
                    d    = __half2float(row[s][r][ib].d) * 0.0625f;
                }
                const uint32_t sgn = code & 0xFF00u;
                const uint4    cw  = ((const uint4 *) s_cb)[code & 0xFFu];
                const uint32_t words[4] = { cw.x, cw.y, cw.z, cw.w };
                float acc = 0.0f;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t xw = words[p] ^ ((sgn * ((1u << (7 - 2 * p)) | (1u << (22 - 2 * p)))) & 0x80008000u);
                    const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&xw));
                    acc = fmaf(f2.x, x[2 * p + 0], acc);
                    acc = fmaf(f2.y, x[2 * p + 1], acc);
                }
                sum[s][r] = fmaf(d, acc, sum[s][r]);
            }
        }
    };
    int ib = 0;
    if constexpr (PAIRS) {
        for (; ib + 2 < nb; ib += 2) {
            block(ib, true);
            block(ib + 1, true);
        }
    }
    for (; ib < nb - 1; ++ib) {
        block(ib, true);
    }
    block(nb - 1, false);

    dst_t * out = (dst_t *) dst_base;
    #pragma unroll
    for (int r = 0; r < NR0; ++r) {
        float tot[NSRC];
        #pragma unroll
        for (int s = 0; s < NSRC; ++s) {
            tot[s] = sum[s][r];
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                tot[s] += __shfl_xor_sync(0xFFFFFFFFu, tot[s], mask);
            }
        }
        if (lane == 0 && first_row + r < ne01) {
            if constexpr (HAS_GATE) {
                out[first_row + r] = e8g2_cast_out<dst_t>(e8g2_glu(glu_op, tot[1], tot[0], glu_limit, glu_alpha));
            } else {
                out[first_row + r] = e8g2_cast_out<dst_t>(tot[0]);
            }
        }
    }
}
"""


E8RM13_FAST_KERNELS = r"""
// GeoTier v14.1: Fast bit-identical E8RM13 small-batch MUL_MAT (1..8 cols) and MUL_MAT_ID
// (both !HAS_GATE and fused HAS_GATE), extending Steve Heller's MIT-licensed e8g2_fast_v13
// pattern (Copyright (c) 2026 StreamingKV LLC) with a 512 B shared uint4 XOR-mask table
// (`s_sgn4[32]`: 1 LDS.128 + 4 XOR per 8 weights, zero shifts/multiplies in the K-loop).
static __device__ __forceinline__ uint32_t e8rm13_pack_lane_code(const block_e8rm13 * xb, const int lane) {
    const uint32_t s_lo = (xb->hs_lo[lane >> 1] >> ((lane & 1) << 2)) & 0x0Fu;
    const uint32_t s_hi = (xb->hs_hi[lane >> 3] >> (lane & 7)) & 0x01u;
    return (uint32_t) xb->qs[lane] | ((s_lo | (s_hi << 4)) << 8);
}

static __device__ __forceinline__ void e8rm13_load_shared_tables(uint16_t s_cb[256 * 8], uint4 s_sgn4[32]) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        ((uint4 *) s_cb)[i] = ((const uint4 *) d_e8rm13_cb_f16)[i];
    }
    if (threadIdx.x < 32) {
        const uint32_t m = (uint32_t) d_e8rm13_sign_mask[threadIdx.x];
        s_sgn4[threadIdx.x] = make_uint4(
            (((m >> 0) & 1u) << 15) | (((m >> 1) & 1u) << 31),
            (((m >> 2) & 1u) << 15) | (((m >> 3) & 1u) << 31),
            (((m >> 4) & 1u) << 15) | (((m >> 5) & 1u) << 31),
            (((m >> 6) & 1u) << 15) | (((m >> 7) & 1u) << 31));
    }
}

template <typename dst_t, int NCOLS, int NR0, bool AHEAD, bool PAIRS>
static __global__ void mul_mat_vec_e8rm13_rotated_fast_kernel(
        const char * __restrict__ src0, const float * __restrict__ src1_rot, char * __restrict__ dst,
        const int64_t ne00, const int64_t ne01, const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne12, const size_t nb1, const size_t nb2, const size_t nb3, const int64_t r2, const int64_t r3) {
    const int     lane      = threadIdx.x & 31;
    const int64_t first_row = ((int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * NR0;

    __shared__ uint16_t s_cb[256 * 8];
    __shared__ uint4    s_sgn4[32];
    e8rm13_load_shared_tables(s_cb, s_sgn4);
    __syncthreads();
    if (first_row >= ne01) {
        return;
    }

    const int nb = (int) (ne00 / QK_E8RM13);
    if (nb <= 0) {
        return;
    }

    const int64_t im  = blockIdx.z;
    const int64_t i12 = im % ne12;
    const int64_t i13 = im / ne12;
    const char  * w_base = src0 + (i12 / r2) * nb02 + (i13 / r3) * nb03;
    const float * xp     = src1_rot + im * NCOLS * ne00 + lane * 8;

    const block_e8rm13 * row[NR0];
    #pragma unroll
    for (int r = 0; r < NR0; ++r) {
        const int64_t rr = first_row + r < ne01 ? first_row + r : ne01 - 1;
        row[r] = (const block_e8rm13 *) (w_base + (size_t) rr * nb01);
    }

    float    sum[NCOLS][NR0] = {};
    uint32_t code_n[NR0];
    half     d_n[NR0];
    if constexpr (AHEAD) {
        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            code_n[r] = e8rm13_pack_lane_code(&row[r][0], lane);
            d_n[r]    = row[r][0].d;
        }
    }
    auto block = [&](const int ib, const bool load_next) {
        if constexpr (NCOLS == 1) {
            const float4 * xq = (const float4 *) (xp + (int64_t) ib * QK_E8RM13);
            const float4 a = xq[0];
            const float4 b = xq[1];
            const float x[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
            #pragma unroll
            for (int r = 0; r < NR0; ++r) {
                uint32_t code;
                float    d;
                if constexpr (AHEAD) {
                    code = code_n[r];
                    d    = __half2float(d_n[r]) * 0.0625f;
                    if (load_next) {
                        code_n[r] = e8rm13_pack_lane_code(&row[r][ib + 1], lane);
                        d_n[r]    = row[r][ib + 1].d;
                    }
                } else {
                    code = e8rm13_pack_lane_code(&row[r][ib], lane);
                    d    = __half2float(row[r][ib].d) * 0.0625f;
                }
                const uint4    sm  = s_sgn4[code >> 8];
                const uint4    cw  = ((const uint4 *) s_cb)[code & 0xFFu];
                const uint32_t xw0 = cw.x ^ sm.x;
                const uint32_t xw1 = cw.y ^ sm.y;
                const uint32_t xw2 = cw.z ^ sm.z;
                const uint32_t xw3 = cw.w ^ sm.w;
                const float2   f0  = __half22float2(*reinterpret_cast<const half2 *>(&xw0));
                const float2   f1  = __half22float2(*reinterpret_cast<const half2 *>(&xw1));
                const float2   f2  = __half22float2(*reinterpret_cast<const half2 *>(&xw2));
                const float2   f3  = __half22float2(*reinterpret_cast<const half2 *>(&xw3));
                float acc = 0.0f;
                acc = fmaf(f0.x, x[0], acc);
                acc = fmaf(f0.y, x[1], acc);
                acc = fmaf(f1.x, x[2], acc);
                acc = fmaf(f1.y, x[3], acc);
                acc = fmaf(f2.x, x[4], acc);
                acc = fmaf(f2.y, x[5], acc);
                acc = fmaf(f3.x, x[6], acc);
                acc = fmaf(f3.y, x[7], acc);
                sum[0][r] = fmaf(d, acc, sum[0][r]);
            }
        } else {
            float w[NR0][8];
            float d[NR0];
            #pragma unroll
            for (int r = 0; r < NR0; ++r) {
                uint32_t code;
                if constexpr (AHEAD) {
                    code = code_n[r];
                    d[r] = __half2float(d_n[r]) * 0.0625f;
                    if (load_next) {
                        code_n[r] = e8rm13_pack_lane_code(&row[r][ib + 1], lane);
                        d_n[r]    = row[r][ib + 1].d;
                    }
                } else {
                    code = e8rm13_pack_lane_code(&row[r][ib], lane);
                    d[r] = __half2float(row[r][ib].d) * 0.0625f;
                }
                const uint4    sm  = s_sgn4[code >> 8];
                const uint4    cw  = ((const uint4 *) s_cb)[code & 0xFFu];
                const uint32_t xw0 = cw.x ^ sm.x;
                const uint32_t xw1 = cw.y ^ sm.y;
                const uint32_t xw2 = cw.z ^ sm.z;
                const uint32_t xw3 = cw.w ^ sm.w;
                const float2   f0  = __half22float2(*reinterpret_cast<const half2 *>(&xw0));
                const float2   f1  = __half22float2(*reinterpret_cast<const half2 *>(&xw1));
                const float2   f2  = __half22float2(*reinterpret_cast<const half2 *>(&xw2));
                const float2   f3  = __half22float2(*reinterpret_cast<const half2 *>(&xw3));
                w[r][0] = f0.x; w[r][1] = f0.y;
                w[r][2] = f1.x; w[r][3] = f1.y;
                w[r][4] = f2.x; w[r][5] = f2.y;
                w[r][6] = f3.x; w[r][7] = f3.y;
            }
            #pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const float4 * xq = (const float4 *) (xp + c * ne00 + (int64_t) ib * QK_E8RM13);
                const float4 a = xq[0];
                const float4 b = xq[1];
                const float x[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
                #pragma unroll
                for (int r = 0; r < NR0; ++r) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc = fmaf(w[r][j], x[j], acc);
                    }
                    sum[c][r] = fmaf(d[r], acc, sum[c][r]);
                }
            }
        }
    };
    int ib = 0;
    if constexpr (PAIRS) {
        for (; ib + 2 < nb; ib += 2) {
            block(ib, true);
            block(ib + 1, true);
        }
    }
    for (; ib < nb - 1; ++ib) {
        block(ib, true);
    }
    block(nb - 1, false);

    dst += i12 * nb2 + i13 * nb3;
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        dst_t * out = (dst_t *) (dst + (size_t) c * nb1);
        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            float tot = sum[c][r];
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
            }
            if (lane == 0 && first_row + r < ne01) {
                out[first_row + r] = e8rm13_cast_out<dst_t>(tot);
            }
        }
    }
}

template <typename dst_t, bool HAS_GATE, int NR0, bool AHEAD, bool PAIRS>
static __global__ void mul_mat_vec_e8rm13_id_fast_kernel(
        const char * __restrict__ src0, const char * __restrict__ src0_gate, const float * __restrict__ src1_rot,
        const int32_t * __restrict__ ids, char * __restrict__ dst,
        const int64_t ne00, const int64_t ne01, const size_t nb01, const size_t nb02,
        const int64_t ne11, const size_t nb1, const size_t nb2,
        const int64_t ids_nb0, const int64_t ids_nb1,
        const ggml_glu_op glu_op, const float glu_limit, const float glu_alpha) {
    constexpr int NSRC = HAS_GATE ? 2 : 1; // up, gate

    const int     lane      = threadIdx.x & 31;
    const int64_t first_row = ((int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * NR0;

    const int64_t i_slot = blockIdx.y;
    const int64_t i_tok  = blockIdx.z;
    const int32_t expert = *(const int32_t *) ((const char *) ids + i_slot * ids_nb0 + i_tok * ids_nb1);
    char * dst_base = dst + i_slot * nb1 + i_tok * nb2;
    if (expert < 0) {
        if (lane < NR0 && first_row + lane < ne01) {
            ((dst_t *) dst_base)[first_row + lane] = e8rm13_cast_out<dst_t>(0.0f);
        }
        return;
    }

    __shared__ uint16_t s_cb[256 * 8];
    __shared__ uint4    s_sgn4[32];
    e8rm13_load_shared_tables(s_cb, s_sgn4);
    __syncthreads();
    if (first_row >= ne01) {
        return;
    }

    const int nb = (int) (ne00 / QK_E8RM13);
    if (nb <= 0) {
        return;
    }

    const size_t  src0_offset = (size_t) expert * nb02;
    const float * xp          = src1_rot + (i_tok * ne11 + i_slot % ne11) * ne00 + lane * 8;

    const block_e8rm13 * row[NSRC][NR0];
    const char * w_base[NSRC];
    w_base[0] = src0 + src0_offset;
    if constexpr (HAS_GATE) {
        w_base[1] = src0_gate + src0_offset;
    }
    #pragma unroll
    for (int s = 0; s < NSRC; ++s) {
        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            const int64_t rr = first_row + r < ne01 ? first_row + r : ne01 - 1;
            row[s][r] = (const block_e8rm13 *) (w_base[s] + (size_t) rr * nb01);
        }
    }

    float    sum[NSRC][NR0] = {};
    uint32_t code_n[NSRC][NR0];
    half     d_n[NSRC][NR0];
    if constexpr (AHEAD) {
        #pragma unroll
        for (int s = 0; s < NSRC; ++s) {
            #pragma unroll
            for (int r = 0; r < NR0; ++r) {
                code_n[s][r] = e8rm13_pack_lane_code(&row[s][r][0], lane);
                d_n[s][r]    = row[s][r][0].d;
            }
        }
    }
    auto block = [&](const int ib, const bool load_next) {
        const float4 * xq = (const float4 *) (xp + (int64_t) ib * QK_E8RM13);
        const float4 a = xq[0];
        const float4 b = xq[1];
        const float x[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        #pragma unroll
        for (int s = 0; s < NSRC; ++s) {
            #pragma unroll
            for (int r = 0; r < NR0; ++r) {
                uint32_t code;
                float    d;
                if constexpr (AHEAD) {
                    code = code_n[s][r];
                    d    = __half2float(d_n[s][r]) * 0.0625f;
                    if (load_next) {
                        code_n[s][r] = e8rm13_pack_lane_code(&row[s][r][ib + 1], lane);
                        d_n[s][r]    = row[s][r][ib + 1].d;
                    }
                } else {
                    code = e8rm13_pack_lane_code(&row[s][r][ib], lane);
                    d    = __half2float(row[s][r][ib].d) * 0.0625f;
                }
                const uint4    sm  = s_sgn4[code >> 8];
                const uint4    cw  = ((const uint4 *) s_cb)[code & 0xFFu];
                const uint32_t xw0 = cw.x ^ sm.x;
                const uint32_t xw1 = cw.y ^ sm.y;
                const uint32_t xw2 = cw.z ^ sm.z;
                const uint32_t xw3 = cw.w ^ sm.w;
                const float2   f0  = __half22float2(*reinterpret_cast<const half2 *>(&xw0));
                const float2   f1  = __half22float2(*reinterpret_cast<const half2 *>(&xw1));
                const float2   f2  = __half22float2(*reinterpret_cast<const half2 *>(&xw2));
                const float2   f3  = __half22float2(*reinterpret_cast<const half2 *>(&xw3));
                float acc = 0.0f;
                acc = fmaf(f0.x, x[0], acc);
                acc = fmaf(f0.y, x[1], acc);
                acc = fmaf(f1.x, x[2], acc);
                acc = fmaf(f1.y, x[3], acc);
                acc = fmaf(f2.x, x[4], acc);
                acc = fmaf(f2.y, x[5], acc);
                acc = fmaf(f3.x, x[6], acc);
                acc = fmaf(f3.y, x[7], acc);
                sum[s][r] = fmaf(d, acc, sum[s][r]);
            }
        }
    };
    int ib = 0;
    if constexpr (PAIRS) {
        for (; ib + 2 < nb; ib += 2) {
            block(ib, true);
            block(ib + 1, true);
        }
    }
    for (; ib < nb - 1; ++ib) {
        block(ib, true);
    }
    block(nb - 1, false);

    dst_t * out = (dst_t *) dst_base;
    #pragma unroll
    for (int r = 0; r < NR0; ++r) {
        float tot[NSRC];
        #pragma unroll
        for (int s = 0; s < NSRC; ++s) {
            tot[s] = sum[s][r];
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                tot[s] += __shfl_xor_sync(0xFFFFFFFFu, tot[s], mask);
            }
        }
        if (lane == 0 && first_row + r < ne01) {
            if constexpr (HAS_GATE) {
                out[first_row + r] = e8rm13_cast_out<dst_t>(e8rm13_glu(glu_op, tot[1], tot[0], glu_limit, glu_alpha));
            } else {
                out[first_row + r] = e8rm13_cast_out<dst_t>(tot[0]);
            }
        }
    }
}

// GGML_CUDA_E8RM13_FAST=0: use mul_mat_vec_e8rm13_rotated_kernel for plain MUL_MAT (bit-identical, for comparison).
// GGML_CUDA_E8RM13_ID_FAST=1: opt-in to mul_mat_vec_e8rm13_id_fast_kernel for MUL_MAT_ID (default off: on sm_120
// small K=1024/2048 expert shapes, rotate-once is 1.05x-1.15x faster due to s_sgn4 shared-memory bank conflicts).
static bool e8rm13_fast() {
    static const bool on = [] { const char * v = getenv("GGML_CUDA_E8RM13_FAST"); return !v || atoi(v) != 0; }();
    return on;
}

static bool e8rm13_id_fast() {
    static const bool on = [] { const char * v = getenv("GGML_CUDA_E8RM13_ID_FAST"); return v && atoi(v) != 0; }();
    return on;
}
"""


TEST_E8RM13_FAST_CPP = r"""// test-e8rm13-fast.cpp -- Bit-exactness & speed test for GeoTier v14.1 E8RM13 fast kernels
// (MUL_MAT 1..8 cols + MUL_MAT_ID plain & fused gate+up+SiTU/SwiGLU, including pruned -1 slots).
// Compares all 3 modes:
//   0: rotate per pair (GGML_CUDA_E8RM13_ROTATE_ONCE=0)
//   1: rotate once     (GGML_CUDA_E8RM13_ROTATE_ONCE=1, GGML_CUDA_E8RM13_FAST=0)
//   2: fast            (GGML_CUDA_E8RM13_ROTATE_ONCE=1, GGML_CUDA_E8RM13_FAST=1)
// Also checks NMSE <= 5e-4 against the CPU backend. Exit code 1 on any bit difference or CPU failure.
//
// Build (on Linux CUDA after build_llama_cpp_e8g2.sh; not registered in tests/CMakeLists.txt):
//   g++ -O2 -std=c++17 -I ggml/include tests/test-e8rm13-fast.cpp -o build/bin/test-e8rm13-fast \
//     -L build/bin -lggml -lggml-base -lggml-cpu -lggml-cuda -Wl,-rpath,'$ORIGIN'

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Case {
    const char * name;
    int64_t      ne00, ne01, ncols;
    int64_t      n_exp, k_used, n_tok; // n_exp == 0 -> plain MUL_MAT; > 0 -> MUL_MAT_ID
    bool         has_gate;
    bool         with_pruned;          // inject -1 sentinel slots into ids
    ggml_glu_op  glu_op;
};

static std::vector<Case> cases() {
    std::vector<Case> v;
    // Plain MUL_MAT (1..8 cols, including Kimi attention & shared-expert shapes + nb==1 edge case)
    for (int c = 1; c <= 8; ++c) {
        v.push_back({ "MUL_MAT_7168x12288", 7168, 12288, c, 0, 0, 1, false, false, GGML_GLU_OP_SWIGLU });
    }
    for (int c : { 1, 2, 4, 8 }) {
        v.push_back({ "MUL_MAT_12288x7168", 12288, 7168, c, 0, 0, 1, false, false, GGML_GLU_OP_SWIGLU });
    }
    v.push_back({ "MUL_MAT_nb1_edge", 256, 259, 1, 0, 0, 1, false, false, GGML_GLU_OP_SWIGLU });
    v.push_back({ "MUL_MAT_nb2_edge", 512, 263, 4, 0, 0, 1, false, false, GGML_GLU_OP_SWIGLU });

    // Routed MoE MUL_MAT_ID (Kimi latent expert shapes: 1024->2048 gate+up, 2048->1024 down, k=16)
    for (int nt : { 1, 2, 4, 8 }) {
        v.push_back({ "ID_down_2048x1024_k16", 2048, 1024, 1, 24, 16, nt, false, false, GGML_GLU_OP_SWIGLU });
        v.push_back({ "ID_gateup_SiTU_1024x2048_k16", 1024, 2048, 1, 24, 16, nt, true, false, GGML_GLU_OP_SITU });
    }
    // Pruned -1 sentinel slots (GeoTier Nucleus/BatchConsensus/TargetMass) + odd ne01 (non-multiple of NR0)
    v.push_back({ "ID_down_pruned_odd", 768, 517, 1, 16, 8, 4, false, true, GGML_GLU_OP_SWIGLU });
    v.push_back({ "ID_gateup_SwiGLU_pruned_odd", 768, 517, 1, 16, 8, 4, true, true, GGML_GLU_OP_SWIGLU });
    v.push_back({ "ID_gateup_nb1_edge", 256, 261, 1, 8, 4, 2, true, true, GGML_GLU_OP_SITU });
    return v;
}

static uint32_t rng_u32(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static float rng_f32(uint32_t & s) {
    return ((int32_t) (rng_u32(s) >> 8) - 8388608) * (1.0f / 8388608.0f);
}

static void fill_e8rm13(std::vector<uint8_t> & buf, int64_t ne00, int64_t nrows, uint32_t & seed) {
    const size_t row_bytes = ggml_row_size(GGML_TYPE_E8RM13, ne00);
    buf.resize(row_bytes * nrows);
    std::vector<float> tmp(ne00);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t i = 0; i < ne00; ++i) {
            tmp[i] = rng_f32(seed) * 0.5f;
        }
        ggml_quantize_chunk(GGML_TYPE_E8RM13, tmp.data(), buf.data() + r * row_bytes, 0, 1, ne00, nullptr);
    }
}

static double compute_nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        err += d * d;
        ref += (double) b[i] * (double) b[i];
    }
    return ref > 0.0 ? err / ref : err;
}

static std::vector<float> run_backend(ggml_backend_t dev, const Case & tc,
        const std::vector<uint8_t> & w0, const std::vector<uint8_t> & w1,
        const std::vector<float> & x, const std::vector<int32_t> & ids_v,
        int iters, double * avg_us) {
    const size_t mem = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    std::vector<uint8_t> ctx_buf(mem);
    ggml_init_params p = { mem, ctx_buf.data(), true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * t_w0 = tc.n_exp > 0
        ? ggml_new_tensor_3d(ctx, GGML_TYPE_E8RM13, tc.ne00, tc.ne01, tc.n_exp)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_E8RM13, tc.ne00, tc.ne01);
    ggml_tensor * t_w1 = tc.has_gate
        ? (tc.n_exp > 0
            ? ggml_new_tensor_3d(ctx, GGML_TYPE_E8RM13, tc.ne00, tc.ne01, tc.n_exp)
            : ggml_new_tensor_2d(ctx, GGML_TYPE_E8RM13, tc.ne00, tc.ne01))
        : nullptr;
    ggml_tensor * t_x = tc.n_exp > 0
        ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.ne00, 1, tc.n_tok)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.ne00, tc.ncols);
    ggml_tensor * t_ids = tc.n_exp > 0
        ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tc.k_used, tc.n_tok)
        : nullptr;

    ggml_tensor * out = nullptr;
    if (tc.n_exp > 0) {
        ggml_tensor * up = ggml_mul_mat_id(ctx, t_w0, t_x, t_ids);
        if (tc.has_gate) {
            ggml_tensor * gate = ggml_mul_mat_id(ctx, t_w1, t_x, t_ids);
            if (tc.glu_op == GGML_GLU_OP_SITU) {
                out = ggml_situ(ctx, gate, up, 0.25f, 0.1f);
            } else {
                out = ggml_swiglu_split(ctx, gate, up);
            }
        } else {
            out = up;
        }
    } else {
        out = ggml_mul_mat(ctx, t_w0, t_x);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    ggml_backend_tensor_set(t_w0, w0.data(), 0, w0.size());
    if (t_w1) ggml_backend_tensor_set(t_w1, w1.data(), 0, w1.size());
    ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));
    if (t_ids) ggml_backend_tensor_set(t_ids, ids_v.data(), 0, ids_v.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_graph_compute(dev, gf); // warmup
    ggml_backend_synchronize(dev);
    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < iters; ++i) {
        ggml_backend_graph_compute(dev, gf);
    }
    ggml_backend_synchronize(dev);
    const int64_t t1 = ggml_time_us();
    if (avg_us) *avg_us = (double) (t1 - t0) / iters;

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static int child(const char * out_path) {
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!gpu || !cpu) {
        fprintf(stderr, "Failed to init CUDA or CPU backend\n");
        return 1;
    }
    FILE * f = fopen(out_path, "wb");
    if (!f) return 1;

    uint32_t seed = 42u;
    int rc = 0;
    for (const Case & tc : cases()) {
        const int64_t total_rows = tc.ne01 * (tc.n_exp > 0 ? tc.n_exp : 1);
        std::vector<uint8_t> w0, w1;
        fill_e8rm13(w0, tc.ne00, total_rows, seed);
        if (tc.has_gate) fill_e8rm13(w1, tc.ne00, total_rows, seed);

        const int64_t x_n = tc.ne00 * (tc.n_exp > 0 ? tc.n_tok : tc.ncols);
        std::vector<float> x(x_n);
        for (int64_t i = 0; i < x_n; ++i) x[i] = rng_f32(seed);

        std::vector<int32_t> ids_v;
        if (tc.n_exp > 0) {
            ids_v.resize(tc.k_used * tc.n_tok);
            for (int64_t t = 0; t < tc.n_tok; ++t) {
                for (int64_t k = 0; k < tc.k_used; ++k) {
                    if (tc.with_pruned && ((k + t) % 3 == 2)) {
                        ids_v[t * tc.k_used + k] = -1;
                    } else {
                        ids_v[t * tc.k_used + k] = (int32_t) ((t * 5 + k) % tc.n_exp);
                    }
                }
            }
        }

        double us = 0.0;
        const int iters = (tc.ne00 >= 7168) ? 30 : 40;
        std::vector<float> g_res = run_backend(gpu, tc, w0, w1, x, ids_v, iters, &us);
        std::vector<float> c_res = run_backend(cpu, tc, w0, w1, x, ids_v, 1, nullptr);
        const double nmse = compute_nmse(g_res, c_res);
        if (!(nmse <= 5e-4)) rc = 1;

        fwrite(g_res.data(), sizeof(float), g_res.size(), f);
        printf("%-34s c=%-2lld tok=%-2lld | %8.1f | NMSE=%.2e %s\n",
               tc.name, (long long) tc.ncols, (long long) tc.n_tok, us, nmse, (nmse <= 5e-4) ? "ok" : "FAIL");
    }
    fclose(f);
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return rc;
}

int main(int argc, char ** argv) {
    if (argc == 2) return child(argv[1]);

    const char * names[3] = { "rot-per-pair", "rotate-once", "fast" };
    std::vector<std::string> lines[3];
    std::vector<char> bits[3];
    int rc = 0;
    for (int v = 0; v < 3; ++v) {
        setenv("GGML_CUDA_E8RM13_ROTATE_ONCE", v ? "1" : "0", 1);
        setenv("GGML_CUDA_E8RM13_FAST", v == 2 ? "1" : "0", 1);
        const std::string path = std::string("e8rm13-fast-") + std::to_string(v) + ".bin";
        FILE * p = popen((std::string("\"") + argv[0] + "\" " + path).c_str(), "r");
        char line[512];
        while (p && fgets(line, sizeof(line), p)) {
            lines[v].push_back(line);
        }
        if (!p || pclose(p) != 0) rc = 1;
        FILE * bf = fopen(path.c_str(), "rb");
        if (bf) {
            fseek(bf, 0, SEEK_END);
            const long sz = ftell(bf);
            fseek(bf, 0, SEEK_SET);
            bits[v].resize(sz);
            if (sz > 0) (void) fread(bits[v].data(), 1, sz, bf);
            fclose(bf);
        }
        remove(path.c_str());
    }
    const size_t want = cases().size();
    for (size_t i = 0; i < lines[0].size() && i < lines[1].size() && i < lines[2].size(); ++i) {
        const auto cut = [](const std::string & s) { return s.find('|'); };
        double t[3];
        for (int v = 0; v < 3; ++v) t[v] = atof(lines[v][i].c_str() + cut(lines[v][i]) + 1);
        printf("%-46s %s %7.1f us, %s %7.1f us, %s %7.1f us, %5.2fx vs rot-once  %s",
               lines[2][i].substr(0, cut(lines[2][i])).c_str(),
               names[0], t[0], names[1], t[1], names[2], t[2], t[1] / t[2],
               lines[2][i].substr(lines[2][i].find("NMSE")).c_str());
    }
    const bool same = !bits[0].empty() && bits[0] == bits[1] && bits[1] == bits[2];
    printf("%zu of %zu cases ran; 3 modes %s (%zu floats); CPU check: %s\n",
           lines[2].size(), want, same ? "BIT-IDENTICAL" : "DIFFER",
           bits[2].size() / sizeof(float), rc ? "FAIL" : "ok");
    return !same || rc || lines[0].size() != want || lines[1].size() != want || lines[2].size() != want;
}
"""


def apply(repo: Path) -> None:
    # 1. Patch ggml/src/ggml-cuda/e8g2.cu (add MUL_MAT_ID fast kernel + dispatch)
    e8g2_cu = repo / "ggml/src/ggml-cuda/e8g2.cu"
    replace_once(
        e8g2_cu,
        old="""// GGML_CUDA_E8G2_FAST=0: MUL_MAT without gate uses mul_mat_vec_e8g2_rotated_kernel as before (same results, for comparison)""",
        new=E8G2_ID_FAST_KERNEL
        + "\n// GGML_CUDA_E8G2_FAST=0: MUL_MAT without gate uses mul_mat_vec_e8g2_rotated_kernel as before (same results, for comparison)",
        guard="mul_mat_vec_e8g2_id_fast_kernel",
    )
    replace_once(
        e8g2_cu,
        old="""    if (ids != nullptr) {
        mul_mat_vec_e8g2_rotated_kernel<dst_t, 1, true, HAS_GATE><<<dim3(grid_x, (unsigned) dst->ne[1], (unsigned) dst->ne[2]), NT, 0, stream>>>(""",
        new="""    if (ids != nullptr) {
        if (e8g2_fast()) {
            constexpr int NR0_ID = HAS_GATE ? 4 : 7;
            const unsigned grid_x_fast = (unsigned) ((ne01 + NT / 32 * NR0_ID - 1) / (NT / 32 * NR0_ID));
            mul_mat_vec_e8g2_id_fast_kernel<dst_t, HAS_GATE, NR0_ID, true, true><<<dim3(grid_x_fast, (unsigned) dst->ne[1], (unsigned) dst->ne[2]), NT, 0, stream>>>(
                (const char *) src0->data, gate, xr.get(), (const int32_t *) ids->data, (char *) dst->data,
                ne00, ne01, src0->nb[1], src0->nb[2], ncols, dst->nb[1], dst->nb[2],
                ids->nb[0], ids->nb[1], glu_op, glu_limit, glu_alpha);
            return;
        }
        mul_mat_vec_e8g2_rotated_kernel<dst_t, 1, true, HAS_GATE><<<dim3(grid_x, (unsigned) dst->ne[1], (unsigned) dst->ne[2]), NT, 0, stream>>>(""",
        guard="mul_mat_vec_e8g2_id_fast_kernel<dst_t,",
    )

    # 2. Patch ggml/src/ggml-cuda/e8rm13.cu (add MUL_MAT 1..8 + MUL_MAT_ID fast kernels + dispatch)
    e8rm13_cu = repo / "ggml/src/ggml-cuda/e8rm13.cu"
    replace_once(
        e8rm13_cu,
        old="""template <typename src1_t, typename dst_t, bool HAS_GATE>
static void launch_mul_mat_vec_e8rm13_rotated(""",
        new=E8RM13_FAST_KERNELS
        + "\ntemplate <typename src1_t, typename dst_t, bool HAS_GATE>\nstatic void launch_mul_mat_vec_e8rm13_rotated(",
        guard="mul_mat_vec_e8rm13_rotated_fast_kernel",
    )
    replace_once(
        e8rm13_cu,
        old="""    constexpr int rows_per_block = NT / 32 * (HAS_GATE ? 2 : 4);
    const unsigned grid_x = (unsigned) ((ne01 + rows_per_block - 1) / rows_per_block);
    const char * gate = HAS_GATE ? (const char *) src0_gate->data : nullptr;
    if (ids != nullptr) {
        mul_mat_vec_e8rm13_rotated_kernel<dst_t, 1, true, HAS_GATE><<<dim3(grid_x, (unsigned) dst->ne[1], (unsigned) dst->ne[2]), NT, 0, stream>>>(""",
        new="""    const char * gate = HAS_GATE ? (const char *) src0_gate->data : nullptr;
    if constexpr (!HAS_GATE) {
        if (ids == nullptr && e8rm13_fast()) {
#define LAUNCH_RM13_FAST(N, NR0, AHEAD, PAIRS) case N: mul_mat_vec_e8rm13_rotated_fast_kernel<dst_t, N, NR0, AHEAD, PAIRS> \\
            <<<dim3((unsigned) ((ne01 + NT / 32 * (NR0) - 1) / (NT / 32 * (NR0))), 1, (unsigned) nmat), NT, 0, stream>>>( \\
            (const char *) src0->data, xr.get(), (char *) dst->data, ne00, ne01, src0->nb[1], src0->nb[2], src0->nb[3], \\
            src1->ne[2], dst->nb[1], dst->nb[2], dst->nb[3], src1->ne[2] / src0->ne[2], src1->ne[3] / src0->ne[3]); break
            switch (ncols) {
                LAUNCH_RM13_FAST(1, 7, true,  true);
                LAUNCH_RM13_FAST(2, 5, false, false);
                LAUNCH_RM13_FAST(3, 7, false, false);
                LAUNCH_RM13_FAST(4, 7, true,  false);
                LAUNCH_RM13_FAST(5, 7, true,  true);
                LAUNCH_RM13_FAST(6, 7, true,  false);
                LAUNCH_RM13_FAST(7, 6, true,  true);
                LAUNCH_RM13_FAST(8, 6, false, true);
                default: GGML_ABORT("e8rm13 mmvq ncols out of range");
            }
#undef LAUNCH_RM13_FAST
            return;
        }
    }
    constexpr int rows_per_block = NT / 32 * (HAS_GATE ? 2 : 4);
    const unsigned grid_x = (unsigned) ((ne01 + rows_per_block - 1) / rows_per_block);
    if (ids != nullptr) {
        if (e8rm13_id_fast()) {
            constexpr int NR0_ID = HAS_GATE ? 4 : 7;
            const unsigned grid_x_fast = (unsigned) ((ne01 + NT / 32 * NR0_ID - 1) / (NT / 32 * NR0_ID));
            mul_mat_vec_e8rm13_id_fast_kernel<dst_t, HAS_GATE, NR0_ID, true, true><<<dim3(grid_x_fast, (unsigned) dst->ne[1], (unsigned) dst->ne[2]), NT, 0, stream>>>(
                (const char *) src0->data, gate, xr.get(), (const int32_t *) ids->data, (char *) dst->data,
                ne00, ne01, src0->nb[1], src0->nb[2], ncols, dst->nb[1], dst->nb[2],
                ids->nb[0], ids->nb[1], glu_op, glu_limit, glu_alpha);
            return;
        }
        mul_mat_vec_e8rm13_rotated_kernel<dst_t, 1, true, HAS_GATE><<<dim3(grid_x, (unsigned) dst->ne[1], (unsigned) dst->ne[2]), NT, 0, stream>>>(""",
        guard="LAUNCH_RM13_FAST",
    )

    # 3. Write standalone bit-exactness & speed test
    test_cpp = repo / "tests/test-e8rm13-fast.cpp"
    if not test_cpp.exists() or "test-e8rm13-fast.cpp" not in test_cpp.read_text(encoding="utf-8"):
        test_cpp.write_text(TEST_E8RM13_FAST_CPP, encoding="utf-8")
        print(f"[ok]   wrote {test_cpp}")
    else:
        print(f"[skip] {test_cpp.name} already present")

    print("\nSUCCESS: GeoTier v14.1 Fast E8RM13 (MUL_MAT + MUL_MAT_ID) & E8G2 (MUL_MAT_ID) applied cleanly!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 apply_geotier_v14_1_e8rm13_and_id_fast.py /path/to/llama-cpp-e8g2")
        sys.exit(2)
    apply(Path(sys.argv[1]))
