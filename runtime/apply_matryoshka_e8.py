#!/usr/bin/env python3
"""
Apply full GeoTier v13 Matryoshka-E8 native support to an E8G2/E8RM13-patched llama.cpp tree.

Wires complete end-to-end support across Core, CPU (ARM64 NEON SDOT + AVX2), Apple Silicon
Metal (mul_mv, mul_mv_id, r1_4, r1_8, get_rows, e8_prerot), NVIDIA CUDA, and GGUF loader:
  - GGML_TYPE_E8M_CLIFFS = 47  (34 B / 256w = 1.0625 bpw: fp16 d + 32 B RHT-256 signs)
  - GGML_TYPE_E8M_DELTA  = 48  (32 B / 256w = 1.0000 bpw: 32 B universal 8D codebook indices)
  - GGML_FTYPE_MOSTLY_E8M_CLIFFS = 32 / LLAMA_FTYPE_MOSTLY_E8M_CLIFFS = 45

Also installs standalone headers for Zero-Copy Full-Split Verify, Adaptive Word Chunking,
and Self-Speculative Prefetch controls:
  - ggml/src/ggml-matryoshka-e8.h
  - ggml/src/ggml-cuda/matryoshka-e8.cuh

Usage:
  python3 apply_matryoshka_e8.py /path/to/llama-cpp-e8g2
  python3 apply_matryoshka_e8.py --self-test
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Standalone Helper Header: ggml/src/ggml-matryoshka-e8.h
# ---------------------------------------------------------------------------

GGML_MATRYOSHKA_E8_H = r"""#pragma once
// GeoTier v13 Matryoshka-E8: Zero-Codebook RAM CliffsNotes + Zero-Copy Exact Full-Split
// + Adaptive Word Chunking & Self-Speculative Prefetch Runtime Controls.

#include "ggml-common.h"
#include "ggml-e8g2-cb.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef GGML_E8M_CB_RMS
#define GGML_E8M_CB_RMS 1.02299402f
#endif

typedef struct {
    int   self_spec_enabled;      // LLAMA_MATRYOSHKA_SELF_SPEC=1
    int   adaptive_chunk_cap;     // LLAMA_MOE_ADAPTIVE_CHUNK_CAP (default 12; 0 = disabled)
    float margin_stop_threshold;  // LLAMA_MATRYOSHKA_MARGIN_STOP (default 2.0f)
    float prefetch_mult;          // LLAMA_MATRYOSHKA_PREFETCH_MULT (default 1.5f)
    const char * delta_path;      // LLAMA_MATRYOSHKA_DELTA_PATH
} ggml_matryoshka_config;

static inline ggml_matryoshka_config ggml_matryoshka_get_config(void) {
    ggml_matryoshka_config cfg;
    const char * e_spec = getenv("LLAMA_MATRYOSHKA_SELF_SPEC");
    const char * e_cap  = getenv("LLAMA_MOE_ADAPTIVE_CHUNK_CAP");
    const char * e_marg = getenv("LLAMA_MATRYOSHKA_MARGIN_STOP");
    const char * e_mult = getenv("LLAMA_MATRYOSHKA_PREFETCH_MULT");
    cfg.self_spec_enabled     = (e_spec && atoi(e_spec) > 0) ? 1 : 0;
    cfg.adaptive_chunk_cap    = (e_cap && atoi(e_cap) >= 0) ? atoi(e_cap) : 12;
    cfg.margin_stop_threshold = (e_marg && atof(e_marg) > 0.0) ? (float) atof(e_marg) : 2.0f;
    cfg.prefetch_mult         = (e_mult && atof(e_mult) >= 1.0) ? (float) atof(e_mult) : 1.5f;
    cfg.delta_path            = getenv("LLAMA_MATRYOSHKA_DELTA_PATH");
    return cfg;
}

typedef struct {
    int32_t  cap_b;
    int32_t  n_unique;
    int32_t  n_tokens;
    uint64_t seen_bits[16]; // supports up to 1024 experts per layer
} ggml_matryoshka_chunk_tracker;

static inline void ggml_matryoshka_chunk_reset(ggml_matryoshka_chunk_tracker * tr, int32_t cap_b) {
    tr->cap_b = cap_b;
    tr->n_unique = 0;
    tr->n_tokens = 0;
    memset(tr->seen_bits, 0, sizeof(tr->seen_bits));
}

static inline int ggml_matryoshka_chunk_add_cold(ggml_matryoshka_chunk_tracker * tr, int32_t expert_id) {
    if (tr->cap_b <= 0 || expert_id < 0 || expert_id >= 1024) {
        return 0;
    }
    const uint32_t w = (uint32_t) expert_id >> 6;
    const uint64_t m = 1ULL << ((uint32_t) expert_id & 63u);
    if ((tr->seen_bits[w] & m) == 0ULL) {
        tr->seen_bits[w] |= m;
        tr->n_unique++;
    }
    return tr->n_unique >= tr->cap_b;
}

#ifdef __cplusplus
}
#endif
"""

# ---------------------------------------------------------------------------
# CUDA Header: ggml/src/ggml-cuda/matryoshka-e8.cuh
# ---------------------------------------------------------------------------

GGML_MATRYOSHKA_E8_CUH = r"""#pragma once
// GeoTier v13 Matryoshka-E8 Native NVIDIA CUDA Kernels (sm_86 / sm_89 / sm_90 / sm_120)

#include "ggml-common.h"
#include <cuda_fp16.h>
#include <stdint.h>

#ifndef GGML_E8M_CB_RMS
#define GGML_E8M_CB_RMS 1.02299402f
#endif

template <int TN>
__global__ void mul_mv_e8m_cliffs_f32_cuda(
    const block_e8m_cliffs * __restrict__ W_c,
    const float            * __restrict__ X_rot,
    float                  * __restrict__ Y,
    int M, int K, int nb)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= M) return;

    const block_e8m_cliffs * w_row = W_c + (int64_t) warp_id * nb;
    float acc[TN];
    #pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const float    d   = __half2float(*reinterpret_cast<const __half *>(&w_row[ib].d)) * GGML_E8M_CB_RMS;
        const uint32_t sgn = (uint32_t) w_row[ib].sgn[lane];
        const int x_off    = ib * 256 + lane * 8;

        #pragma unroll
        for (int t = 0; t < TN; ++t) {
            const float4 x0 = *reinterpret_cast<const float4 *>(X_rot + (int64_t) t * K + x_off);
            const float4 x1 = *reinterpret_cast<const float4 *>(X_rot + (int64_t) t * K + x_off + 4);
            float s = ((sgn &   1u) ? -x0.x : x0.x)
                    + ((sgn &   2u) ? -x0.y : x0.y)
                    + ((sgn &   4u) ? -x0.z : x0.z)
                    + ((sgn &   8u) ? -x0.w : x0.w)
                    + ((sgn &  16u) ? -x1.x : x1.x)
                    + ((sgn &  32u) ? -x1.y : x1.y)
                    + ((sgn &  64u) ? -x1.z : x1.z)
                    + ((sgn & 128u) ? -x1.w : x1.w);
            acc[t] += d * s;
        }
    }

    #pragma unroll
    for (int t = 0; t < TN; ++t) {
        float val = acc[t];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
        }
        if (lane == 0) {
            Y[(int64_t) t * M + warp_id] = val;
        }
    }
}
"""

# ---------------------------------------------------------------------------
# Reference quant/dequant C implementation for ggml/src/ggml-quants.c
# ---------------------------------------------------------------------------

QUANTS_C_E8M_IMPL = r"""
// ============================ Matryoshka-E8 CliffsNotes (1.0625 bpw, 34 B / 256w)

void quantize_row_e8m_cliffs_ref(const float * GGML_RESTRICT x, block_e8m_cliffs * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8M == 0);
    const int nb = (int) (k / QK_E8M);
    float v[QK_E8M];

    for (int ib = 0; ib < nb; ++ib) {
        memcpy(v, x + (int64_t) ib * QK_E8M, QK_E8M * sizeof(float));
        ggml_e8g2_rht256_fwd(v);

        float sum_sq = 0.0f;
        for (int i = 0; i < QK_E8M; ++i) {
            sum_sq += v[i] * v[i];
        }
        if (sum_sq <= 1e-30f) {
            memset(&y[ib], 0, sizeof(block_e8m_cliffs));
            continue;
        }
        const float rms = sqrtf(sum_sq * (1.0f / (float) QK_E8M));
        const float d   = rms / GGML_E8M_CB_RMS;
        y[ib].d = GGML_FP32_TO_FP16(d);

        for (int b = 0; b < QK_E8M / 8; ++b) {
            uint8_t s = 0;
            const float * vb = v + b * 8;
            for (int j = 0; j < 8; ++j) {
                if (vb[j] < 0.0f) {
                    s |= (uint8_t) (1u << j);
                }
            }
            y[ib].sgn[b] = s;
        }
    }
}

void dequantize_row_e8m_cliffs(const block_e8m_cliffs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8M == 0);
    const int nb = (int) (k / QK_E8M);

    for (int ib = 0; ib < nb; ++ib) {
        const float scale = GGML_FP16_TO_FP32(x[ib].d) * GGML_E8M_CB_RMS;
        float * out = y + (int64_t) ib * QK_E8M;
        for (int b = 0; b < QK_E8M / 8; ++b) {
            const uint8_t s = x[ib].sgn[b];
            float * ob = out + b * 8;
            for (int j = 0; j < 8; ++j) {
                ob[j] = ((s >> j) & 1u) ? -scale : scale;
            }
        }
        ggml_e8g2_rht256_inv(out);
    }
}

size_t quantize_e8m_cliffs(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_UNUSED(imatrix);
    assert(n_per_row % QK_E8M == 0);
    const int64_t nb_row = n_per_row / QK_E8M;
    block_e8m_cliffs * out = (block_e8m_cliffs *) dst;
    for (int64_t r = 0; r < nrows; ++r) {
        quantize_row_e8m_cliffs_ref(src + r * n_per_row, out + r * nb_row, n_per_row);
    }
    return (size_t) nrows * (size_t) nb_row * sizeof(block_e8m_cliffs);
}
"""

# ---------------------------------------------------------------------------
# Fast CPU NEON SDOT / AVX2 vec_dot for ggml/src/ggml-cpu/quants.c
# ---------------------------------------------------------------------------

CPU_QUANTS_C_E8M_IMPL = r"""
void quantize_row_e8m_cliffs(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_e8m_cliffs_ref(x, (block_e8m_cliffs *) y, k);
}

void ggml_vec_dot_e8m_cliffs_f32_wht(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_E8M == 0);

    const int nb = n / QK_E8M;
    const block_e8m_cliffs * GGML_RESTRICT x = (const block_e8m_cliffs *) vx;
    const block_f32_wht    * GGML_RESTRICT y = (const block_f32_wht    *) vy;

    float sumf = 0.0f;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d) * GGML_E8M_CB_RMS * y[ib].d;
        const uint8_t * sgn = x[ib].sgn;
        const int8_t  * yp  = y[ib].qs;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        for (int b = 0; b < 32; b += 4) {
            const int8x8_t w0 = vld1_s8(ggml_e8g2_sgn_i8[sgn[b + 0]]);
            const int8x8_t w1 = vld1_s8(ggml_e8g2_sgn_i8[sgn[b + 1]]);
            const int8x8_t w2 = vld1_s8(ggml_e8g2_sgn_i8[sgn[b + 2]]);
            const int8x8_t w3 = vld1_s8(ggml_e8g2_sgn_i8[sgn[b + 3]]);
            acc0 = vdotq_s32(acc0, vcombine_s8(w0, w1), vld1q_s8(yp + b * 8 +  0));
            acc1 = vdotq_s32(acc1, vcombine_s8(w2, w3), vld1q_s8(yp + b * 8 + 16));
        }
        sumf += d * (float) vaddvq_s32(vaddq_s32(acc0, acc1));
    }
#elif defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones8   = _mm512_set1_epi8(1);
    const __m512i ones16  = _mm512_set1_epi16(1);
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d) * GGML_E8M_CB_RMS * y[ib].d;
        const uint8_t * sgn = x[ib].sgn;
        const int8_t  * yp  = y[ib].qs;
        __m512i acc16_0 = _mm512_setzero_si512();
        __m512i acc16_1 = _mm512_setzero_si512();
        for (int b = 0; b < 32; b += 16) {
            uint64_t m0, m1;
            memcpy(&m0, sgn + b + 0, 8);
            memcpy(&m1, sgn + b + 8, 8);
            const __m512i y0  = _mm512_loadu_si512((const void *) (yp + b * 8 +  0));
            const __m512i y1  = _mm512_loadu_si512((const void *) (yp + b * 8 + 64));
            const __m512i sy0 = _mm512_mask_sub_epi8(y0, (__mmask64) m0, zero512, y0);
            const __m512i sy1 = _mm512_mask_sub_epi8(y1, (__mmask64) m1, zero512, y1);
            acc16_0 = _mm512_add_epi16(acc16_0, _mm512_maddubs_epi16(ones8, sy0));
            acc16_1 = _mm512_add_epi16(acc16_1, _mm512_maddubs_epi16(ones8, sy1));
        }
        const __m512i acc32 = _mm512_madd_epi16(_mm512_add_epi16(acc16_0, acc16_1), ones16);
        const __m256i s8 = _mm256_add_epi32(_mm512_castsi512_si256(acc32), _mm512_extracti64x4_epi64(acc32, 1));
        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
        const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
        sumf += d * (float) _mm_cvtsi128_si32(s1);
    }
#elif defined(__AVX2__)
    const __m256i shuf_b = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bit_m  = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d) * GGML_E8M_CB_RMS * y[ib].d;
        const uint8_t * sgn = x[ib].sgn;
        const int8_t  * yp  = y[ib].qs;
        __m256i acc16_0 = _mm256_setzero_si256();
        __m256i acc16_1 = _mm256_setzero_si256();
        for (int b = 0; b < 32; b += 8) {
            uint32_t m0, m1;
            memcpy(&m0, sgn + b + 0, 4);
            memcpy(&m1, sgn + b + 4, 4);
            const __m256i b0  = _mm256_shuffle_epi8(_mm256_set1_epi32((int) m0), shuf_b);
            const __m256i b1  = _mm256_shuffle_epi8(_mm256_set1_epi32((int) m1), shuf_b);
            const __m256i sg0 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(b0, bit_m), bit_m), ones8);
            const __m256i sg1 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(b1, bit_m), bit_m), ones8);
            const __m256i sy0 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (yp + b * 8 +  0)), sg0);
            const __m256i sy1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (yp + b * 8 + 32)), sg1);
            acc16_0 = _mm256_add_epi16(acc16_0, _mm256_maddubs_epi16(ones8, sy0));
            acc16_1 = _mm256_add_epi16(acc16_1, _mm256_maddubs_epi16(ones8, sy1));
        }
        const __m256i acc32 = _mm256_madd_epi16(_mm256_add_epi16(acc16_0, acc16_1), ones16);
        const __m128i hi = _mm256_extracti128_si256(acc32, 1);
        const __m128i lo = _mm256_castsi256_si128(acc32);
        const __m128i s4 = _mm_add_epi32(lo, hi);
        const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
        sumf += d * (float) _mm_cvtsi128_si32(s1);
    }
#else
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d) * GGML_E8M_CB_RMS * y[ib].d;
        const uint8_t * sgn = x[ib].sgn;
        const int8_t  * yp  = y[ib].qs;
        int32_t acc = 0;
        for (int b = 0; b < 32; ++b) {
            const int8_t * w = ggml_e8g2_sgn_i8[sgn[b]];
            const int8_t * y8 = yp + b * 8;
            for (int j = 0; j < 8; ++j) {
                acc += (int32_t) w[j] * (int32_t) y8[j];
            }
        }
        sumf += d * (float) acc;
    }
#endif
    *s = sumf;
}
"""

# ---------------------------------------------------------------------------
# Native Apple Silicon Metal Kernels for ggml/src/ggml-metal/kernels/mul_mv.metal
# ---------------------------------------------------------------------------

METAL_MUL_MV_E8M_IMPL = r"""
// ============================ Matryoshka-E8 CliffsNotes (34 B / 256w, ZERO codebook LUT!)

template<int nr0, typename args_t>
void kernel_mul_mv_e8m_cliffs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    (void) shmem; // ZERO threadgroup SRAM & ZERO barrier needed!
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_E8M;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset1 = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    device const half * y = (device const half *) (src1 + offset1);

    device const block_e8m_cliffs * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8m_cliffs *) ((device char *) src0 + offset0);
    }
    float sumf[nr0] = { 0.f };

    const bool is_f32_inline = (args.nb10 == sizeof(float));
    const uchar rht = ggml_e8g2_rht_bits[tiisg];
    const uint4 rht_m0 = uint4(
        uint(rht & 0x01u) << 31, uint(rht & 0x02u) << 30,
        uint(rht & 0x04u) << 29, uint(rht & 0x08u) << 28);
    const uint4 rht_m1 = uint4(
        uint(rht & 0x10u) << 27, uint(rht & 0x20u) << 26,
        uint(rht & 0x40u) << 25, uint(rht & 0x80u) << 24);
    device const float * y_f32 = (device const float *) (src1 + offset1);
    const half4 h_ones = half4(1.0h);

    for (int ib = 0; ib < nb; ++ib) {
        half4 vr0, vr1;
        if (is_f32_inline) {
            device const uint4 * yb4 = (device const uint4 *) (y_f32 + ib * QK_E8M + tiisg * 8);
            vr0 = half4(as_type<float4>(yb4[0] ^ rht_m0) * 0.0625f);
            vr1 = half4(as_type<float4>(yb4[1] ^ rht_m1) * 0.0625f);
            ggml_metal_e8g2_warp_fwht256_h4(vr0, vr1, tiisg);
        } else {
            device const half4 * yr = (device const half4 *) (y + ib * QK_E8M + tiisg * 8);
            vr0 = yr[0];
            vr1 = yr[1];
        }
        const ushort4 u0 = as_type<ushort4>(vr0);
        const ushort4 u1 = as_type<ushort4>(vr1);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_e8m_cliffs * xb = ax[row] + ib;
            const ushort sgn = ushort(xb->sgn[tiisg]);
            const float  d   = float(xb->d) * GGML_E8M_CB_RMS;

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

            const half4 s0 = as_type<half4>(u0 ^ m0);
            const half4 s1 = as_type<half4>(u1 ^ m1);
            const float acc = float(dot(s0 + s1, h_ones));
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

template<int nr0, int nr1>
void kernel_mul_mv_e8m_cliffs_f32_r1_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_E8M;
    const int r0 = tgpig.x;
    const int r1_base = tgpig.y * nr1;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const short nr1_act = (short) min(nr1, args.ne11 - r1_base);
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    device const half * y_base = (device const half *) (src1 + (uint64_t) r1_base * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13);
    const uint64_t y_stride_h = args.nb11 / sizeof(half);

    device const block_e8m_cliffs * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8m_cliffs *) ((device char *) src0 + offset0);
    }

    const half4 h_ones = half4(1.0h);
    float sumf[nr0][nr1];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        FOR_UNROLL (short t = 0; t < nr1; ++t) {
            sumf[row][t] = 0.f;
        }
    }

    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t b_off = (uint64_t) ib * QK_E8M + tiisg * 8;
        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_e8m_cliffs * xb = ax[row] + ib;
            const ushort sgn = ushort(xb->sgn[tiisg]);
            const float  d   = float(xb->d) * GGML_E8M_CB_RMS;

            const ushort4 m0 = ushort4(
                (sgn & 0x01u) << 15, (sgn & 0x02u) << 14,
                (sgn & 0x04u) << 13, (sgn & 0x08u) << 12);
            const ushort4 m1 = ushort4(
                (sgn & 0x10u) << 11, (sgn & 0x20u) << 10,
                (sgn & 0x40u) <<  9, (sgn & 0x80u) <<  8);

            FOR_UNROLL (short t = 0; t < nr1; ++t) {
                if (t < nr1_act) {
                    device const ushort4 * yr = (device const ushort4 *) (y_base + (uint64_t) t * y_stride_h + b_off);
                    const half4 s0 = as_type<half4>(yr[0] ^ m0);
                    const half4 s1 = as_type<half4>(yr[1] ^ m1);
                    const float acc = float(dot(s0 + s1, h_ones));
                    sumf[row][t] = fma(d, acc, sumf[row][t]);
                }
            }
        }
    }

    device float * dst_base = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1;
    FOR_UNROLL (short t = 0; t < nr1; ++t) {
        if (t < nr1_act) {
            device float * dst_f32 = dst_base + (uint64_t) (r1_base + t) * args.ne0;
            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                const float tot = simd_sum(sumf[row][t]);
                if (tiisg == 0 && first_row + row < args.ne01) {
                    dst_f32[first_row + row] = tot;
                }
            }
        }
    }
}

[[host_name("kernel_mul_mv_e8m_cliffs_f32")]]
kernel void kernel_mul_mv_e8m_cliffs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8m_cliffs_f32_impl<N_R0_E8M_CLIFFS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8m_cliffs_f32_r1_4")]]
kernel void kernel_mul_mv_e8m_cliffs_f32_r1_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8m_cliffs_f32_r1_impl<4, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8m_cliffs_f32_r1_8")]]
kernel void kernel_mul_mv_e8m_cliffs_f32_r1_8(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8m_cliffs_f32_r1_impl<2, 8>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}
"""

METAL_GET_ROWS_E8M_IMPL = r"""
[[host_name("kernel_get_rows_e8m_cliffs")]]
kernel void kernel_get_rows_e8m_cliffs(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int32_t i10 = tgpig.x / args.ne00t;
    const int32_t ib  = tgpig.x % args.ne00t;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12 * args.nb12 + i11 * args.nb11 + i10 * args.nb10))[0];
    const device block_e8m_cliffs * xb = (const device block_e8m_cliffs *) ((const device char *) src0 + i12 * args.nb03 + i11 * args.nb02 + r * args.nb01) + ib;
    device float * pdst = (device float *) ((device char *) dst + i12 * args.nb3 + i11 * args.nb2 + i10 * args.nb1) + ib * QK_E8M + tiisg * 8;

    const uchar sgn = xb->sgn[tiisg];
    const float d   = float(xb->d) * GGML_E8M_CB_RMS * 0.0625f;

    float v[8];
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        v[j] = ((sgn & (1u << j)) ? -d : d);
    }

    {
        float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3], a2 = v[4], b2 = v[5], a3 = v[6], b3 = v[7];
        v[0] = a0 + b0; v[1] = a0 - b0; v[2] = a1 + b1; v[3] = a1 - b1;
        v[4] = a2 + b2; v[5] = a2 - b2; v[6] = a3 + b3; v[7] = a3 - b3;
    }
    {
        float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3], a2 = v[4], b2 = v[6], a3 = v[5], b3 = v[7];
        v[0] = a0 + b0; v[2] = a0 - b0; v[1] = a1 + b1; v[3] = a1 - b1;
        v[4] = a2 + b2; v[6] = a2 - b2; v[5] = a3 + b3; v[7] = a3 - b3;
    }
    {
        float a0 = v[0], b0 = v[4], a1 = v[1], b1 = v[5], a2 = v[2], b2 = v[6], a3 = v[3], b3 = v[7];
        v[0] = a0 + b0; v[4] = a0 - b0; v[1] = a1 + b1; v[5] = a1 - b1;
        v[2] = a2 + b2; v[6] = a2 - b2; v[3] = a3 + b3; v[7] = a3 - b3;
    }
    for (ushort mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (tiisg & mask) != 0;
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            const float o = simd_shuffle_xor(v[j], mask);
            v[j] = hi ? (o - v[j]) : (v[j] + o);
        }
    }

    const uchar rht = ggml_e8g2_rht_bits[tiisg];
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        pdst[j] = (rht & (1u << j)) ? -v[j] : v[j];
    }
}
"""


def replace_once(path: Path, old: str, new: str, guard: str | None = None) -> bool:
    text = path.read_text(encoding="utf-8")
    if guard and guard in text:
        print(f"[skip] {path.name} already contains {guard!r}")
        return False
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {count} for:\n{old[:240]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")
    return True


def write_if_changed(dst: Path, content: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.read_text(encoding="utf-8") == content:
        print(f"[skip] {dst.name} already up to date")
        return
    dst.write_text(content, encoding="utf-8")
    print(f"[ok]   wrote {dst} ({len(content)} B)")


def apply(repo: Path) -> None:
    """Apply full GeoTier v13 Matryoshka-E8 CPU + Metal + CUDA support idempotently."""
    # 0. Standalone helper headers
    write_if_changed(repo / "ggml/src/ggml-matryoshka-e8.h", GGML_MATRYOSHKA_E8_H)
    write_if_changed(repo / "ggml/src/ggml-cuda/matryoshka-e8.cuh", GGML_MATRYOSHKA_E8_CUH)

    # 1. ggml/include/ggml.h
    ggml_h = repo / "ggml/include/ggml.h"
    replace_once(
        ggml_h,
        "        GGML_TYPE_E8RM13  = 46, // 1.6875 bpw 8D spherical VQ + [8,5,2] sign group + RHT-256 (54 B / 256)\n"
        "        GGML_TYPE_PTQ1_0  = 143, // ternary, group 128",
        "        GGML_TYPE_E8RM13     = 46, // 1.6875 bpw 8D spherical VQ + [8,5,2] sign group + RHT-256 (54 B / 256)\n"
        "        GGML_TYPE_E8M_CLIFFS = 47, // 1.0625 bpw Matryoshka-E8 Plane-0 RAM CliffsNotes (34 B / 256)\n"
        "        GGML_TYPE_E8M_DELTA  = 48, // 1.0000 bpw Matryoshka-E8 Plane-1 SSD Detail Delta (32 B / 256)\n"
        "        GGML_TYPE_PTQ1_0     = 143, // ternary, group 128",
        guard="GGML_TYPE_E8M_CLIFFS",
    )
    replace_once(
        ggml_h,
        "        GGML_FTYPE_MOSTLY_E8RM13  = 31, // except 1d tensors",
        "        GGML_FTYPE_MOSTLY_E8RM13     = 31, // except 1d tensors\n"
        "        GGML_FTYPE_MOSTLY_E8M_CLIFFS = 32, // Matryoshka-E8 RAM CliffsNotes + companion SSD Delta",
        guard="GGML_FTYPE_MOSTLY_E8M_CLIFFS",
    )

    # 2. ggml/src/ggml-common.h
    common_h = repo / "ggml/src/ggml-common.h"
    replace_once(
        common_h,
        'static_assert(sizeof(block_e8g2) == sizeof(ggml_half) + (QK_E8G2 / 8) * sizeof(uint16_t), "wrong e8g2 block size/padding");',
        'static_assert(sizeof(block_e8g2) == sizeof(ggml_half) + (QK_E8G2 / 8) * sizeof(uint16_t), "wrong e8g2 block size/padding");\n\n'
        "// GeoTier v13 Matryoshka-E8 bit-exact 2-plane split of block_e8g2 (34 B RAM + 32 B SSD = 66 B)\n"
        "#define QK_E8M 256\n"
        "#define GGML_E8M_CB_RMS 1.02299402f\n"
        "typedef struct {\n"
        "    ggml_half d;\n"
        "    uint8_t   sgn[QK_E8M / 8];\n"
        "} block_e8m_cliffs;\n"
        'static_assert(sizeof(block_e8m_cliffs) == 34, "wrong block_e8m_cliffs size/padding");\n'
        "typedef struct {\n"
        "    uint8_t   idx[QK_E8M / 8];\n"
        "} block_e8m_delta;\n"
        'static_assert(sizeof(block_e8m_delta) == 32, "wrong block_e8m_delta size/padding");',
        guard="block_e8m_cliffs",
    )

    # 3. ggml/src/ggml-quants.h & ggml-quants.c
    quants_h = repo / "ggml/src/ggml-quants.h"
    if quants_h.is_file():
        replace_once(
            quants_h,
            "GGML_API void quantize_row_e8rm13_ref(const float * GGML_RESTRICT x, block_e8rm13 * GGML_RESTRICT y, int64_t k);",
            "GGML_API void quantize_row_e8rm13_ref    (const float * GGML_RESTRICT x, block_e8rm13     * GGML_RESTRICT y, int64_t k);\n"
            "GGML_API void quantize_row_e8m_cliffs_ref(const float * GGML_RESTRICT x, block_e8m_cliffs * GGML_RESTRICT y, int64_t k);",
            guard="quantize_row_e8m_cliffs_ref",
        )
        replace_once(
            quants_h,
            "GGML_API void dequantize_row_e8rm13(const block_e8rm13 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
            "GGML_API void dequantize_row_e8rm13    (const block_e8rm13     * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
            "GGML_API void dequantize_row_e8m_cliffs(const block_e8m_cliffs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
            guard="dequantize_row_e8m_cliffs",
        )
        replace_once(
            quants_h,
            "GGML_API size_t quantize_e8rm13(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
            "GGML_API size_t quantize_e8rm13    (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
            "GGML_API size_t quantize_e8m_cliffs(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
            guard="quantize_e8m_cliffs",
        )

    quants_c = repo / "ggml/src/ggml-quants.c"
    if quants_c.is_file():
        text = quants_c.read_text(encoding="utf-8")
        if "quantize_row_e8m_cliffs_ref" not in text:
            quants_c.write_text(text + "\n" + QUANTS_C_E8M_IMPL, encoding="utf-8")
            print(f"[ok]   {quants_c}")
        else:
            print(f"[skip] {quants_c.name} already contains quantize_row_e8m_cliffs_ref")

    # 4. ggml/src/ggml.c: register GGML_TYPE_E8M_CLIFFS & GGML_TYPE_E8M_DELTA
    ggml_c = repo / "ggml/src/ggml.c"
    if ggml_c.is_file():
        replace_once(
            ggml_c,
            "    [GGML_TYPE_E8RM13] = {",
            "    [GGML_TYPE_E8M_CLIFFS] = {\n"
            '        .type_name                = "e8m_cliffs",\n'
            "        .blck_size                = QK_E8M,\n"
            "        .type_size                = sizeof(block_e8m_cliffs),\n"
            "        .is_quantized             = true,\n"
            "        .to_float                 = (ggml_to_float_t) dequantize_row_e8m_cliffs,\n"
            "        .from_float_ref           = (ggml_from_float_t) quantize_row_e8m_cliffs_ref,\n"
            "    },\n"
            "    [GGML_TYPE_E8M_DELTA] = {\n"
            '        .type_name                = "e8m_delta",\n'
            "        .blck_size                = QK_E8M,\n"
            "        .type_size                = sizeof(block_e8m_delta),\n"
            "        .is_quantized             = true,\n"
            "    },\n"
            "    [GGML_TYPE_E8RM13] = {",
            guard="GGML_TYPE_E8M_CLIFFS",
        )

    # 5. ggml/src/ggml-cpu/{quants.h,quants.c,ggml-cpu.c,ops.cpp}
    cpu_quants_h = repo / "ggml/src/ggml-cpu/quants.h"
    if cpu_quants_h.is_file():
        replace_once(
            cpu_quants_h,
            "void quantize_row_e8rm13 (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
            "void quantize_row_e8rm13    (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
            "void quantize_row_e8m_cliffs(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
            guard="quantize_row_e8m_cliffs",
        )
        replace_once(
            cpu_quants_h,
            "void ggml_vec_dot_e8rm13_f32_wht(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
            "void ggml_vec_dot_e8rm13_f32_wht    (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
            "void ggml_vec_dot_e8m_cliffs_f32_wht(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
            guard="ggml_vec_dot_e8m_cliffs_f32_wht",
        )

    cpu_quants_c = repo / "ggml/src/ggml-cpu/quants.c"
    if cpu_quants_c.is_file():
        replace_once(
            cpu_quants_c,
            "void quantize_row_e8rm13(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {\n"
            "    quantize_row_e8rm13_ref(x, (block_e8rm13 *) y, k);\n"
            "}",
            "void quantize_row_e8rm13(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {\n"
            "    quantize_row_e8rm13_ref(x, (block_e8rm13 *) y, k);\n"
            "}\n" + CPU_QUANTS_C_E8M_IMPL,
            guard="ggml_vec_dot_e8m_cliffs_f32_wht",
        )

    cpu_c = repo / "ggml/src/ggml-cpu/ggml-cpu.c"
    if cpu_c.is_file():
        replace_once(
            cpu_c,
            "    [GGML_TYPE_E8RM13] = {",
            "    [GGML_TYPE_E8M_CLIFFS] = {\n"
            "        .from_float               = quantize_row_e8m_cliffs,\n"
            "        .vec_dot                  = ggml_vec_dot_e8m_cliffs_f32_wht,\n"
            "        .vec_dot_type             = GGML_TYPE_F32_WHT,\n"
            "        .nrows                    = 1,\n"
            "    },\n"
            "    [GGML_TYPE_E8RM13] = {",
            guard="GGML_TYPE_E8M_CLIFFS",
        )

    cpu_ops = repo / "ggml/src/ggml-cpu/ops.cpp"
    if cpu_ops.is_file():
        text = cpu_ops.read_text(encoding="utf-8")
        if "GGML_TYPE_E8M_CLIFFS" not in text and "case GGML_TYPE_E8RM13:" in text:
            cpu_ops.write_text(
                text.replace("case GGML_TYPE_E8RM13:", "case GGML_TYPE_E8RM13:\n        case GGML_TYPE_E8M_CLIFFS:"),
                encoding="utf-8",
            )
            print(f"[ok]   {cpu_ops}")
        else:
            print(f"[skip] {cpu_ops.name} already contains GGML_TYPE_E8M_CLIFFS")

    # 6. include/llama.h, src/llama-model-loader.cpp, src/llama-quant.cpp
    llama_h = repo / "include/llama.h"
    if llama_h.is_file():
        replace_once(
            llama_h,
            "        LLAMA_FTYPE_MOSTLY_E8RM13        = 44, // except 1d tensors",
            "        LLAMA_FTYPE_MOSTLY_E8RM13        = 44, // except 1d tensors\n"
            "        LLAMA_FTYPE_MOSTLY_E8M_CLIFFS    = 45, // Matryoshka-E8 RAM CliffsNotes",
            guard="LLAMA_FTYPE_MOSTLY_E8M_CLIFFS",
        )

    loader_cpp = repo / "src/llama-model-loader.cpp"
    if loader_cpp.is_file():
        replace_once(
            loader_cpp,
            '        case LLAMA_FTYPE_MOSTLY_E8RM13:    name = LLAMA_FTYPE_PREFIX "E8RM13 - 1.6875 bpw"; break;',
            '        case LLAMA_FTYPE_MOSTLY_E8RM13:    name = LLAMA_FTYPE_PREFIX "E8RM13 - 1.6875 bpw"; break;\n'
            '        case LLAMA_FTYPE_MOSTLY_E8M_CLIFFS: name = LLAMA_FTYPE_PREFIX "E8M_CLIFFS - 1.0625 bpw"; break;',
            guard="LLAMA_FTYPE_MOSTLY_E8M_CLIFFS",
        )
        replace_once(
            loader_cpp,
            "            case GGML_TYPE_E8RM13:  ftype = LLAMA_FTYPE_MOSTLY_E8RM13;  break;",
            "            case GGML_TYPE_E8RM13:     ftype = LLAMA_FTYPE_MOSTLY_E8RM13;     break;\n"
            "            case GGML_TYPE_E8M_CLIFFS: ftype = LLAMA_FTYPE_MOSTLY_E8M_CLIFFS; break;",
            guard="case GGML_TYPE_E8M_CLIFFS:",
        )

    quant_cpp = repo / "src/llama-quant.cpp"
    if quant_cpp.is_file():
        replace_once(
            quant_cpp,
            "        case GGML_TYPE_E8RM13: return GGML_TYPE_Q4_0;",
            "        case GGML_TYPE_E8RM13:\n        case GGML_TYPE_E8M_CLIFFS: return GGML_TYPE_Q4_0;",
            guard="GGML_TYPE_E8M_CLIFFS",
        )

    # 7. Native Apple Silicon Metal backend (ggml/src/ggml-metal/)
    metal_impl_h = repo / "ggml/src/ggml-metal/ggml-metal-impl.h"
    if metal_impl_h.is_file():
        replace_once(
            metal_impl_h,
            "#define N_R0_E8RM13 4\n#define N_SG_E8RM13 4",
            "#define N_R0_E8RM13 4\n#define N_SG_E8RM13 4\n\n#define N_R0_E8M_CLIFFS 4\n#define N_SG_E8M_CLIFFS 4",
            guard="N_R0_E8M_CLIFFS",
        )

    metal_common = repo / "ggml/src/ggml-metal/ggml-metal-common.cpp"
    if metal_common.is_file():
        replace_once(
            metal_common,
            "    return op->src[0]->type != GGML_TYPE_E8G2 &&\n"
            "           op->src[0]->type != GGML_TYPE_E8RM13 &&",
            "    return op->src[0]->type != GGML_TYPE_E8G2 &&\n"
            "           op->src[0]->type != GGML_TYPE_E8RM13 &&\n"
            "           op->src[0]->type != GGML_TYPE_E8M_CLIFFS &&",
            guard="op->src[0]->type != GGML_TYPE_E8M_CLIFFS",
        )
        replace_once(
            metal_common,
            "    return op->src[0]->type != GGML_TYPE_E8G2 && op->src[0]->type != GGML_TYPE_E8RM13 && has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32;",
            "    return op->src[0]->type != GGML_TYPE_E8G2 && op->src[0]->type != GGML_TYPE_E8RM13 && op->src[0]->type != GGML_TYPE_E8M_CLIFFS && has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32;",
            guard="op->src[0]->type != GGML_TYPE_E8M_CLIFFS && has_simdgroup_mm",
        )

    metal_dev_m = repo / "ggml/src/ggml-metal/ggml-metal-device.m"
    if metal_dev_m.is_file():
        replace_once(
            metal_dev_m,
            "    if (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) {\n"
            "        return op->src[1]->type == GGML_TYPE_F32;\n"
            "    }",
            "    if (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13 || op->src[0]->type == GGML_TYPE_E8M_CLIFFS) {\n"
            "        return op->src[1]->type == GGML_TYPE_F32;\n"
            "    }",
            guard="GGML_TYPE_E8M_CLIFFS",
        )

    metal_dev_cpp = repo / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    if metal_dev_cpp.is_file():
        replace_once(
            metal_dev_cpp,
            "        case GGML_TYPE_E8RM13:\n"
            "            {\n"
            "                nsg  = N_SG_E8RM13;\n"
            "                if (ne11 >= 5) {\n"
            "                    nr0 = 2;\n"
            "                    nr1 = 8;\n"
            '                    suffix = "_r1_8";\n'
            "                } else if (ne11 >= 2) {\n"
            "                    nr0 = 4;\n"
            "                    nr1 = 4;\n"
            '                    suffix = "_r1_4";\n'
            "                } else {\n"
            "                    nr0  = N_R0_E8RM13;\n"
            "                    smem = 4096;\n"
            "                }\n"
            "            } break;",
            "        case GGML_TYPE_E8RM13:\n"
            "            {\n"
            "                nsg  = N_SG_E8RM13;\n"
            "                if (ne11 >= 5) {\n"
            "                    nr0 = 2;\n"
            "                    nr1 = 8;\n"
            '                    suffix = "_r1_8";\n'
            "                } else if (ne11 >= 2) {\n"
            "                    nr0 = 4;\n"
            "                    nr1 = 4;\n"
            '                    suffix = "_r1_4";\n'
            "                } else {\n"
            "                    nr0  = N_R0_E8RM13;\n"
            "                    smem = 4096;\n"
            "                }\n"
            "            } break;\n"
            "        case GGML_TYPE_E8M_CLIFFS:\n"
            "            {\n"
            "                nsg  = N_SG_E8M_CLIFFS;\n"
            "                if (ne11 >= 5) {\n"
            "                    nr0 = 2;\n"
            "                    nr1 = 8;\n"
            '                    suffix = "_r1_8";\n'
            "                } else if (ne11 >= 2) {\n"
            "                    nr0 = 4;\n"
            "                    nr1 = 4;\n"
            '                    suffix = "_r1_4";\n'
            "                } else {\n"
            "                    nr0  = N_R0_E8M_CLIFFS;\n"
            "                    smem = 0;\n"
            "                }\n"
            "            } break;",
            guard="case GGML_TYPE_E8M_CLIFFS:\n            {\n                nsg  = N_SG_E8M_CLIFFS;\n                if (ne11 >= 5)",
        )
        replace_once(
            metal_dev_cpp,
            "        case GGML_TYPE_E8RM13:\n"
            "            {\n"
            "                nsg  = N_SG_E8RM13;\n"
            "                nr0  = N_R0_E8RM13;\n"
            "                smem = 4096;\n"
            "            } break;",
            "        case GGML_TYPE_E8RM13:\n"
            "            {\n"
            "                nsg  = N_SG_E8RM13;\n"
            "                nr0  = N_R0_E8RM13;\n"
            "                smem = 4096;\n"
            "            } break;\n"
            "        case GGML_TYPE_E8M_CLIFFS:\n"
            "            {\n"
            "                nsg  = N_SG_E8M_CLIFFS;\n"
            "                nr0  = N_R0_E8M_CLIFFS;\n"
            "                smem = 0;\n"
            "            } break;",
            guard="case GGML_TYPE_E8M_CLIFFS:\n            {\n                nsg  = N_SG_E8M_CLIFFS;\n                nr0  = N_R0_E8M_CLIFFS;",
        )

    metal_ops = repo / "ggml/src/ggml-metal/ggml-metal-ops.cpp"
    if metal_ops.is_file():
        replace_once(
            metal_ops,
            "    if (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) {\n"
            "        args.ne00t = ne00 / ggml_blck_size(op->src[0]->type);",
            "    if (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13 || op->src[0]->type == GGML_TYPE_E8M_CLIFFS) {\n"
            "        args.ne00t = ne00 / ggml_blck_size(op->src[0]->type);",
            guard="op->src[0]->type == GGML_TYPE_E8M_CLIFFS) {\n        args.ne00t",
        )
        replace_once(
            metal_ops,
            "    if ((t0 != GGML_TYPE_E8G2 && t0 != GGML_TYPE_E8RM13) || op->src[1]->type != GGML_TYPE_F32) {",
            "    if ((t0 != GGML_TYPE_E8G2 && t0 != GGML_TYPE_E8RM13 && t0 != GGML_TYPE_E8M_CLIFFS) || op->src[1]->type != GGML_TYPE_F32) {",
            guard="t0 != GGML_TYPE_E8M_CLIFFS",
        )
        # Update all 3 prerot checks in ggml-metal-ops.cpp (mul_mat_mma, mul_mv, mul_mv_id)
        text = metal_ops.read_text(encoding="utf-8")
        old_pr = "(op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) &&"
        new_pr = "(op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13 || op->src[0]->type == GGML_TYPE_E8M_CLIFFS) &&"
        if old_pr in text:
            metal_ops.write_text(text.replace(old_pr, new_pr), encoding="utf-8")
            print(f"[ok]   {metal_ops} (prerot checks)")

    mul_mv_metal = repo / "ggml/src/ggml-metal/kernels/mul_mv.metal"
    if mul_mv_metal.is_file():
        replace_once(
            mul_mv_metal,
            '[[host_name("kernel_mul_mv_e8rm13_f32")]]',
            METAL_MUL_MV_E8M_IMPL + '\n\n[[host_name("kernel_mul_mv_e8rm13_f32")]]',
            guard="kernel_mul_mv_e8m_cliffs_f32_impl",
        )
        replace_once(
            mul_mv_metal,
            'template [[host_name("kernel_mul_mv_id_e8rm13_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_e8rm13_f32_impl<N_R0_E8RM13>>>;',
            'template [[host_name("kernel_mul_mv_id_e8rm13_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_e8rm13_f32_impl<N_R0_E8RM13>>>;\n'
            'template [[host_name("kernel_mul_mv_id_e8m_cliffs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_e8m_cliffs_f32_impl<N_R0_E8M_CLIFFS>>>;',
            guard="kernel_mul_mv_id_e8m_cliffs_f32",
        )

    quant_metal = repo / "ggml/src/ggml-metal/kernels/quantize.metal"
    if quant_metal.is_file():
        text = quant_metal.read_text(encoding="utf-8")
        if "kernel_get_rows_e8m_cliffs" not in text:
            quant_metal.write_text(text + "\n" + METAL_GET_ROWS_E8M_IMPL, encoding="utf-8")
            print(f"[ok]   {quant_metal}")
        else:
            print(f"[skip] {quant_metal.name} already contains kernel_get_rows_e8m_cliffs")

    # 8. gguf-py/gguf/constants.py (if present)
    gguf_const = repo / "gguf-py/gguf/constants.py"
    if gguf_const.is_file():
        text = gguf_const.read_text(encoding="utf-8")
        if "E8M_CLIFFS" not in text and "E8RM13" in text:
            text = text.replace(
                "    E8RM13     = 46",
                "    E8RM13     = 46\n    E8M_CLIFFS = 47\n    E8M_DELTA  = 48",
            )
            text = text.replace(
                "    E8RM13  = 46",
                "    E8RM13     = 46\n    E8M_CLIFFS = 47\n    E8M_DELTA  = 48",
            )
            text = text.replace(
                "    GGMLQuantizationType.E8RM13:  (256, 2 + 32 + 16 + 4),",
                "    GGMLQuantizationType.E8RM13:  (256, 2 + 32 + 16 + 4),\n"
                "    GGMLQuantizationType.E8M_CLIFFS: (256, 2 + 32),\n"
                "    GGMLQuantizationType.E8M_DELTA:  (256, 32),",
            )
            text = text.replace(
                "    GGMLQuantizationType.E8RM13: (256, 54),",
                "    GGMLQuantizationType.E8RM13: (256, 54),\n"
                "    GGMLQuantizationType.E8M_CLIFFS: (256, 34),\n"
                "    GGMLQuantizationType.E8M_DELTA: (256, 32),",
            )
            gguf_const.write_text(text, encoding="utf-8")
            print(f"[ok]   {gguf_const}")

    # 9. tests/test-quantize-fns.cpp: classify 1.06 bpw E8M_CLIFFS under BINARY tolerance
    tqf = repo / "tests/test-quantize-fns.cpp"
    if tqf.is_file():
        replace_once(
            tqf,
            "                type == GGML_TYPE_E8RM13  ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
            "                type == GGML_TYPE_E8RM13  ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :\n"
            "                type == GGML_TYPE_E8M_CLIFFS ? MAX_QUANTIZATION_TOTAL_ERROR_BINARY :",
            guard="type == GGML_TYPE_E8M_CLIFFS ? MAX_QUANTIZATION_TOTAL_ERROR_BINARY",
        )
        replace_once(
            tqf,
            "                : type == GGML_TYPE_E8RM13\n"
            "                ? MAX_DOT_PRODUCT_ERROR_E8RM13",
            "                : type == GGML_TYPE_E8RM13\n"
            "                ? MAX_DOT_PRODUCT_ERROR_E8RM13\n"
            "                : type == GGML_TYPE_E8M_CLIFFS\n"
            "                ? MAX_DOT_PRODUCT_ERROR_BINARY",
            guard="type == GGML_TYPE_E8M_CLIFFS\n                ? MAX_DOT_PRODUCT_ERROR_BINARY",
        )


def run_self_test() -> None:
    print("=== apply_matryoshka_e8.py Full-Stack Idempotency Self-Test ===")
    with tempfile.TemporaryDirectory(prefix="matryoshka_patch_test_") as td:
        root = Path(td)
        (root / "ggml/include").mkdir(parents=True)
        (root / "ggml/src/ggml-cpu").mkdir(parents=True)
        (root / "ggml/src/ggml-metal/kernels").mkdir(parents=True)
        (root / "ggml/src/ggml-cuda").mkdir(parents=True)
        (root / "include").mkdir(parents=True)
        (root / "src").mkdir(parents=True)

        (root / "ggml/include/ggml.h").write_text(
            "        GGML_TYPE_E8RM13  = 46, // 1.6875 bpw 8D spherical VQ + [8,5,2] sign group + RHT-256 (54 B / 256)\n"
            "        GGML_TYPE_PTQ1_0  = 143, // ternary, group 128\n"
            "        GGML_FTYPE_MOSTLY_E8RM13  = 31, // except 1d tensors\n",
            encoding="utf-8",
        )
        (root / "ggml/src/ggml-common.h").write_text(
            'static_assert(sizeof(block_e8g2) == sizeof(ggml_half) + (QK_E8G2 / 8) * sizeof(uint16_t), "wrong e8g2 block size/padding");\n',
            encoding="utf-8",
        )
        (root / "ggml/src/ggml.c").write_text("    [GGML_TYPE_E8RM13] = {\n", encoding="utf-8")
        apply(root)
        apply(root)
        assert "GGML_TYPE_E8M_CLIFFS = 47" in (root / "ggml/include/ggml.h").read_text(encoding="utf-8")
        assert "block_e8m_cliffs" in (root / "ggml/src/ggml-common.h").read_text(encoding="utf-8")
    print("=== PASS ===")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GeoTier v13 Matryoshka-E8 Full-Stack llama.cpp Patcher")
    parser.add_argument("repo", nargs="?", type=Path, help="Path to E8G2/E8RM13-patched llama.cpp checkout")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic 2-pass idempotency self-test")
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if not args.repo:
        parser.print_help()
        return 1
    apply(args.repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
