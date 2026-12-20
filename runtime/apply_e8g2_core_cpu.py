#!/usr/bin/env python3
"""Apply native GGML_TYPE_E8G2 core, quantizer, and CPU SIMD support to llama.cpp.

Idempotent patcher targeting upstream ggml-org/llama.cpp (tested on HEAD 98c03e14).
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
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {count} for:\n{old[:200]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


def replace_all(path: Path, old: str, new: str, expected_min: int = 1, guard: str | None = None) -> None:
    text = path.read_text(encoding="utf-8")
    if guard and guard in text:
        print(f"[skip] {path} already contains {guard!r}")
        return
    count = text.count(old)
    if count < expected_min:
        raise RuntimeError(f"Expected >= {expected_min} occurrences in {path}, found {count} for:\n{old[:200]}")
    path.write_text(text.replace(old, new), encoding="utf-8")
    print(f"[ok]   {path} ({count} replacements)")


def apply(repo: Path) -> None:
    # 1. ggml/include/ggml.h
    ggml_h = repo / "ggml/include/ggml.h"
    replace_once(
        ggml_h,
        "        GGML_TYPE_F8_E4M3 = 43,\n        GGML_TYPE_PTQ1_0  = 143, // ternary, group 128",
        "        GGML_TYPE_F8_E4M3 = 43,\n"
        "        GGML_TYPE_E8G2    = 44, // 2.0625 bpw 8D spherical VQ + FWHT-256 (66 B / 256)\n"
        "        GGML_TYPE_F32_WHT = 45, // internal FWHT-256 FP32 activation buffer for E8G2\n"
        "        GGML_TYPE_PTQ1_0  = 143, // ternary, group 128",
        guard="GGML_TYPE_E8G2",
    )
    replace_once(
        ggml_h,
        "        GGML_FTYPE_MOSTLY_F8_E4M3 = 29, // except 1d tensors",
        "        GGML_FTYPE_MOSTLY_F8_E4M3 = 29, // except 1d tensors\n"
        "        GGML_FTYPE_MOSTLY_E8G2    = 30, // except 1d tensors",
        guard="GGML_FTYPE_MOSTLY_E8G2",
    )

    # 2. ggml/src/ggml-common.h
    common_h = repo / "ggml/src/ggml-common.h"
    replace_once(
        common_h,
        "static_assert(sizeof(block_ptq1_0) == sizeof(ggml_half) + QK_PTQ1_0 / 64 + (QK_PTQ1_0 - 4 * QK_PTQ1_0 / 64) / 5, \"wrong ptq1_0 block size/padding\");",
        "static_assert(sizeof(block_ptq1_0) == sizeof(ggml_half) + QK_PTQ1_0 / 64 + (QK_PTQ1_0 - 4 * QK_PTQ1_0 / 64) / 5, \"wrong ptq1_0 block size/padding\");\n\n"
        "// 2.0625 bpw E8G2: 1-sided FWHT-256 + 32 x (8 sign bits + 8-bit universal 8D abs-codebook index)\n"
        "#define QK_E8G2 256\n"
        "typedef struct {\n"
        "    ggml_half d;\n"
        "    uint16_t  qs[QK_E8G2 / 8];\n"
        "} block_e8g2;\n"
        "static_assert(sizeof(block_e8g2) == sizeof(ggml_half) + (QK_E8G2 / 8) * sizeof(uint16_t), \"wrong e8g2 block size/padding\");\n\n"
        "// Internal RHT-256 rotated int8 activation block used by CPU E8G2 SDOT/AVX2 vec_dot\n"
        "typedef struct {\n"
        "    float  d;\n"
        "    int8_t qs[QK_E8G2];\n"
        "} block_f32_wht;\n"
        "static_assert(sizeof(block_f32_wht) == sizeof(float) + QK_E8G2 * sizeof(int8_t), \"wrong f32_wht block size/padding\");",
        guard="block_e8g2",
    )

    # 3. ggml/src/ggml-quants.h
    quants_h = repo / "ggml/src/ggml-quants.h"
    replace_once(
        quants_h,
        "GGML_API void quantize_row_ptq1_0_ref(const float * GGML_RESTRICT x, block_ptq1_0 * GGML_RESTRICT y, int64_t k);",
        "GGML_API void quantize_row_ptq1_0_ref(const float * GGML_RESTRICT x, block_ptq1_0 * GGML_RESTRICT y, int64_t k);\n"
        "GGML_API void quantize_row_e8g2_ref  (const float * GGML_RESTRICT x, block_e8g2   * GGML_RESTRICT y, int64_t k);\n"
        "GGML_API void ggml_e8g2_rht256_fwd   (float * GGML_RESTRICT v);\n"
        "GGML_API void ggml_e8g2_rht256_inv   (float * GGML_RESTRICT v);",
        guard="quantize_row_e8g2_ref",
    )
    replace_once(
        quants_h,
        "GGML_API void dequantize_row_ptq1_0(const block_ptq1_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
        "GGML_API void dequantize_row_ptq1_0(const block_ptq1_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
        "GGML_API void dequantize_row_e8g2  (const block_e8g2   * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
        guard="dequantize_row_e8g2",
    )
    replace_once(
        quants_h,
        "GGML_API size_t quantize_ptq1_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
        "GGML_API size_t quantize_ptq1_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
        "GGML_API size_t quantize_e8g2  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
        guard="quantize_e8g2",
    )

    # 4. ggml/src/ggml-quants.c
    quants_c = repo / "ggml/src/ggml-quants.c"
    replace_once(
        quants_c,
        "#include \"ggml-quants.h\"",
        "#include \"ggml-quants.h\"\n#include \"ggml-e8g2-cb.h\"\n"
        "#if defined(__ARM_NEON)\n#include <arm_neon.h>\n#elif defined(__AVX2__)\n#include <immintrin.h>\n#endif",
        guard="ggml-e8g2-cb.h",
    )
    e8g2_quants_impl = r"""
// ============================ E8G2 (2.0625 bpw RHT-256 + 8D spherical VQ)

static inline void ggml_e8g2_xor_rht_signs(float * GGML_RESTRICT v) {
#if defined(__ARM_NEON)
    for (int i = 0; i < 256; i += 4) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(v + i));
        u = veorq_u32(u, vld1q_u32(ggml_e8g2_rht_xor + i));
        vst1q_f32(v + i, vreinterpretq_f32_u32(u));
    }
#elif defined(__AVX2__)
    for (int i = 0; i < 256; i += 8) {
        __m256 x = _mm256_loadu_ps(v + i);
        __m256 m = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *) (ggml_e8g2_rht_xor + i)));
        _mm256_storeu_ps(v + i, _mm256_xor_ps(x, m));
    }
#else
    uint32_t * u = (uint32_t *) v;
    for (int i = 0; i < 256; ++i) {
        u[i] ^= ggml_e8g2_rht_xor[i];
    }
#endif
}

static void ggml_e8g2_fwht256_f32(float * GGML_RESTRICT v) {
    // Stage h = 1
    for (int i = 0; i < 256; i += 2) {
        const float a = v[i];
        const float b = v[i + 1];
        v[i]     = a + b;
        v[i + 1] = a - b;
    }
    // Stage h = 2
    for (int i = 0; i < 256; i += 4) {
        const float a0 = v[i + 0], b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i + 0] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    // Stages h = 4, 8, 16, 32, 64, 128
#if defined(__ARM_NEON)
    for (int h = 4; h < 256; h <<= 1) {
        for (int i = 0; i < 256; i += (h << 1)) {
            for (int j = i; j < i + h; j += 4) {
                float32x4_t a = vld1q_f32(v + j);
                float32x4_t b = vld1q_f32(v + j + h);
                vst1q_f32(v + j,     vaddq_f32(a, b));
                vst1q_f32(v + j + h, vsubq_f32(a, b));
            }
        }
    }
    const float32x4_t vscale = vdupq_n_f32(0.0625f);
    for (int i = 0; i < 256; i += 4) {
        vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vscale));
    }
#elif defined(__AVX2__)
    // Stage h = 4
    for (int i = 0; i < 256; i += 8) {
        __m128 a = _mm_loadu_ps(v + i);
        __m128 b = _mm_loadu_ps(v + i + 4);
        _mm_storeu_ps(v + i,     _mm_add_ps(a, b));
        _mm_storeu_ps(v + i + 4, _mm_sub_ps(a, b));
    }
    for (int h = 8; h < 256; h <<= 1) {
        for (int i = 0; i < 256; i += (h << 1)) {
            for (int j = i; j < i + h; j += 8) {
                __m256 a = _mm256_loadu_ps(v + j);
                __m256 b = _mm256_loadu_ps(v + j + h);
                _mm256_storeu_ps(v + j,     _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + j + h, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 vscale = _mm256_set1_ps(0.0625f);
    for (int i = 0; i < 256; i += 8) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vscale));
    }
#else
    for (int h = 4; h < 256; h <<= 1) {
        for (int i = 0; i < 256; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j];
                const float b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) {
        v[i] *= 0.0625f;
    }
#endif
}

void ggml_e8g2_rht256_fwd(float * GGML_RESTRICT v) {
    ggml_e8g2_xor_rht_signs(v);
    ggml_e8g2_fwht256_f32(v);
}

void ggml_e8g2_rht256_inv(float * GGML_RESTRICT v) {
    ggml_e8g2_fwht256_f32(v);
    ggml_e8g2_xor_rht_signs(v);
}

static inline uint8_t ggml_e8g2_find_best_codeword(const float az[8]) {
    float best_score = -FLT_MAX;
    int   best_c     = 0;
#if defined(__ARM_NEON)
    const float32x4_t z0 = vld1q_f32(az + 0);
    const float32x4_t z1 = vld1q_f32(az + 4);
    for (int c = 0; c < 256; ++c) {
        const float * cb = ggml_e8g2_cb_f32[c];
        float32x4_t p = vmulq_f32(z0, vld1q_f32(cb + 0));
        p = vfmaq_f32(p, z1, vld1q_f32(cb + 4));
        const float score = vaddvq_f32(p) - ggml_e8g2_cb_half_norm2[c];
        if (score > best_score) {
            best_score = score;
            best_c = c;
        }
    }
#elif defined(__AVX2__)
    const __m256 zv = _mm256_loadu_ps(az);
    for (int c = 0; c < 256; ++c) {
        __m256 p = _mm256_mul_ps(zv, _mm256_loadu_ps(ggml_e8g2_cb_f32[c]));
        __m128 hi = _mm256_extractf128_ps(p, 1);
        __m128 lo = _mm256_castps256_ps128(p);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        const float score = _mm_cvtss_f32(s1) - ggml_e8g2_cb_half_norm2[c];
        if (score > best_score) {
            best_score = score;
            best_c = c;
        }
    }
#else
    for (int c = 0; c < 256; ++c) {
        const float * cb = ggml_e8g2_cb_f32[c];
        const float dot =
            az[0]*cb[0] + az[1]*cb[1] + az[2]*cb[2] + az[3]*cb[3] +
            az[4]*cb[4] + az[5]*cb[5] + az[6]*cb[6] + az[7]*cb[7];
        const float score = dot - ggml_e8g2_cb_half_norm2[c];
        if (score > best_score) {
            best_score = score;
            best_c = c;
        }
    }
#endif
    return (uint8_t) best_c;
}

void quantize_row_e8g2_ref(const float * GGML_RESTRICT x, block_e8g2 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8G2 == 0);
    const int64_t nb = k / QK_E8G2;
    float wr[QK_E8G2];

    for (int64_t ib = 0; ib < nb; ++ib) {
        memcpy(wr, x + ib * QK_E8G2, QK_E8G2 * sizeof(float));
        ggml_e8g2_rht256_fwd(wr);

        float sum_w2 = 0.0f;
        for (int i = 0; i < QK_E8G2; ++i) {
            sum_w2 += wr[i] * wr[i];
        }
        if (sum_w2 <= 1e-24f) {
            y[ib].d = GGML_FP32_TO_FP16(0.0f);
            memset(y[ib].qs, 0, sizeof(y[ib].qs));
            continue;
        }

        const float inv_rms = 1.0f / sqrtf(sum_w2 * (1.0f / (float) QK_E8G2));
        float sum_q2 = 0.0f;
        float sum_wq = 0.0f;

        for (int b = 0; b < 32; ++b) {
            float az[8];
            uint8_t sgn = 0;
            const float * sub = wr + b * 8;
            for (int j = 0; j < 8; ++j) {
                const float v = sub[j] * inv_rms;
                if (v < 0.0f) {
                    sgn |= (uint8_t) (1u << j);
                    az[j] = -v;
                } else {
                    az[j] = v;
                }
            }
            const uint8_t best_c = ggml_e8g2_find_best_codeword(az);
            y[ib].qs[b] = (uint16_t) (((uint16_t) sgn << 8) | (uint16_t) best_c);
            const float * cb = ggml_e8g2_cb_f32[best_c];
            sum_q2 += 2.0f * ggml_e8g2_cb_half_norm2[best_c];
            for (int j = 0; j < 8; ++j) {
                sum_wq += sub[j] * ((sgn & (1u << j)) ? -cb[j] : cb[j]);
            }
        }

        // Variance-preserving unshrunk scale for zero-imatrix path (beats MMSE by -0.56 PPL on MoE)
        const float d = sqrtf(sum_w2 / (sum_q2 > 1e-24f ? sum_q2 : 1e-24f));
        y[ib].d = GGML_FP32_TO_FP16(d);
    }
}

void dequantize_row_e8g2(const block_e8g2 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8G2 == 0);
    const int64_t nb = k / QK_E8G2;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d);
        float * out = y + ib * QK_E8G2;
        for (int b = 0; b < 32; ++b) {
            const uint16_t code = x[ib].qs[b];
            const float * cb = ggml_e8g2_cb_f32[code & 0xFFu];
            const uint8_t sgn = (uint8_t) (code >> 8);
            float * dst8 = out + b * 8;
            for (int j = 0; j < 8; ++j) {
                dst8[j] = ((sgn & (1u << j)) ? -cb[j] : cb[j]) * d;
            }
        }
        ggml_e8g2_rht256_inv(out);
    }
}

static void ggml_e8g2_project_u(const float u[QK_E8G2], uint16_t qs[32], float q_rot[QK_E8G2]) {
    float sum_u2 = 0.0f;
    for (int i = 0; i < QK_E8G2; ++i) {
        sum_u2 += u[i] * u[i];
    }
    const float inv_scale = (sum_u2 > 1e-24f) ? (1.0f / sqrtf(sum_u2 * (1.0f / (float) QK_E8G2))) : 0.0f;
    for (int b = 0; b < 32; ++b) {
        float az[8];
        uint8_t sgn = 0;
        const float * sub = u + b * 8;
        for (int j = 0; j < 8; ++j) {
            const float v = sub[j] * inv_scale;
            if (v < 0.0f) {
                sgn |= (uint8_t) (1u << j);
                az[j] = -v;
            } else {
                az[j] = v;
            }
        }
        const uint8_t best_c = ggml_e8g2_find_best_codeword(az);
        qs[b] = (uint16_t) (((uint16_t) sgn << 8) | (uint16_t) best_c);
        const float * cb = ggml_e8g2_cb_f32[best_c];
        float * qr = q_rot + b * 8;
        for (int j = 0; j < 8; ++j) {
            qr[j] = (sgn & (1u << j)) ? -cb[j] : cb[j];
        }
    }
}

static void quantize_block_e8g2_hessian(const float * GGML_RESTRICT w, const float * GGML_RESTRICT h, block_e8g2 * GGML_RESTRICT out) {
    float sum_w2 = 0.0f;
    float h_max = 0.0f;
    for (int i = 0; i < QK_E8G2; ++i) {
        sum_w2 += w[i] * w[i];
        if (h[i] > h_max) {
            h_max = h[i];
        }
    }
    if (sum_w2 <= 1e-24f) {
        out->d = GGML_FP32_TO_FP16(0.0f);
        memset(out->qs, 0, sizeof(out->qs));
        return;
    }
    if (h_max <= 1e-24f) {
        quantize_row_e8g2_ref(w, out, QK_E8G2);
        return;
    }

    // Normalize importance weights to [1e-4, 1.0] for numerical stability
    float hw[QK_E8G2];
    const float inv_hmax = 1.0f / h_max;
    for (int i = 0; i < QK_E8G2; ++i) {
        float hi = h[i] * inv_hmax;
        hw[i] = hi > 1e-4f ? hi : 1e-4f;
    }

    // Initial unweighted RHT-256 projection
    float u[QK_E8G2];
    memcpy(u, w, QK_E8G2 * sizeof(float));
    ggml_e8g2_rht256_fwd(u);

    uint16_t best_qs[32];
    float best_qrot[QK_E8G2];
    float q_unit[QK_E8G2];
    ggml_e8g2_project_u(u, best_qs, best_qrot);
    memcpy(q_unit, best_qrot, QK_E8G2 * sizeof(float));
    ggml_e8g2_rht256_inv(q_unit);

    // Exact Hessian-weighted optimal scale d
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < QK_E8G2; ++i) {
        num += hw[i] * w[i] * q_unit[i];
        den += hw[i] * q_unit[i] * q_unit[i];
    }
    ggml_half best_d16 = GGML_FP32_TO_FP16(den > 1e-24f ? (num / den) : 0.0f);
    float best_d = GGML_FP16_TO_FP32(best_d16);
    float best_loss = 0.0f;
    for (int i = 0; i < QK_E8G2; ++i) {
        const float err = w[i] - best_d * q_unit[i];
        best_loss += hw[i] * err * err;
    }

    // Hessian-weighted Projected Gradient Descent (PGD-E8G2) in orthogonal RHT-256 space
    float cur_unit[QK_E8G2];
    memcpy(cur_unit, q_unit, QK_E8G2 * sizeof(float));
    float cur_qrot[QK_E8G2];
    memcpy(cur_qrot, best_qrot, QK_E8G2 * sizeof(float));
    float cur_d = best_d;

    const float step_scales[2] = { 1.0f, 0.5f };
    for (int iter = 0; iter < 8; ++iter) {
        float g[QK_E8G2];
        float g_num = 0.0f, g_den = 0.0f;
        for (int i = 0; i < QK_E8G2; ++i) {
            const float err = w[i] - cur_d * cur_unit[i];
            const float gi  = hw[i] * err;
            g[i] = gi;
            g_num += hw[i] * err * gi;
            g_den += hw[i] * gi * gi;
        }
        if (g_den <= 1e-24f) {
            break;
        }
        const float alpha_star = g_num / g_den;
        ggml_e8g2_rht256_fwd(g);

        bool improved = false;
        for (int s = 0; s < 2; ++s) {
            const float step = alpha_star * step_scales[s];
            float u_cand[QK_E8G2];
            for (int i = 0; i < QK_E8G2; ++i) {
                u_cand[i] = cur_d * cur_qrot[i] + step * g[i];
            }
            uint16_t qs_cand[32];
            float qrot_cand[QK_E8G2];
            ggml_e8g2_project_u(u_cand, qs_cand, qrot_cand);

            float unit_cand[QK_E8G2];
            memcpy(unit_cand, qrot_cand, QK_E8G2 * sizeof(float));
            ggml_e8g2_rht256_inv(unit_cand);

            float c_num = 0.0f, c_den = 0.0f;
            for (int i = 0; i < QK_E8G2; ++i) {
                c_num += hw[i] * w[i] * unit_cand[i];
                c_den += hw[i] * unit_cand[i] * unit_cand[i];
            }
            ggml_half d16_cand = GGML_FP32_TO_FP16(c_den > 1e-24f ? (c_num / c_den) : 0.0f);
            float d_cand = GGML_FP16_TO_FP32(d16_cand);
            float loss_cand = 0.0f;
            for (int i = 0; i < QK_E8G2; ++i) {
                const float err = w[i] - d_cand * unit_cand[i];
                loss_cand += hw[i] * err * err;
            }
            if (loss_cand < best_loss * (1.0f - 1e-5f)) {
                best_loss = loss_cand;
                best_d16  = d16_cand;
                best_d    = d_cand;
                memcpy(best_qs, qs_cand, sizeof(best_qs));
                memcpy(cur_qrot, qrot_cand, sizeof(cur_qrot));
                memcpy(cur_unit, unit_cand, sizeof(cur_unit));
                cur_d     = d_cand;
                improved  = true;
                break;
            }
        }
        if (!improved) {
            break;
        }
    }

    out->d = best_d16;
    memcpy(out->qs, best_qs, sizeof(best_qs));
}

size_t quantize_e8g2(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    const size_t row_size = ggml_row_size(GGML_TYPE_E8G2, n_per_row);
    const int64_t nb = n_per_row / QK_E8G2;
    char * qrow = (char *) dst;
    if (quant_weights != NULL) {
        for (int64_t row = 0; row < nrow; ++row) {
            block_e8g2 * blocks = (block_e8g2 *) qrow;
            for (int64_t ib = 0; ib < nb; ++ib) {
                quantize_block_e8g2_hessian(src + ib * QK_E8G2, quant_weights + ib * QK_E8G2, blocks + ib);
            }
            src  += n_per_row;
            qrow += row_size;
        }
    } else {
        for (int64_t row = 0; row < nrow; ++row) {
            quantize_row_e8g2_ref(src, (block_e8g2 *) qrow, n_per_row);
            src  += n_per_row;
            qrow += row_size;
        }
    }
    return nrow * row_size;
}
"""
    replace_once(
        quants_c,
        "size_t quantize_ptq1_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {",
        e8g2_quants_impl + "\nsize_t quantize_ptq1_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {",
        guard="quantize_row_e8g2_ref",
    )
    replace_once(
        quants_c,
        "        case GGML_TYPE_PTQ1_0:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_ptq1_0, data, nb);\n            } break;",
        "        case GGML_TYPE_PTQ1_0:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_ptq1_0, data, nb);\n            } break;\n"
        "        case GGML_TYPE_E8G2:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_e8g2, data, nb);\n            } break;",
        guard="case GGML_TYPE_E8G2:",
    )

    # 5. ggml/src/ggml.c
    ggml_c = repo / "ggml/src/ggml.c"
    replace_once(
        ggml_c,
        "    [GGML_TYPE_PTQ1_0] = {\n        .type_name                = \"ptq1_0\",",
        "    [GGML_TYPE_E8G2] = {\n"
        "        .type_name                = \"e8g2\",\n"
        "        .blck_size                = QK_E8G2,\n"
        "        .type_size                = sizeof(block_e8g2),\n"
        "        .is_quantized             = true,\n"
        "        .to_float                 = (ggml_to_float_t) dequantize_row_e8g2,\n"
        "        .from_float_ref           = (ggml_from_float_t) quantize_row_e8g2_ref,\n"
        "    },\n"
        "    [GGML_TYPE_F32_WHT] = {\n"
        "        .type_name                = \"f32_wht\",\n"
        "        .blck_size                = QK_E8G2,\n"
        "        .type_size                = sizeof(block_f32_wht),\n"
        "        .is_quantized             = true,\n"
        "    },\n"
        "    [GGML_TYPE_PTQ1_0] = {\n        .type_name                = \"ptq1_0\",",
        guard="[GGML_TYPE_E8G2]",
    )
    replace_once(
        ggml_c,
        "        case GGML_FTYPE_MOSTLY_F8_E4M3:       wtype = GGML_TYPE_F8_E4M3; break;",
        "        case GGML_FTYPE_MOSTLY_F8_E4M3:       wtype = GGML_TYPE_F8_E4M3; break;\n"
        "        case GGML_FTYPE_MOSTLY_E8G2:          wtype = GGML_TYPE_E8G2;    break;",
        guard="GGML_FTYPE_MOSTLY_E8G2",
    )
    replace_once(
        ggml_c,
        "        case GGML_TYPE_PTQ1_0:  result = quantize_ptq1_0 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
        "        case GGML_TYPE_PTQ1_0:  result = quantize_ptq1_0 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
        "        case GGML_TYPE_E8G2:    result = quantize_e8g2   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
        guard="quantize_e8g2   (",
    )

    # 6. ggml/src/ggml-cpu/quants.h & quants.c & ggml-cpu.c & ops.cpp
    cpu_quants_h = repo / "ggml/src/ggml-cpu/quants.h"
    replace_once(
        cpu_quants_h,
        "void quantize_row_ptq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
        "void quantize_row_ptq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
        "void quantize_row_e8g2  (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
        "void quantize_row_f32_wht(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
        guard="quantize_row_e8g2",
    )
    replace_once(
        cpu_quants_h,
        "void ggml_vec_dot_ptq1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
        "void ggml_vec_dot_ptq1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
        "void ggml_vec_dot_e8g2_f32_wht(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
        guard="ggml_vec_dot_e8g2_f32_wht",
    )

    cpu_quants_c = repo / "ggml/src/ggml-cpu/quants.c"
    replace_once(
        cpu_quants_c,
        "#include \"ggml-quants.h\"",
        "#include \"ggml-quants.h\"\n#include \"ggml-e8g2-cb.h\"",
        guard="ggml-e8g2-cb.h",
    )
    cpu_e8g2_impl = r"""
void quantize_row_e8g2(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_e8g2_ref(x, (block_e8g2 *) y, k);
}

void quantize_row_f32_wht(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8G2 == 0);
    const int64_t nb = k / QK_E8G2;
    block_f32_wht * out = (block_f32_wht *) y;
    float tmp[QK_E8G2];
    for (int64_t ib = 0; ib < nb; ++ib) {
        memcpy(tmp, x + ib * QK_E8G2, QK_E8G2 * sizeof(float));
        ggml_e8g2_rht256_fwd(tmp);

        float amax = 0.0f;
        for (int i = 0; i < QK_E8G2; ++i) {
            const float av = fabsf(tmp[i]);
            if (av > amax) amax = av;
        }
        const float d = amax * (1.0f / 127.0f);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[ib].d = d;
        for (int i = 0; i < QK_E8G2; ++i) {
            int q = (int) roundf(tmp[i] * id);
            if (q >  127) q =  127;
            if (q < -127) q = -127;
            out[ib].qs[i] = (int8_t) q;
        }
    }
}

void ggml_vec_dot_e8g2_f32_wht(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_E8G2 == 0);

    const int nb = n / QK_E8G2;
    const block_e8g2    * GGML_RESTRICT x = (const block_e8g2    *) vx;
    const block_f32_wht * GGML_RESTRICT y = (const block_f32_wht *) vy;

    float sumf = 0.0f;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d) * y[ib].d * ggml_e8g2_cb_i8_scale;
        const uint16_t * qs = x[ib].qs;
        const int8_t * yp = y[ib].qs;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        for (int b = 0; b < 32; b += 4) {
            const uint16_t c0 = qs[b + 0];
            const uint16_t c1 = qs[b + 1];
            const uint16_t c2 = qs[b + 2];
            const uint16_t c3 = qs[b + 3];
            const int8x8_t w0 = vmul_s8(vld1_s8(ggml_e8g2_cb_i8[c0 & 0xFFu]), vld1_s8(ggml_e8g2_sgn_i8[c0 >> 8]));
            const int8x8_t w1 = vmul_s8(vld1_s8(ggml_e8g2_cb_i8[c1 & 0xFFu]), vld1_s8(ggml_e8g2_sgn_i8[c1 >> 8]));
            const int8x8_t w2 = vmul_s8(vld1_s8(ggml_e8g2_cb_i8[c2 & 0xFFu]), vld1_s8(ggml_e8g2_sgn_i8[c2 >> 8]));
            const int8x8_t w3 = vmul_s8(vld1_s8(ggml_e8g2_cb_i8[c3 & 0xFFu]), vld1_s8(ggml_e8g2_sgn_i8[c3 >> 8]));
            acc0 = vdotq_s32(acc0, vcombine_s8(w0, w1), vld1q_s8(yp + b * 8 +  0));
            acc1 = vdotq_s32(acc1, vcombine_s8(w2, w3), vld1q_s8(yp + b * 8 + 16));
        }
        sumf += d * (float) vaddvq_s32(vaddq_s32(acc0, acc1));
    }
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d) * y[ib].d * ggml_e8g2_cb_i8_scale;
        const uint16_t * qs = x[ib].qs;
        const int8_t * yp = y[ib].qs;
        __m256i acc = _mm256_setzero_si256();
        for (int b = 0; b < 32; b += 4) {
            const uint16_t c0 = qs[b + 0];
            const uint16_t c1 = qs[b + 1];
            const uint16_t c2 = qs[b + 2];
            const uint16_t c3 = qs[b + 3];
            // Load 4x8 unsigned-positive cb_i8 into 32 bytes, apply sign to y instead (since cb_i8 >= 0!)
            const __m128i cb01 = _mm_set_epi64x(*(const int64_t *) ggml_e8g2_cb_i8[c1 & 0xFFu], *(const int64_t *) ggml_e8g2_cb_i8[c0 & 0xFFu]);
            const __m128i cb23 = _mm_set_epi64x(*(const int64_t *) ggml_e8g2_cb_i8[c3 & 0xFFu], *(const int64_t *) ggml_e8g2_cb_i8[c2 & 0xFFu]);
            const __m128i sg01 = _mm_set_epi64x(*(const int64_t *) ggml_e8g2_sgn_i8[c1 >> 8],   *(const int64_t *) ggml_e8g2_sgn_i8[c0 >> 8]);
            const __m128i sg23 = _mm_set_epi64x(*(const int64_t *) ggml_e8g2_sgn_i8[c3 >> 8],   *(const int64_t *) ggml_e8g2_sgn_i8[c2 >> 8]);
            const __m256i cb32 = _mm256_inserti128_si256(_mm256_castsi128_si256(cb01), cb23, 1);
            const __m256i sg32 = _mm256_inserti128_si256(_mm256_castsi128_si256(sg01), sg23, 1);
            const __m256i y32  = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (yp + b * 8)), sg32);
            const __m256i p16  = _mm256_maddubs_epi16(cb32, y32);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
        }
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i s4 = _mm_add_epi32(lo, hi);
        __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
        __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
        sumf += d * (float) _mm_cvtsi128_si32(s1);
    }
#else
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d) * y[ib].d * ggml_e8g2_cb_i8_scale;
        const uint16_t * qs = x[ib].qs;
        const int8_t * yp = y[ib].qs;
        int32_t bsum = 0;
        for (int b = 0; b < 32; ++b) {
            const uint16_t code = qs[b];
            const int8_t * cb = ggml_e8g2_cb_i8[code & 0xFFu];
            const int8_t * sg = ggml_e8g2_sgn_i8[code >> 8];
            const int8_t * y8 = yp + b * 8;
            for (int j = 0; j < 8; ++j) {
                bsum += (int32_t) (cb[j] * sg[j]) * (int32_t) y8[j];
            }
        }
        sumf += d * (float) bsum;
    }
#endif
    *s = sumf;
}
"""
    replace_once(
        cpu_quants_c,
        "void quantize_row_ptq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {\n    quantize_row_ptq1_0_ref(x, y, k);\n}",
        "void quantize_row_ptq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {\n    quantize_row_ptq1_0_ref(x, y, k);\n}\n" + cpu_e8g2_impl,
        guard="ggml_vec_dot_e8g2_f32_wht",
    )

    cpu_c = repo / "ggml/src/ggml-cpu/ggml-cpu.c"
    replace_once(
        cpu_c,
        "    [GGML_TYPE_PTQ1_0] = {\n"
        "        .from_float               = quantize_row_ptq1_0,\n"
        "        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,\n"
        "        .vec_dot_type             = GGML_TYPE_Q8_0,\n"
        "        .nrows                    = 1,\n"
        "    },",
        "    [GGML_TYPE_E8G2] = {\n"
        "        .from_float               = quantize_row_e8g2,\n"
        "        .vec_dot                  = ggml_vec_dot_e8g2_f32_wht,\n"
        "        .vec_dot_type             = GGML_TYPE_F32_WHT,\n"
        "        .nrows                    = 1,\n"
        "    },\n"
        "    [GGML_TYPE_F32_WHT] = {\n"
        "        .from_float               = quantize_row_f32_wht,\n"
        "    },\n"
        "    [GGML_TYPE_PTQ1_0] = {\n"
        "        .from_float               = quantize_row_ptq1_0,\n"
        "        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,\n"
        "        .vec_dot_type             = GGML_TYPE_Q8_0,\n"
        "        .nrows                    = 1,\n"
        "    },",
        guard="[GGML_TYPE_E8G2]",
    )

    ops_cpp = repo / "ggml/src/ggml-cpu/ops.cpp"
    replace_all(
        ops_cpp,
        "        case GGML_TYPE_PTQ1_0:",
        "        case GGML_TYPE_PTQ1_0:\n        case GGML_TYPE_E8G2:",
        expected_min=7,
        guard="case GGML_TYPE_E8G2:",
    )

    # 7. include/llama.h, src/llama-model-loader.cpp, src/llama-quant.cpp, tools/quantize/quantize.cpp
    llama_h = repo / "include/llama.h"
    replace_once(
        llama_h,
        "        LLAMA_FTYPE_MOSTLY_F8_E4M3       = 42, // except 1d tensors",
        "        LLAMA_FTYPE_MOSTLY_F8_E4M3       = 42, // except 1d tensors\n"
        "        LLAMA_FTYPE_MOSTLY_E8G2          = 43, // except 1d tensors",
        guard="LLAMA_FTYPE_MOSTLY_E8G2",
    )

    loader_cpp = repo / "src/llama-model-loader.cpp"
    replace_once(
        loader_cpp,
        "        case LLAMA_FTYPE_MOSTLY_PTQ1_0:    name = LLAMA_FTYPE_PREFIX \"PTQ1_0 - 1.75 bpw ternary\"; break;",
        "        case LLAMA_FTYPE_MOSTLY_PTQ1_0:    name = LLAMA_FTYPE_PREFIX \"PTQ1_0 - 1.75 bpw ternary\"; break;\n"
        "        case LLAMA_FTYPE_MOSTLY_E8G2:      name = LLAMA_FTYPE_PREFIX \"E8G2 - 2.0625 bpw\"; break;",
        guard="LLAMA_FTYPE_MOSTLY_E8G2",
    )
    replace_once(
        loader_cpp,
        "            case GGML_TYPE_PTQ1_0:  ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;  break;",
        "            case GGML_TYPE_PTQ1_0:  ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;  break;\n"
        "            case GGML_TYPE_E8G2:    ftype = LLAMA_FTYPE_MOSTLY_E8G2;    break;",
        guard="case GGML_TYPE_E8G2:",
    )

    quant_cpp = repo / "src/llama-quant.cpp"
    replace_once(
        quant_cpp,
        "        case GGML_TYPE_PTQ1_0: return GGML_TYPE_Q4_0;",
        "        case GGML_TYPE_PTQ1_0:\n        case GGML_TYPE_E8G2:   return GGML_TYPE_Q4_0;",
        guard="case GGML_TYPE_E8G2:",
    )
    replace_once(
        quant_cpp,
        "            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS ||\n"
        "                     ftype == LLAMA_FTYPE_MOSTLY_IQ1_S   || ftype == LLAMA_FTYPE_MOSTLY_IQ2_S  || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M   ||\n"
        "                     ftype == LLAMA_FTYPE_MOSTLY_IQ1_M) {\n"
        "                new_type = GGML_TYPE_Q5_K;\n"
        "            }",
        "            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS ||\n"
        "                     ftype == LLAMA_FTYPE_MOSTLY_IQ1_S   || ftype == LLAMA_FTYPE_MOSTLY_IQ2_S  || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M   ||\n"
        "                     ftype == LLAMA_FTYPE_MOSTLY_IQ1_M   || ftype == LLAMA_FTYPE_MOSTLY_E8G2) {\n"
        "                new_type = GGML_TYPE_Q5_K;\n"
        "            }",
        guard="ftype == LLAMA_FTYPE_MOSTLY_IQ1_M   || ftype == LLAMA_FTYPE_MOSTLY_E8G2",
    )
    replace_once(
        quant_cpp,
        "            else if (ftype == LLAMA_FTYPE_MOSTLY_TQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_TQ2_0 || ftype == LLAMA_FTYPE_MOSTLY_Q2_0 ||\n"
        "                     ftype == LLAMA_FTYPE_MOSTLY_PTQ1_0) {\n"
        "                new_type = GGML_TYPE_Q4_K;\n"
        "            }",
        "            else if (ftype == LLAMA_FTYPE_MOSTLY_TQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_TQ2_0 || ftype == LLAMA_FTYPE_MOSTLY_Q2_0 ||\n"
        "                     ftype == LLAMA_FTYPE_MOSTLY_PTQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_E8G2) {\n"
        "                new_type = GGML_TYPE_Q4_K;\n"
        "            }",
        guard="ftype == LLAMA_FTYPE_MOSTLY_PTQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_E8G2",
    )
    replace_once(
        quant_cpp,
        "    } else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ1_S ||\n"
        "               ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M    || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M) {",
        "    } else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ1_S ||\n"
        "               ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M    || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M ||\n"
        "               ftype == LLAMA_FTYPE_MOSTLY_E8G2) {",
        guard="ftype == LLAMA_FTYPE_MOSTLY_IQ1_M ||\n               ftype == LLAMA_FTYPE_MOSTLY_E8G2",
    )
    replace_once(
        quant_cpp,
        "                           ftype == LLAMA_FTYPE_MOSTLY_IQ2_M   || ftype == LLAMA_FTYPE_MOSTLY_IQ1_S  || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M;",
        "                           ftype == LLAMA_FTYPE_MOSTLY_IQ2_M   || ftype == LLAMA_FTYPE_MOSTLY_IQ1_S  || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M ||\n"
        "                           ftype == LLAMA_FTYPE_MOSTLY_E8G2;",
        guard="ftype == LLAMA_FTYPE_MOSTLY_IQ1_M ||\n                           ftype == LLAMA_FTYPE_MOSTLY_E8G2;",
    )
    replace_once(
        quant_cpp,
        "        else if (qs.model.hparams.n_expert == 8 && category == TENSOR_CATEGORY_ATTENTION_K) { new_type = GGML_TYPE_Q4_K; }",
        "        else if (ftype == LLAMA_FTYPE_MOSTLY_E8G2 && qs.model.hparams.n_expert >= 8 && (category == TENSOR_CATEGORY_ATTENTION_Q || category == TENSOR_CATEGORY_ATTENTION_K || category == TENSOR_CATEGORY_ATTENTION_OUTPUT)) { new_type = GGML_TYPE_Q4_K; }\n"
        "        else if (qs.model.hparams.n_expert == 8 && category == TENSOR_CATEGORY_ATTENTION_K) { new_type = GGML_TYPE_Q4_K; }",
        guard="ftype == LLAMA_FTYPE_MOSTLY_E8G2 && qs.model.hparams.n_expert >= 8",
    )
    replace_once(
        quant_cpp,
        "        case LLAMA_FTYPE_MOSTLY_PTQ1_0:  return GGML_TYPE_PTQ1_0;",
        "        case LLAMA_FTYPE_MOSTLY_PTQ1_0:  return GGML_TYPE_PTQ1_0;\n"
        "        case LLAMA_FTYPE_MOSTLY_E8G2:    return GGML_TYPE_E8G2;",
        guard="case LLAMA_FTYPE_MOSTLY_E8G2:",
    )

    quantize_cli = repo / "tools/quantize/quantize.cpp"
    replace_once(
        quantize_cli,
        "    { \"PTQ1_0\",   LLAMA_FTYPE_MOSTLY_PTQ1_0,   \" 1.75 bpw ternarization (group 128)\", },",
        "    { \"PTQ1_0\",   LLAMA_FTYPE_MOSTLY_PTQ1_0,   \" 1.75 bpw ternarization (group 128)\", },\n"
        "    { \"E8G2\",     LLAMA_FTYPE_MOSTLY_E8G2,     \" 2.06 bpw FWHT-256 + 8D spherical VQ (zero-calib)\", },",
        guard="LLAMA_FTYPE_MOSTLY_E8G2",
    )

    # 8. tests/test-quantize-fns.cpp & tests/test-backend-ops.cpp
    test_qfns = repo / "tests/test-quantize-fns.cpp"
    replace_once(
        test_qfns,
        "constexpr float MAX_DOT_PRODUCT_ERROR_LOWBIT = 0.04f;",
        "constexpr float MAX_DOT_PRODUCT_ERROR_LOWBIT = 0.04f;\n"
        "constexpr float MAX_DOT_PRODUCT_ERROR_E8G2   = 0.06f;",
        guard="MAX_DOT_PRODUCT_ERROR_E8G2",
    )
    replace_once(
        test_qfns,
        "                type == GGML_TYPE_IQ2_S   ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :",
        "                type == GGML_TYPE_IQ2_S   ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :\n"
        "                type == GGML_TYPE_E8G2    ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :",
        guard="type == GGML_TYPE_E8G2    ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS",
    )
    replace_once(
        test_qfns,
        "                : type == GGML_TYPE_NVFP4\n"
        "                ? MAX_DOT_PRODUCT_ERROR_FP4",
        "                : type == GGML_TYPE_E8G2\n"
        "                ? MAX_DOT_PRODUCT_ERROR_E8G2\n"
        "                : type == GGML_TYPE_NVFP4\n"
        "                ? MAX_DOT_PRODUCT_ERROR_FP4",
        guard="MAX_DOT_PRODUCT_ERROR_E8G2\n                : type == GGML_TYPE_NVFP4",
    )

    test_ops = repo / "tests/test-backend-ops.cpp"
    replace_all(
        test_ops,
        "    GGML_TYPE_PTQ1_0,",
        "    GGML_TYPE_PTQ1_0,\n    GGML_TYPE_E8G2,",
        expected_min=2,
        guard="GGML_TYPE_E8G2",
    )

    # 13. Guard Linux MAP_POPULATE / MADV_WILLNEED for >8 GiB split GGUFs
    # (prevents trying to prefault 727 GB of offloaded MoE experts into RAM at boot
    # while preserving POSIX_FADV_SEQUENTIAL for contiguous 2.83 MB expert reads).
    llama_mmap = repo / "src/llama-mmap.cpp"
    if llama_mmap.exists():
        replace_once(
            llama_mmap,
            "        if (prefetch && lazy_ranges.empty()) { flags |= MAP_POPULATE; }",
            "        if (prefetch && lazy_ranges.empty() && file->size() < (8ULL << 30)) { flags |= MAP_POPULATE; }",
            guard="file->size() < (8ULL << 30)) { flags |= MAP_POPULATE;",
        )
        replace_once(
            llama_mmap,
            "        if (prefetch > 0) {\n"
            "            for (const auto & range : ranges_complement(lazy_ranges, std::min(file->size(), prefetch))) {",
            "        if (prefetch > 0 && file->size() < (8ULL << 30)) {\n"
            "            for (const auto & range : ranges_complement(lazy_ranges, std::min(file->size(), prefetch))) {",
            guard="prefetch > 0 && file->size() < (8ULL << 30)",
        )

    print("All core + CPU SIMD + quantizer + test patches applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
