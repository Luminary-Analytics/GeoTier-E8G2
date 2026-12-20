#!/usr/bin/env python3
"""Apply native GGML_TYPE_E8RM13 (1.6875 bpw, 54 B / 256w) core, quantizer, CPU SIMD, and gguf-py support to llama.cpp.

Idempotent patcher targeting llama.cpp already patched with apply_e8g2_core_cpu.py.
Reuses GGML_TYPE_F32_WHT (45) and ggml_e8g2_rht256_{fwd,inv} with ZERO activation-path duplication.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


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


def replace_all(path: Path, old: str, new: str, expected_min: int = 1, guard: str | None = None) -> None:
    text = path.read_text(encoding="utf-8")
    if guard and guard in text:
        print(f"[skip] {path} already contains {guard!r}")
        return
    count = text.count(old)
    if count < expected_min:
        raise RuntimeError(f"Expected >= {expected_min} occurrences in {path}, found {count} for:\n{old[:240]}")
    path.write_text(text.replace(old, new), encoding="utf-8")
    print(f"[ok]   {path} ({count} replacements)")


def apply(repo: Path) -> None:
    # 0. Copy ggml-e8rm13-cb.h into ggml/src/
    src_cb = Path(__file__).resolve().parent / "ggml-e8rm13-cb.h"
    if not src_cb.exists():
        raise FileNotFoundError(f"Missing {src_cb}")
    dst_cb = repo / "ggml/src/ggml-e8rm13-cb.h"
    shutil.copy2(src_cb, dst_cb)
    print(f"[ok]   copied {dst_cb}")

    # 1. ggml/include/ggml.h
    ggml_h = repo / "ggml/include/ggml.h"
    replace_once(
        ggml_h,
        "        GGML_TYPE_F32_WHT = 45, // internal FWHT-256 FP32 activation buffer for E8G2\n"
        "        GGML_TYPE_PTQ1_0  = 143, // ternary, group 128",
        "        GGML_TYPE_F32_WHT = 45, // internal FWHT-256 FP32 activation buffer for E8G2/E8RM13\n"
        "        GGML_TYPE_E8RM13  = 46, // 1.6875 bpw 8D spherical VQ + [8,5,2] sign group + RHT-256 (54 B / 256)\n"
        "        GGML_TYPE_PTQ1_0  = 143, // ternary, group 128",
        guard="GGML_TYPE_E8RM13",
    )
    replace_once(
        ggml_h,
        "        GGML_FTYPE_MOSTLY_E8G2    = 30, // except 1d tensors",
        "        GGML_FTYPE_MOSTLY_E8G2    = 30, // except 1d tensors\n"
        "        GGML_FTYPE_MOSTLY_E8RM13  = 31, // except 1d tensors",
        guard="GGML_FTYPE_MOSTLY_E8RM13",
    )

    # 2. ggml/src/ggml-common.h
    common_h = repo / "ggml/src/ggml-common.h"
    replace_once(
        common_h,
        "static_assert(sizeof(block_f32_wht) == sizeof(float) + QK_E8G2 * sizeof(int8_t), \"wrong f32_wht block size/padding\");",
        "static_assert(sizeof(block_f32_wht) == sizeof(float) + QK_E8G2 * sizeof(int8_t), \"wrong f32_wht block size/padding\");\n\n"
        "// 1.6875 bpw E8RM-13: RHT-256 + 32 x (5-bit [8,5,2] sign group + 8-bit universal signed 8D prototype)\n"
        "// Bit-planar warp layout (54 B / 256 weights = 1.6875 bpw, alignment 2, zero padding):\n"
        "//   d     [ 2 B]: FP16 block scale\n"
        "//   qs    [32 B]: 32 x uint8 prototype index c[0..31]\n"
        "//   hs_lo [16 B]: 32 x 4-bit low nibble of sign-group s[0..31]\n"
        "//   hs_hi [ 4 B]: 32 x 1-bit MSB (bit 4) of sign-group s[0..31]\n"
        "#define QK_E8RM13 256\n"
        "typedef struct {\n"
        "    ggml_half d;\n"
        "    uint8_t   qs[QK_E8RM13 / 8];\n"
        "    uint8_t   hs_lo[QK_E8RM13 / 16];\n"
        "    uint8_t   hs_hi[QK_E8RM13 / 64];\n"
        "} block_e8rm13;\n"
        "static_assert(sizeof(block_e8rm13) == sizeof(ggml_half) + (QK_E8RM13 / 8) + (QK_E8RM13 / 16) + (QK_E8RM13 / 64), \"wrong e8rm13 block size/padding\");",
        guard="block_e8rm13",
    )

    # 3. ggml/src/ggml-quants.h
    quants_h = repo / "ggml/src/ggml-quants.h"
    replace_once(
        quants_h,
        "GGML_API void quantize_row_e8g2_ref  (const float * GGML_RESTRICT x, block_e8g2   * GGML_RESTRICT y, int64_t k);",
        "GGML_API void quantize_row_e8g2_ref  (const float * GGML_RESTRICT x, block_e8g2   * GGML_RESTRICT y, int64_t k);\n"
        "GGML_API void quantize_row_e8rm13_ref(const float * GGML_RESTRICT x, block_e8rm13 * GGML_RESTRICT y, int64_t k);",
        guard="quantize_row_e8rm13_ref",
    )
    replace_once(
        quants_h,
        "GGML_API void dequantize_row_e8g2  (const block_e8g2   * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
        "GGML_API void dequantize_row_e8g2  (const block_e8g2   * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
        "GGML_API void dequantize_row_e8rm13(const block_e8rm13 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
        guard="dequantize_row_e8rm13",
    )
    replace_once(
        quants_h,
        "GGML_API size_t quantize_e8g2  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
        "GGML_API size_t quantize_e8g2  (const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
        "GGML_API size_t quantize_e8rm13(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
        guard="quantize_e8rm13",
    )

    # 4. ggml/src/ggml-quants.c
    quants_c = repo / "ggml/src/ggml-quants.c"
    replace_once(
        quants_c,
        "#include \"ggml-e8g2-cb.h\"",
        "#include \"ggml-e8g2-cb.h\"\n#include \"ggml-e8rm13-cb.h\"",
        guard="ggml-e8rm13-cb.h",
    )

    e8rm13_quants_impl = r"""
// ============================ E8RM-13 (1.6875 bpw RHT-256 + [8,5,2] sign group + 8D spherical VQ)

static inline float ggml_e8rm13_best_half4(float x0, float x1, float x2, float x3, int want_odd, int * out_s) {
    const float vals[4] = { x0, x1, x2, x3 };
    int s = 0;
    int par = 0;
    float tot = 0.0f;
    float min_a = FLT_MAX;
    int min_j = 0;
    for (int j = 0; j < 4; ++j) {
        const float v = vals[j];
        float av;
        if (v < 0.0f) {
            s |= (1 << j);
            par ^= 1;
            av = -v;
        } else {
            av = v;
        }
        tot += av;
        if (av < min_a) {
            min_a = av;
            min_j = j;
        }
    }
    if (par != want_odd) {
        tot -= 2.0f * min_a;
        s ^= (1 << min_j);
    }
    *out_s = s;
    return tot;
}

// Exact O(1) argmax over all 32 [8,5,2] sign masks = RM(1,3) U (RM(1,3) ^ 0x03)
static inline float ggml_e8rm13_best_sign32(const float p[8], int * out_s) {
    int s0, s1, s2, s3;
    const float t0 = ggml_e8rm13_best_half4( p[0] + p[4],  p[1] + p[5], p[2] + p[6], p[3] + p[7], 0, &s0);
    const float t1 = ggml_e8rm13_best_half4( p[0] - p[4],  p[1] - p[5], p[2] - p[6], p[3] - p[7], 1, &s1);
    const float t2 = ggml_e8rm13_best_half4(-p[0] + p[4], -p[1] + p[5], p[2] + p[6], p[3] + p[7], 0, &s2);
    const float t3 = ggml_e8rm13_best_half4(-p[0] - p[4], -p[1] - p[5], p[2] - p[6], p[3] - p[7], 1, &s3);

    float best_t = t0;
    int   best_s = s0;
    if (t1 > best_t) { best_t = t1; best_s = s1; }
    if (t2 > best_t) { best_t = t2; best_s = s2 | 16; }
    if (t3 > best_t) { best_t = t3; best_s = s3 | 16; }
    *out_s = best_s;
    return best_t;
}

static inline void ggml_e8rm13_find_best_codeword(const float z[8], uint8_t * out_c, uint8_t * out_s) {
    float best_score = -FLT_MAX;
    int   best_c     = 0;
    int   best_s     = 0;
    for (int c = 0; c < 256; ++c) {
        const float * cb = E8RM13_CB_F32[c];
        float p[8];
        p[0] = z[0] * cb[0];
        p[1] = z[1] * cb[1];
        p[2] = z[2] * cb[2];
        p[3] = z[3] * cb[3];
        p[4] = z[4] * cb[4];
        p[5] = z[5] * cb[5];
        p[6] = z[6] * cb[6];
        p[7] = z[7] * cb[7];
        int s = 0;
        const float score = ggml_e8rm13_best_sign32(p, &s) - E8RM13_CB_HALF_NORM2[c];
        if (score > best_score) {
            best_score = score;
            best_c = c;
            best_s = s;
        }
    }
    *out_c = (uint8_t) best_c;
    *out_s = (uint8_t) best_s;
}

static inline void ggml_e8rm13_pack_block_codes(block_e8rm13 * GGML_RESTRICT blk, const uint8_t cs[32], const uint8_t ss[32]) {
    memset(blk->hs_lo, 0, sizeof(blk->hs_lo));
    memset(blk->hs_hi, 0, sizeof(blk->hs_hi));
    for (int b = 0; b < 32; ++b) {
        blk->qs[b] = cs[b];
        const uint8_t s = ss[b];
        blk->hs_lo[b >> 1] |= (uint8_t) ((s & 0x0Fu) << ((b & 1) << 2));
        if (s & 0x10u) {
            blk->hs_hi[b >> 3] |= (uint8_t) (1u << (b & 7));
        }
    }
}

void quantize_row_e8rm13_ref(const float * GGML_RESTRICT x, block_e8rm13 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8RM13 == 0);
    const int64_t nb = k / QK_E8RM13;
    float wr[QK_E8RM13];

    for (int64_t ib = 0; ib < nb; ++ib) {
        memcpy(wr, x + ib * QK_E8RM13, QK_E8RM13 * sizeof(float));
        ggml_e8g2_rht256_fwd(wr);

        float sum_w2 = 0.0f;
        for (int i = 0; i < QK_E8RM13; ++i) {
            sum_w2 += wr[i] * wr[i];
        }
        if (sum_w2 <= 1e-24f) {
            memset(&y[ib], 0, sizeof(block_e8rm13));
            y[ib].d = GGML_FP32_TO_FP16(0.0f);
            continue;
        }

        const float inv_rms = 1.0f / sqrtf(sum_w2 * (1.0f / (float) QK_E8RM13));
        float sum_q2 = 0.0f;
        uint8_t cs[32];
        uint8_t ss[32];

        for (int b = 0; b < 32; ++b) {
            float z[8];
            const float * sub = wr + b * 8;
            for (int j = 0; j < 8; ++j) {
                z[j] = sub[j] * inv_rms;
            }
            uint8_t best_c = 0, best_s = 0;
            ggml_e8rm13_find_best_codeword(z, &best_c, &best_s);
            cs[b] = best_c;
            ss[b] = best_s;
            sum_q2 += 2.0f * E8RM13_CB_HALF_NORM2[best_c];
        }

        ggml_e8rm13_pack_block_codes(&y[ib], cs, ss);
        const float d = sqrtf(sum_w2 / (sum_q2 > 1e-24f ? sum_q2 : 1e-24f));
        y[ib].d = GGML_FP32_TO_FP16(d);
    }
}

void dequantize_row_e8rm13(const block_e8rm13 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8RM13 == 0);
    const int64_t nb = k / QK_E8RM13;

    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d);
        float * out = y + ib * QK_E8RM13;
        for (int b = 0; b < 32; ++b) {
            const uint8_t c = x[ib].qs[b];
            const uint8_t s_lo = (x[ib].hs_lo[b >> 1] >> ((b & 1) << 2)) & 0x0Fu;
            const uint8_t s_hi = (x[ib].hs_hi[b >> 3] >> (b & 7)) & 0x01u;
            const uint8_t s = s_lo | (uint8_t) (s_hi << 4);
            const uint8_t mask = E8RM13_SIGN_MASK[s];
            const float * cb = E8RM13_CB_F32[c];
            float * dst8 = out + b * 8;
            for (int j = 0; j < 8; ++j) {
                dst8[j] = ((mask & (1u << j)) ? -cb[j] : cb[j]) * d;
            }
        }
        ggml_e8g2_rht256_inv(out);
    }
}

static void ggml_e8rm13_project_u(const float u[QK_E8RM13], uint8_t cs[32], uint8_t ss[32], float q_rot[QK_E8RM13]) {
    float sum_u2 = 0.0f;
    for (int i = 0; i < QK_E8RM13; ++i) {
        sum_u2 += u[i] * u[i];
    }
    const float inv_scale = (sum_u2 > 1e-24f) ? (1.0f / sqrtf(sum_u2 * (1.0f / (float) QK_E8RM13))) : 0.0f;
    for (int b = 0; b < 32; ++b) {
        float z[8];
        const float * sub = u + b * 8;
        for (int j = 0; j < 8; ++j) {
            z[j] = sub[j] * inv_scale;
        }
        uint8_t best_c = 0, best_s = 0;
        ggml_e8rm13_find_best_codeword(z, &best_c, &best_s);
        cs[b] = best_c;
        ss[b] = best_s;
        const uint8_t mask = E8RM13_SIGN_MASK[best_s];
        const float * cb = E8RM13_CB_F32[best_c];
        float * qr = q_rot + b * 8;
        for (int j = 0; j < 8; ++j) {
            qr[j] = (mask & (1u << j)) ? -cb[j] : cb[j];
        }
    }
}

static void quantize_block_e8rm13_hessian(const float * GGML_RESTRICT w, const float * GGML_RESTRICT h, block_e8rm13 * GGML_RESTRICT out) {
    float sum_w2 = 0.0f;
    float h_max = 0.0f;
    for (int i = 0; i < QK_E8RM13; ++i) {
        sum_w2 += w[i] * w[i];
        if (h[i] > h_max) {
            h_max = h[i];
        }
    }
    if (sum_w2 <= 1e-24f) {
        memset(out, 0, sizeof(block_e8rm13));
        out->d = GGML_FP32_TO_FP16(0.0f);
        return;
    }
    if (h_max <= 1e-24f) {
        quantize_row_e8rm13_ref(w, out, QK_E8RM13);
        return;
    }

    float hw[QK_E8RM13];
    const float inv_hmax = 1.0f / h_max;
    for (int i = 0; i < QK_E8RM13; ++i) {
        float hi = h[i] * inv_hmax;
        hw[i] = hi > 1e-4f ? hi : 1e-4f;
    }

    float u[QK_E8RM13];
    memcpy(u, w, QK_E8RM13 * sizeof(float));
    ggml_e8g2_rht256_fwd(u);

    uint8_t best_cs[32], best_ss[32];
    float best_qrot[QK_E8RM13];
    float q_unit[QK_E8RM13];
    ggml_e8rm13_project_u(u, best_cs, best_ss, best_qrot);
    memcpy(q_unit, best_qrot, QK_E8RM13 * sizeof(float));
    ggml_e8g2_rht256_inv(q_unit);

    float num = 0.0f, den = 0.0f, q2 = 0.0f;
    for (int i = 0; i < QK_E8RM13; ++i) {
        num += hw[i] * w[i] * q_unit[i];
        den += hw[i] * q_unit[i] * q_unit[i];
        q2  += q_unit[i] * q_unit[i];
    }
    const float d_opt  = den > 1e-24f ? (num / den) : 0.0f;
    const float d_unsh = sqrtf(sum_w2 / (q2 > 1e-24f ? q2 : 1e-24f));
    ggml_half best_d16 = GGML_FP32_TO_FP16(0.75f * (d_opt > 1e-8f ? d_opt : 1e-8f) + 0.25f * d_unsh);
    float best_d = GGML_FP16_TO_FP32(best_d16);
    float best_loss = 0.0f;
    for (int i = 0; i < QK_E8RM13; ++i) {
        const float err = w[i] - best_d * q_unit[i];
        best_loss += hw[i] * err * err;
    }

    float cur_unit[QK_E8RM13];
    memcpy(cur_unit, q_unit, QK_E8RM13 * sizeof(float));
    float cur_qrot[QK_E8RM13];
    memcpy(cur_qrot, best_qrot, QK_E8RM13 * sizeof(float));
    float cur_d = best_d;

    float step = 0.65f;
    for (int iter = 0; iter < 3; ++iter) {
        float g[QK_E8RM13];
        for (int i = 0; i < QK_E8RM13; ++i) {
            g[i] = hw[i] * (cur_d * cur_unit[i] - w[i]);
        }
        ggml_e8g2_rht256_fwd(g);

        float u_cand[QK_E8RM13];
        for (int i = 0; i < QK_E8RM13; ++i) {
            u_cand[i] = cur_d * cur_qrot[i] - step * g[i];
        }
        uint8_t cs_cand[32], ss_cand[32];
        float qrot_cand[QK_E8RM13];
        ggml_e8rm13_project_u(u_cand, cs_cand, ss_cand, qrot_cand);

        float unit_cand[QK_E8RM13];
        memcpy(unit_cand, qrot_cand, QK_E8RM13 * sizeof(float));
        ggml_e8g2_rht256_inv(unit_cand);

        float c_num = 0.0f, c_den = 0.0f, c_q2 = 0.0f;
        for (int i = 0; i < QK_E8RM13; ++i) {
            c_num += hw[i] * w[i] * unit_cand[i];
            c_den += hw[i] * unit_cand[i] * unit_cand[i];
            c_q2  += unit_cand[i] * unit_cand[i];
        }
        const float cd_opt  = c_den > 1e-24f ? (c_num / c_den) : 0.0f;
        const float cd_unsh = sqrtf(sum_w2 / (c_q2 > 1e-24f ? c_q2 : 1e-24f));
        ggml_half d16_cand = GGML_FP32_TO_FP16(0.75f * (cd_opt > 1e-8f ? cd_opt : 1e-8f) + 0.25f * cd_unsh);
        float d_cand = GGML_FP16_TO_FP32(d16_cand);
        float loss_cand = 0.0f;
        for (int i = 0; i < QK_E8RM13; ++i) {
            const float err = w[i] - d_cand * unit_cand[i];
            loss_cand += hw[i] * err * err;
        }
        if (loss_cand < best_loss) {
            best_loss = loss_cand;
            best_d16  = d16_cand;
            best_d    = d_cand;
            memcpy(best_cs, cs_cand, sizeof(best_cs));
            memcpy(best_ss, ss_cand, sizeof(best_ss));
            memcpy(cur_qrot, qrot_cand, sizeof(cur_qrot));
            memcpy(cur_unit, unit_cand, sizeof(cur_unit));
            cur_d = d_cand;
        }
        step *= 0.85f;
    }

    out->d = best_d16;
    ggml_e8rm13_pack_block_codes(out, best_cs, best_ss);
}

size_t quantize_e8rm13(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    const size_t row_size = ggml_row_size(GGML_TYPE_E8RM13, n_per_row);
    const int64_t nb = n_per_row / QK_E8RM13;
    char * qrow = (char *) dst;
    if (quant_weights != NULL) {
        for (int64_t row = 0; row < nrow; ++row) {
            block_e8rm13 * blocks = (block_e8rm13 *) qrow;
            for (int64_t ib = 0; ib < nb; ++ib) {
                quantize_block_e8rm13_hessian(src + ib * QK_E8RM13, quant_weights + ib * QK_E8RM13, blocks + ib);
            }
            src  += n_per_row;
            qrow += row_size;
        }
    } else {
        for (int64_t row = 0; row < nrow; ++row) {
            quantize_row_e8rm13_ref(src, (block_e8rm13 *) qrow, n_per_row);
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
        e8rm13_quants_impl + "\nsize_t quantize_ptq1_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {",
        guard="quantize_row_e8rm13_ref",
    )
    replace_once(
        quants_c,
        "        case GGML_TYPE_E8G2:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_e8g2, data, nb);\n            } break;",
        "        case GGML_TYPE_E8G2:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_e8g2, data, nb);\n            } break;\n"
        "        case GGML_TYPE_E8RM13:\n            {\n                VALIDATE_ROW_DATA_D_F16_IMPL(block_e8rm13, data, nb);\n            } break;",
        guard="case GGML_TYPE_E8RM13:",
    )

    # 5. ggml/src/ggml.c
    ggml_c = repo / "ggml/src/ggml.c"
    replace_once(
        ggml_c,
        "    [GGML_TYPE_F32_WHT] = {\n"
        "        .type_name                = \"f32_wht\",\n"
        "        .blck_size                = QK_E8G2,\n"
        "        .type_size                = sizeof(block_f32_wht),\n"
        "        .is_quantized             = true,\n"
        "    },",
        "    [GGML_TYPE_F32_WHT] = {\n"
        "        .type_name                = \"f32_wht\",\n"
        "        .blck_size                = QK_E8G2,\n"
        "        .type_size                = sizeof(block_f32_wht),\n"
        "        .is_quantized             = true,\n"
        "    },\n"
        "    [GGML_TYPE_E8RM13] = {\n"
        "        .type_name                = \"e8rm13\",\n"
        "        .blck_size                = QK_E8RM13,\n"
        "        .type_size                = sizeof(block_e8rm13),\n"
        "        .is_quantized             = true,\n"
        "        .to_float                 = (ggml_to_float_t) dequantize_row_e8rm13,\n"
        "        .from_float_ref           = (ggml_from_float_t) quantize_row_e8rm13_ref,\n"
        "    },",
        guard="[GGML_TYPE_E8RM13]",
    )
    replace_once(
        ggml_c,
        "        case GGML_FTYPE_MOSTLY_E8G2:          wtype = GGML_TYPE_E8G2;    break;",
        "        case GGML_FTYPE_MOSTLY_E8G2:          wtype = GGML_TYPE_E8G2;    break;\n"
        "        case GGML_FTYPE_MOSTLY_E8RM13:        wtype = GGML_TYPE_E8RM13;  break;",
        guard="GGML_FTYPE_MOSTLY_E8RM13",
    )
    replace_once(
        ggml_c,
        "        case GGML_TYPE_E8G2:    result = quantize_e8g2   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
        "        case GGML_TYPE_E8G2:    result = quantize_e8g2   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
        "        case GGML_TYPE_E8RM13:  result = quantize_e8rm13 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
        guard="quantize_e8rm13 (",
    )

    # 6. ggml/src/ggml-cpu/quants.h & quants.c & ggml-cpu.c & ops.cpp
    cpu_quants_h = repo / "ggml/src/ggml-cpu/quants.h"
    replace_once(
        cpu_quants_h,
        "void quantize_row_f32_wht(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
        "void quantize_row_f32_wht(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
        "void quantize_row_e8rm13 (const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
        guard="quantize_row_e8rm13",
    )
    replace_once(
        cpu_quants_h,
        "void ggml_vec_dot_e8g2_f32_wht(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
        "void ggml_vec_dot_e8g2_f32_wht(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
        "void ggml_vec_dot_e8rm13_f32_wht(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
        guard="ggml_vec_dot_e8rm13_f32_wht",
    )

    cpu_quants_c = repo / "ggml/src/ggml-cpu/quants.c"
    replace_once(
        cpu_quants_c,
        "#include \"ggml-e8g2-cb.h\"",
        "#include \"ggml-e8g2-cb.h\"\n#include \"ggml-e8rm13-cb.h\"",
        guard="ggml-e8rm13-cb.h",
    )
    cpu_e8rm13_impl = r"""
void quantize_row_e8rm13(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_e8rm13_ref(x, (block_e8rm13 *) y, k);
}

void ggml_vec_dot_e8rm13_f32_wht(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_E8RM13 == 0);

    const int nb = n / QK_E8RM13;
    const block_e8rm13  * GGML_RESTRICT x = (const block_e8rm13  *) vx;
    const block_f32_wht * GGML_RESTRICT y = (const block_f32_wht *) vy;

    float sumf = 0.0f;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d) * y[ib].d * E8RM13_CB_I8_SCALE;
        const uint8_t * qs    = x[ib].qs;
        const uint8_t * hs_lo = x[ib].hs_lo;
        const uint8_t * hs_hi = x[ib].hs_hi;
        const int8_t  * yp    = y[ib].qs;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        for (int b = 0; b < 32; b += 4) {
            const uint8_t h01 = hs_lo[(b >> 1) + 0];
            const uint8_t h23 = hs_lo[(b >> 1) + 1];
            const uint8_t hi4 = (uint8_t) ((hs_hi[b >> 3] >> (b & 7)) & 0x0Fu);
            const uint8_t m0 = E8RM13_SIGN_MASK[(h01 & 0x0Fu) | ((hi4 & 1u) << 4)];
            const uint8_t m1 = E8RM13_SIGN_MASK[(h01 >> 4)    | ((hi4 & 2u) << 3)];
            const uint8_t m2 = E8RM13_SIGN_MASK[(h23 & 0x0Fu) | ((hi4 & 4u) << 2)];
            const uint8_t m3 = E8RM13_SIGN_MASK[(h23 >> 4)    | ((hi4 & 8u) << 1)];
            const int8x8_t w0 = vmul_s8(vld1_s8(E8RM13_CB_I8[qs[b + 0]]), vld1_s8(ggml_e8g2_sgn_i8[m0]));
            const int8x8_t w1 = vmul_s8(vld1_s8(E8RM13_CB_I8[qs[b + 1]]), vld1_s8(ggml_e8g2_sgn_i8[m1]));
            const int8x8_t w2 = vmul_s8(vld1_s8(E8RM13_CB_I8[qs[b + 2]]), vld1_s8(ggml_e8g2_sgn_i8[m2]));
            const int8x8_t w3 = vmul_s8(vld1_s8(E8RM13_CB_I8[qs[b + 3]]), vld1_s8(ggml_e8g2_sgn_i8[m3]));
            acc0 = vdotq_s32(acc0, vcombine_s8(w0, w1), vld1q_s8(yp + b * 8 +  0));
            acc1 = vdotq_s32(acc1, vcombine_s8(w2, w3), vld1q_s8(yp + b * 8 + 16));
        }
        sumf += d * (float) vaddvq_s32(vaddq_s32(acc0, acc1));
    }
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    for (int ib = 0; ib < nb; ++ib) {
        const float d = GGML_FP16_TO_FP32(x[ib].d) * y[ib].d * E8RM13_CB_I8_SCALE;
        const uint8_t * qs    = x[ib].qs;
        const uint8_t * hs_lo = x[ib].hs_lo;
        const uint8_t * hs_hi = x[ib].hs_hi;
        const int8_t  * yp    = y[ib].qs;
        __m256i acc = _mm256_setzero_si256();
        for (int b = 0; b < 32; b += 4) {
            const uint8_t h01 = hs_lo[(b >> 1) + 0];
            const uint8_t h23 = hs_lo[(b >> 1) + 1];
            const uint8_t hi4 = (uint8_t) ((hs_hi[b >> 3] >> (b & 7)) & 0x0Fu);
            const uint8_t m0 = E8RM13_SIGN_MASK[(h01 & 0x0Fu) | ((hi4 & 1u) << 4)];
            const uint8_t m1 = E8RM13_SIGN_MASK[(h01 >> 4)    | ((hi4 & 2u) << 3)];
            const uint8_t m2 = E8RM13_SIGN_MASK[(h23 & 0x0Fu) | ((hi4 & 4u) << 2)];
            const uint8_t m3 = E8RM13_SIGN_MASK[(h23 >> 4)    | ((hi4 & 8u) << 1)];
            const __m128i cb01 = _mm_set_epi64x(*(const int64_t *) E8RM13_CB_I8[qs[b + 1]], *(const int64_t *) E8RM13_CB_I8[qs[b + 0]]);
            const __m128i cb23 = _mm_set_epi64x(*(const int64_t *) E8RM13_CB_I8[qs[b + 3]], *(const int64_t *) E8RM13_CB_I8[qs[b + 2]]);
            const __m128i sg01 = _mm_set_epi64x(*(const int64_t *) ggml_e8g2_sgn_i8[m1],    *(const int64_t *) ggml_e8g2_sgn_i8[m0]);
            const __m128i sg23 = _mm_set_epi64x(*(const int64_t *) ggml_e8g2_sgn_i8[m3],    *(const int64_t *) ggml_e8g2_sgn_i8[m2]);
            const __m256i cb32 = _mm256_inserti128_si256(_mm256_castsi128_si256(cb01), cb23, 1);
            const __m256i sg32 = _mm256_inserti128_si256(_mm256_castsi128_si256(sg01), sg23, 1);
            const __m256i w32  = _mm256_sign_epi8(cb32, sg32);
            const __m256i aw32 = _mm256_abs_epi8(w32);
            const __m256i sy32 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (yp + b * 8)), w32);
            const __m256i p16  = _mm256_maddubs_epi16(aw32, sy32);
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
        const float d = GGML_FP16_TO_FP32(x[ib].d) * y[ib].d * E8RM13_CB_I8_SCALE;
        const uint8_t * qs    = x[ib].qs;
        const uint8_t * hs_lo = x[ib].hs_lo;
        const uint8_t * hs_hi = x[ib].hs_hi;
        const int8_t  * yp    = y[ib].qs;
        int32_t bsum = 0;
        for (int b = 0; b < 32; ++b) {
            const uint8_t s_lo = (hs_lo[b >> 1] >> ((b & 1) << 2)) & 0x0Fu;
            const uint8_t s_hi = (hs_hi[b >> 3] >> (b & 7)) & 0x01u;
            const uint8_t mask = E8RM13_SIGN_MASK[s_lo | (uint8_t) (s_hi << 4)];
            const int8_t * cb = E8RM13_CB_I8[qs[b]];
            const int8_t * sg = ggml_e8g2_sgn_i8[mask];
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
        "void quantize_row_e8g2(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {\n    quantize_row_e8g2_ref(x, (block_e8g2 *) y, k);\n}",
        "void quantize_row_e8g2(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {\n    quantize_row_e8g2_ref(x, (block_e8g2 *) y, k);\n}\n" + cpu_e8rm13_impl,
        guard="ggml_vec_dot_e8rm13_f32_wht",
    )

    cpu_c = repo / "ggml/src/ggml-cpu/ggml-cpu.c"
    replace_once(
        cpu_c,
        "    [GGML_TYPE_F32_WHT] = {\n"
        "        .from_float               = quantize_row_f32_wht,\n"
        "    },",
        "    [GGML_TYPE_F32_WHT] = {\n"
        "        .from_float               = quantize_row_f32_wht,\n"
        "    },\n"
        "    [GGML_TYPE_E8RM13] = {\n"
        "        .from_float               = quantize_row_e8rm13,\n"
        "        .vec_dot                  = ggml_vec_dot_e8rm13_f32_wht,\n"
        "        .vec_dot_type             = GGML_TYPE_F32_WHT,\n"
        "        .nrows                    = 1,\n"
        "    },",
        guard="[GGML_TYPE_E8RM13]",
    )

    ops_cpp = repo / "ggml/src/ggml-cpu/ops.cpp"
    replace_all(
        ops_cpp,
        "        case GGML_TYPE_E8G2:",
        "        case GGML_TYPE_E8G2:\n        case GGML_TYPE_E8RM13:",
        expected_min=7,
        guard="case GGML_TYPE_E8RM13:",
    )

    # 7. include/llama.h, src/llama-model-loader.cpp, src/llama-quant.cpp, tools/quantize/quantize.cpp
    llama_h = repo / "include/llama.h"
    replace_once(
        llama_h,
        "        LLAMA_FTYPE_MOSTLY_E8G2          = 43, // except 1d tensors",
        "        LLAMA_FTYPE_MOSTLY_E8G2          = 43, // except 1d tensors\n"
        "        LLAMA_FTYPE_MOSTLY_E8RM13        = 44, // except 1d tensors",
        guard="LLAMA_FTYPE_MOSTLY_E8RM13",
    )

    loader_cpp = repo / "src/llama-model-loader.cpp"
    replace_once(
        loader_cpp,
        "        case LLAMA_FTYPE_MOSTLY_E8G2:      name = LLAMA_FTYPE_PREFIX \"E8G2 - 2.0625 bpw\"; break;",
        "        case LLAMA_FTYPE_MOSTLY_E8G2:      name = LLAMA_FTYPE_PREFIX \"E8G2 - 2.0625 bpw\"; break;\n"
        "        case LLAMA_FTYPE_MOSTLY_E8RM13:    name = LLAMA_FTYPE_PREFIX \"E8RM13 - 1.6875 bpw\"; break;",
        guard="LLAMA_FTYPE_MOSTLY_E8RM13",
    )
    replace_once(
        loader_cpp,
        "            case GGML_TYPE_E8G2:    ftype = LLAMA_FTYPE_MOSTLY_E8G2;    break;",
        "            case GGML_TYPE_E8G2:    ftype = LLAMA_FTYPE_MOSTLY_E8G2;    break;\n"
        "            case GGML_TYPE_E8RM13:  ftype = LLAMA_FTYPE_MOSTLY_E8RM13;  break;",
        guard="case GGML_TYPE_E8RM13:",
    )

    quant_cpp = repo / "src/llama-quant.cpp"
    replace_once(
        quant_cpp,
        "        case GGML_TYPE_E8G2:   return GGML_TYPE_Q4_0;",
        "        case GGML_TYPE_E8G2:\n        case GGML_TYPE_E8RM13: return GGML_TYPE_Q4_0;",
        guard="case GGML_TYPE_E8RM13:",
    )
    replace_once(
        quant_cpp,
        "ftype == LLAMA_FTYPE_MOSTLY_IQ1_M   || ftype == LLAMA_FTYPE_MOSTLY_E8G2)",
        "ftype == LLAMA_FTYPE_MOSTLY_IQ1_M   || ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13)",
        guard="LLAMA_FTYPE_MOSTLY_IQ1_M   || ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13",
    )
    replace_once(
        quant_cpp,
        "ftype == LLAMA_FTYPE_MOSTLY_PTQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_E8G2)",
        "ftype == LLAMA_FTYPE_MOSTLY_PTQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13)",
        guard="LLAMA_FTYPE_MOSTLY_PTQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13",
    )
    replace_once(
        quant_cpp,
        "               ftype == LLAMA_FTYPE_MOSTLY_E8G2) {",
        "               ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13) {",
        guard="               ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13) {",
    )
    replace_once(
        quant_cpp,
        "                           ftype == LLAMA_FTYPE_MOSTLY_E8G2;",
        "                           ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13;",
        guard="ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13;",
    )
    replace_once(
        quant_cpp,
        "        else if (ftype == LLAMA_FTYPE_MOSTLY_E8G2 && qs.model.hparams.n_expert >= 8 && (category == TENSOR_CATEGORY_ATTENTION_Q || category == TENSOR_CATEGORY_ATTENTION_K || category == TENSOR_CATEGORY_ATTENTION_OUTPUT)) { new_type = GGML_TYPE_Q4_K; }",
        "        else if ((ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13) && qs.model.hparams.n_expert >= 8 && (category == TENSOR_CATEGORY_ATTENTION_Q || category == TENSOR_CATEGORY_ATTENTION_K || category == TENSOR_CATEGORY_ATTENTION_OUTPUT)) { new_type = GGML_TYPE_Q4_K; }",
        guard="(ftype == LLAMA_FTYPE_MOSTLY_E8G2 || ftype == LLAMA_FTYPE_MOSTLY_E8RM13)",
    )
    replace_once(
        quant_cpp,
        "        case LLAMA_FTYPE_MOSTLY_E8G2:    return GGML_TYPE_E8G2;",
        "        case LLAMA_FTYPE_MOSTLY_E8G2:    return GGML_TYPE_E8G2;\n"
        "        case LLAMA_FTYPE_MOSTLY_E8RM13:  return GGML_TYPE_E8RM13;",
        guard="case LLAMA_FTYPE_MOSTLY_E8RM13:",
    )

    quantize_cli = repo / "tools/quantize/quantize.cpp"
    replace_once(
        quantize_cli,
        "    { \"E8G2\",     LLAMA_FTYPE_MOSTLY_E8G2,     \" 2.06 bpw FWHT-256 + 8D spherical VQ (zero-calib)\", },",
        "    { \"E8G2\",     LLAMA_FTYPE_MOSTLY_E8G2,     \" 2.06 bpw FWHT-256 + 8D spherical VQ (zero-calib)\", },\n"
        "    { \"E8RM13\",   LLAMA_FTYPE_MOSTLY_E8RM13,   \" 1.69 bpw RHT-256 + [8,5,2] sign-group 8D VQ (zero-calib)\", },",
        guard="LLAMA_FTYPE_MOSTLY_E8RM13",
    )

    # 8. tests/test-quantize-fns.cpp & tests/test-backend-ops.cpp
    test_qfns = repo / "tests/test-quantize-fns.cpp"
    replace_once(
        test_qfns,
        "constexpr float MAX_DOT_PRODUCT_ERROR_E8G2   = 0.06f;",
        "constexpr float MAX_DOT_PRODUCT_ERROR_E8G2   = 0.06f;\n"
        "constexpr float MAX_DOT_PRODUCT_ERROR_E8RM13 = 0.08f;",
        guard="MAX_DOT_PRODUCT_ERROR_E8RM13",
    )
    replace_once(
        test_qfns,
        "                type == GGML_TYPE_E8G2    ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :",
        "                type == GGML_TYPE_E8G2    ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :\n"
        "                type == GGML_TYPE_E8RM13  ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :",
        guard="type == GGML_TYPE_E8RM13",
    )
    replace_once(
        test_qfns,
        "                : type == GGML_TYPE_E8G2\n"
        "                ? MAX_DOT_PRODUCT_ERROR_E8G2",
        "                : type == GGML_TYPE_E8G2\n"
        "                ? MAX_DOT_PRODUCT_ERROR_E8G2\n"
        "                : type == GGML_TYPE_E8RM13\n"
        "                ? MAX_DOT_PRODUCT_ERROR_E8RM13",
        guard="MAX_DOT_PRODUCT_ERROR_E8RM13\n                : type == GGML_TYPE_NVFP4",
    )

    test_ops = repo / "tests/test-backend-ops.cpp"
    replace_all(
        test_ops,
        "    GGML_TYPE_E8G2,",
        "    GGML_TYPE_E8G2,\n    GGML_TYPE_E8RM13,",
        expected_min=2,
        guard="GGML_TYPE_E8RM13",
    )

    # 9. gguf-py/gguf/constants.py & gguf-py/gguf/quants.py
    constants_py = repo / "gguf-py/gguf/constants.py"
    replace_once(
        constants_py,
        "    F32_WHT = 45\n",
        "    F32_WHT = 45\n    E8RM13  = 46\n",
        guard="E8RM13  = 46",
    )
    replace_once(
        constants_py,
        "    MOSTLY_E8G2          = 43  # except 1d tensors\n",
        "    MOSTLY_E8G2          = 43  # except 1d tensors\n"
        "    MOSTLY_E8RM13        = 44  # except 1d tensors\n",
        guard="MOSTLY_E8RM13        = 44",
    )
    replace_once(
        constants_py,
        "    GGMLQuantizationType.F32_WHT: (256, 4 + 256),\n",
        "    GGMLQuantizationType.F32_WHT: (256, 4 + 256),\n"
        "    GGMLQuantizationType.E8RM13:  (256, 2 + 32 + 16 + 4),\n",
        guard="GGMLQuantizationType.E8RM13:",
    )

    quants_py = repo / "gguf-py/gguf/quants.py"
    replace_once(
        quants_py,
        "    GGMLQuantizationType.F32_WHT: ((0, np.uint32),),                                  # d\n",
        "    GGMLQuantizationType.F32_WHT: ((0, np.uint32),),                                  # d\n"
        "    GGMLQuantizationType.E8RM13:  ((0, np.uint16),),                                  # d (qs/hs_lo/hs_hi are uint8)\n",
        guard="GGMLQuantizationType.E8RM13:",
    )

    print("All E8RM-13 core + CPU SIMD + quantizer + gguf-py + test patches applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
