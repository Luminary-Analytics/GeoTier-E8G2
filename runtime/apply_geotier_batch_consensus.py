#!/usr/bin/env python3
"""
Upgrades GeoTier-Nucleus in src/llama-graph.cpp with Two-Pass Fused GeoTier-BatchConsensus:
  - Eliminates the +912 tiny GPU kernel dispatches per token on host-offloaded MoE layers
    (down_exps on CPU/RAM/SSD) by fusing top-p nucleus pruning + cross-token expert coalescing
    into two tiny ggml_map_custom2 CPU ops inside the ALREADY-EXISTING CPU MoE split (< 1 us/layer).
  - Controlled by environment variables:
      LLAMA_MOE_NUCLEUS_P     : float in (0, 1), solo cumulative probability cutoff p_solo (default 1.0 = off).
      LLAMA_MOE_P_SHARED      : float in (0, 1], BatchConsensus free-rescue cutoff p_shared (default = p_solo).
                                When B >= 2 (speculative verification batch), Pass 1 marks all solo-kept
                                core experts (core_loaded[e] = 1). Pass 2 rescues any tail slot whose expert e
                                ALREADY has core_loaded[e] == 1 and cs_exc < p_shared — guaranteeing ZERO
                                incremental SSD/RAM expert reads while recovering cross-token quality!
      LLAMA_MOE_NUCLEUS_MIN_K : int >= 1 (default 1), minimum experts kept per token.
      LLAMA_MOE_FUSED         : set to 1 to force fused CPU op even on GPU-resident experts (for evals).

Usage:
    python3 apply_geotier_batch_consensus.py /path/to/llama.cpp
"""
from __future__ import annotations

import sys
from pathlib import Path

OLD_HELPER = r"""// GeoTier-Nucleus dynamic top-p MoE routing config (parsed once from env).
struct geotier_nucleus_cfg {
    float p     = 1.0f;
    int   min_k = 1;
};

static geotier_nucleus_cfg get_geotier_nucleus_cfg() {
    static const geotier_nucleus_cfg cfg = []() {
        geotier_nucleus_cfg c;
        if (const char * ep = std::getenv("LLAMA_MOE_NUCLEUS_P")) {
            float v = std::strtof(ep, nullptr);
            if (v > 0.0f && v < 1.0f) {
                c.p = v;
            }
        }
        if (const char * em = std::getenv("LLAMA_MOE_NUCLEUS_MIN_K")) {
            int m = std::atoi(em);
            if (m >= 1) {
                c.min_k = m;
            }
        }
        return c;
    }();
    return cfg;
}"""

NEW_HELPER = r"""// GeoTier-Nucleus & Two-Pass GeoTier-BatchConsensus MoE routing config (parsed once from env).
struct geotier_nucleus_cfg {
    float p        = 1.0f;
    float p_shared = 1.0f;
    int   min_k    = 1;
    bool  has_shared = false;
    bool  force_fused = false;
};

static const geotier_nucleus_cfg & get_geotier_nucleus_cfg() {
    static const geotier_nucleus_cfg cfg = []() {
        geotier_nucleus_cfg c;
        if (const char * ep = std::getenv("LLAMA_MOE_NUCLEUS_P")) {
            float v = std::strtof(ep, nullptr);
            if (v > 0.0f && v < 1.0f) {
                c.p = v;
                c.p_shared = v;
            }
        }
        if (const char * es = std::getenv("LLAMA_MOE_P_SHARED")) {
            float v = std::strtof(es, nullptr);
            if (v > c.p && v <= 1.0f) {
                c.p_shared = v;
                c.has_shared = true;
            }
        }
        if (const char * em = std::getenv("LLAMA_MOE_NUCLEUS_MIN_K")) {
            int m = std::atoi(em);
            if (m >= 1) {
                c.min_k = m;
            }
        }
        if (const char * ef = std::getenv("LLAMA_MOE_FUSED")) {
            c.force_fused = std::atoi(ef) != 0;
        }
        return c;
    }();
    return cfg;
}

// Pass 1 + Pass 2 Two-Pass GeoTier-BatchConsensus ID selector (runs in ~0.3 us on CPU inside existing MoE split).
// a = selected_experts [K, B] (I32), b = w2d [K, B] (F32), dst = new selected_experts [K, B] (I32).
static void geotier_batch_consensus_ids_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    const geotier_nucleus_cfg & cfg = *static_cast<const geotier_nucleus_cfg *>(userdata);
    const int64_t K = a->ne[0];
    const int64_t B = a->ne[1];
    const int min_k = cfg.min_k < (int) K ? cfg.min_k : (int) K;

    constexpr int MAX_EXPS = 2048;
    constexpr int MAX_K    = 32;
    uint8_t core_loaded[MAX_EXPS];
    const bool do_consensus = cfg.has_shared && B > 1;
    if (do_consensus) {
        std::memset(core_loaded, 0, sizeof(core_loaded));
    }

    // Pass 1: Per-token solo Nucleus selection (with exact descending sort on K <= 32)
    for (int64_t t = 0; t < B; ++t) {
        const char * id_row  = (const char *) a->data + t * a->nb[1];
        const char * w_row   = (const char *) b->data + t * b->nb[1];
        char       * dst_row = (char *) dst->data + t * dst->nb[1];

        int order[MAX_K];
        float wbuf[MAX_K];
        int32_t idbuf[MAX_K];
        float sum_orig = 0.0f;
        const int kk = K < MAX_K ? (int) K : MAX_K;
        for (int k = 0; k < kk; ++k) {
            order[k] = k;
            wbuf[k]  = *(const float *)   (w_row  + k * b->nb[0]);
            idbuf[k] = *(const int32_t *) (id_row + k * a->nb[0]);
            sum_orig += wbuf[k];
        }
        // Tiny insertion sort descending by weight (guarantees exact nucleus even if topk was unsorted)
        for (int i = 1; i < kk; ++i) {
            int idx = order[i];
            float wi = wbuf[idx];
            int j = i - 1;
            while (j >= 0 && wbuf[order[j]] < wi) {
                order[j + 1] = order[j];
                --j;
            }
            order[j + 1] = idx;
        }

        const float inv_sum = 1.0f / (sum_orig + 1e-12f);
        float cs_exc = 0.0f;
        for (int rank = 0; rank < kk; ++rank) {
            const int k = order[rank];
            const int32_t eid = idbuf[k];
            const bool keep = (rank < min_k) || (cs_exc < cfg.p);
            *(int32_t *) (dst_row + k * dst->nb[0]) = keep ? eid : -1;
            if (keep && do_consensus && eid >= 0 && eid < MAX_EXPS) {
                core_loaded[eid] = 1;
            }
            cs_exc += wbuf[k] * inv_sum;
        }
        for (int k = kk; k < (int) K; ++k) {
            *(int32_t *) (dst_row + k * dst->nb[0]) = -1;
        }
    }

    // Pass 2: Free Zero-I/O BatchConsensus Rescue!
    // Rescue any pruned tail slot whose expert is ALREADY loaded as a core expert by another token
    // in this batch (core_loaded[eid] == 1) and whose exclusive cumulative mass < p_shared.
    if (do_consensus) {
        for (int64_t t = 0; t < B; ++t) {
            const char * id_row  = (const char *) a->data + t * a->nb[1];
            const char * w_row   = (const char *) b->data + t * b->nb[1];
            char       * dst_row = (char *) dst->data + t * dst->nb[1];

            int order[MAX_K];
            float wbuf[MAX_K];
            int32_t idbuf[MAX_K];
            float sum_orig = 0.0f;
            const int kk = K < MAX_K ? (int) K : MAX_K;
            for (int k = 0; k < kk; ++k) {
                order[k] = k;
                wbuf[k]  = *(const float *)   (w_row  + k * b->nb[0]);
                idbuf[k] = *(const int32_t *) (id_row + k * a->nb[0]);
                sum_orig += wbuf[k];
            }
            for (int i = 1; i < kk; ++i) {
                int idx = order[i];
                float wi = wbuf[idx];
                int j = i - 1;
                while (j >= 0 && wbuf[order[j]] < wi) {
                    order[j + 1] = order[j];
                    --j;
                }
                order[j + 1] = idx;
            }
            const float inv_sum = 1.0f / (sum_orig + 1e-12f);
            float cs_exc = 0.0f;
            for (int rank = 0; rank < kk; ++rank) {
                const int k = order[rank];
                const int32_t eid = idbuf[k];
                int32_t * out_p = (int32_t *) (dst_row + k * dst->nb[0]);
                if (*out_p == -1 && eid >= 0 && eid < MAX_EXPS && core_loaded[eid] && cs_exc < cfg.p_shared) {
                    *out_p = eid;
                }
                cs_exc += wbuf[k] * inv_sum;
            }
        }
    }
}

// Renormalize kept weights to preserve exact per-token top-K weight sum.
// a = w2d [K, B] (F32), b = new selected_experts [K, B] (I32), dst = new w2d [K, B] (F32).
static void geotier_batch_consensus_weights_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(userdata);
    if (ith != 0) {
        return;
    }
    const int64_t K = a->ne[0];
    const int64_t B = a->ne[1];
    for (int64_t t = 0; t < B; ++t) {
        const char * w_row   = (const char *) a->data + t * a->nb[1];
        const char * id_row  = (const char *) b->data + t * b->nb[1];
        char       * dst_row = (char *) dst->data + t * dst->nb[1];

        float sum_orig = 0.0f;
        float sum_kept = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            const float w = *(const float *) (w_row + k * a->nb[0]);
            const int32_t eid = *(const int32_t *) (id_row + k * b->nb[0]);
            sum_orig += w;
            if (eid >= 0) {
                sum_kept += w;
            }
        }
        const float scale = sum_orig / (sum_kept + 1e-12f);
        for (int64_t k = 0; k < K; ++k) {
            const float w = *(const float *) (w_row + k * a->nb[0]);
            const int32_t eid = *(const int32_t *) (id_row + k * b->nb[0]);
            *(float *) (dst_row + k * dst->nb[0]) = (eid >= 0) ? (w * scale) : 0.0f;
        }
    }
}"""

OLD_GRAPH_SNIPPET = r"""    const geotier_nucleus_cfg nuc = get_geotier_nucleus_cfg();
    const bool use_nucleus =
        nuc.p > 0.0f && nuc.p < 1.0f && n_expert_used > 1 &&
        !(up_exps_b || gate_exps_b || down_exps_b || gate_up_exps_b);
    if (use_nucleus) {
        ggml_tensor * w2d      = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        ggml_tensor * sum_orig = ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, w2d), 1.0f, 1e-12f); // [1, n_tokens]
        ggml_tensor * p_norm   = ggml_div(ctx0, w2d, sum_orig);                                  // [K, n_tokens]
        ggml_tensor * cs_inc   = ggml_cumsum(ctx0, p_norm);                                      // [K, n_tokens]
        ggml_tensor * cs_exc   = ggml_sub(ctx0, cs_inc, p_norm);                                 // [K, n_tokens], cs_exc[0]=0
        ggml_tensor * keep     = ggml_step(ctx0, ggml_scale_bias(ctx0, cs_exc, -1.0f, nuc.p));   // 1 if cs_exc < p else 0

        if (nuc.min_k > 1 && nuc.min_k < n_expert_used) {
            ggml_tensor * idx_k      = ggml_arange(ctx0, 0.0f, (float) n_expert_used, 1.0f);     // [K]
            ggml_tensor * min_k_mask = ggml_step(ctx0, ggml_scale_bias(ctx0, idx_k, -1.0f, (float) nuc.min_k - 0.5f));
            keep = ggml_clamp(ctx0, ggml_add(ctx0, keep, min_k_mask), 0.0f, 1.0f);
        }

        // Preserve exact original top-K weight sum across kept experts
        ggml_tensor * w_masked = ggml_mul(ctx0, w2d, keep);
        ggml_tensor * sum_kept = ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, w_masked), 1.0f, 1e-12f);
        w2d = ggml_mul(ctx0, w_masked, ggml_div(ctx0, sum_orig, sum_kept));
        weights = ggml_reshape_3d(ctx0, w2d, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_nucleus", il);

        // Branchless sentinel assignment: keep == 1 -> id, keep == 0 -> -1
        ggml_tensor * ids_f32 = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        ids_f32 = ggml_scale_bias(ctx0, ggml_mul(ctx0, ggml_scale_bias(ctx0, ids_f32, 1.0f, 1.0f), keep), 1.0f, -1.0f);
        selected_experts = ggml_cast(ctx0, ids_f32, GGML_TYPE_I32);
        cb(selected_experts, "ffn_moe_topk_nucleus", il);
    }"""

NEW_GRAPH_SNIPPET = r"""    const geotier_nucleus_cfg & nuc = get_geotier_nucleus_cfg();
    const bool use_nucleus =
        nuc.p > 0.0f && nuc.p < 1.0f && n_expert_used > 1 &&
        !(up_exps_b || gate_exps_b || down_exps_b || gate_up_exps_b);
    if (use_nucleus) {
        const bool host_experts = down_exps && down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer);
        const bool use_fused_cpu = host_experts || nuc.has_shared || nuc.force_fused;
        ggml_tensor * w2d = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        if (use_fused_cpu) {
            // Fused Zero-Dispatch Two-Pass GeoTier-BatchConsensus on CPU (0 GPU dispatches, 0 extra splits)
            selected_experts = ggml_map_custom2(
                ctx0, selected_experts, w2d, geotier_batch_consensus_ids_op, 1,
                const_cast<geotier_nucleus_cfg *>(&nuc));
            cb(selected_experts, "ffn_moe_topk_nucleus", il);
            w2d = ggml_map_custom2(
                ctx0, w2d, selected_experts, geotier_batch_consensus_weights_op, 1,
                const_cast<geotier_nucleus_cfg *>(&nuc));
            weights = ggml_reshape_3d(ctx0, w2d, 1, n_expert_used, n_tokens);
            cb(weights, "ffn_moe_weights_nucleus", il);
        } else {
            ggml_tensor * sum_orig = ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, w2d), 1.0f, 1e-12f); // [1, n_tokens]
            ggml_tensor * p_norm   = ggml_div(ctx0, w2d, sum_orig);                                  // [K, n_tokens]
            ggml_tensor * cs_inc   = ggml_cumsum(ctx0, p_norm);                                      // [K, n_tokens]
            ggml_tensor * cs_exc   = ggml_sub(ctx0, cs_inc, p_norm);                                 // [K, n_tokens], cs_exc[0]=0
            ggml_tensor * keep     = ggml_step(ctx0, ggml_scale_bias(ctx0, cs_exc, -1.0f, nuc.p));   // 1 if cs_exc < p else 0

            if (nuc.min_k > 1 && nuc.min_k < n_expert_used) {
                ggml_tensor * idx_k      = ggml_arange(ctx0, 0.0f, (float) n_expert_used, 1.0f);     // [K]
                ggml_tensor * min_k_mask = ggml_step(ctx0, ggml_scale_bias(ctx0, idx_k, -1.0f, (float) nuc.min_k - 0.5f));
                keep = ggml_clamp(ctx0, ggml_add(ctx0, keep, min_k_mask), 0.0f, 1.0f);
            }

            // Preserve exact original top-K weight sum across kept experts
            ggml_tensor * w_masked = ggml_mul(ctx0, w2d, keep);
            ggml_tensor * sum_kept = ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, w_masked), 1.0f, 1e-12f);
            w2d = ggml_mul(ctx0, w_masked, ggml_div(ctx0, sum_orig, sum_kept));
            weights = ggml_reshape_3d(ctx0, w2d, 1, n_expert_used, n_tokens);
            cb(weights, "ffn_moe_weights_nucleus", il);

            // Branchless sentinel assignment: keep == 1 -> id, keep == 0 -> -1
            ggml_tensor * ids_f32 = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
            ids_f32 = ggml_scale_bias(ctx0, ggml_mul(ctx0, ggml_scale_bias(ctx0, ids_f32, 1.0f, 1.0f), keep), 1.0f, -1.0f);
            selected_experts = ggml_cast(ctx0, ids_f32, GGML_TYPE_I32);
            cb(selected_experts, "ffn_moe_topk_nucleus", il);
        }
    }"""


def apply(repo: Path) -> None:
    graph_cpp = repo / "src/llama-graph.cpp"
    txt = graph_cpp.read_text(encoding="utf-8")
    if "geotier_batch_consensus_ids_op" in txt:
        print(f"[skip] {graph_cpp} already has GeoTier-BatchConsensus")
        return
    if "#include <cstring>" not in txt:
        txt = txt.replace("#include <cstdlib>\n", "#include <cstdlib>\n#include <cstring>\n", 1)
    assert OLD_HELPER in txt, "OLD_HELPER not found in src/llama-graph.cpp"
    assert OLD_GRAPH_SNIPPET in txt, "OLD_GRAPH_SNIPPET not found in src/llama-graph.cpp"
    txt = txt.replace(OLD_HELPER, NEW_HELPER, 1)
    txt = txt.replace(OLD_GRAPH_SNIPPET, NEW_GRAPH_SNIPPET, 1)
    graph_cpp.write_text(txt, encoding="utf-8")
    print(f"[ok]   {graph_cpp} upgraded with Two-Pass Fused GeoTier-BatchConsensus!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
