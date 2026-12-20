#!/usr/bin/env python3
"""
Idempotent patcher adding GeoTier-Nucleus dynamic top-p MoE expert routing
natively into upstream llama.cpp (CPU, Apple Metal, and NVIDIA CUDA).

How it works (zero extra weights, zero graph reallocations, 100% GPU-resident):
  Controlled by environment variables:
    LLAMA_MOE_NUCLEUS_P     : float in (0.0, 1.0). Default 1.0 (disabled, bit-exact upstream).
                              Keeps the smallest top-m prefix of selected experts per token
                              whose normalized cumulative router probability reaches >= p.
    LLAMA_MOE_NUCLEUS_MIN_K : int >= 1 (default 1). Minimum experts always kept per token.
    LLAMA_MOE_NUCLEUS_STATS : set to 1 to log exact pruned expert slot statistics at exit (CPU).

  Pruned slots are assigned the native ggml skip sentinel `id = -1` and `weight = 0.0f`,
  while kept expert weights are renormalized to preserve the exact original top-K weight sum.
  All three ggml mul_mat_id backends (CPU ggml-cpu.c, Metal mul_mv/mul_mm, CUDA mm/mmvq/e8g2)
  already skip `id == -1` without reading expert weights from SSD/RAM/VRAM.

Usage:
    python3 apply_geotier_nucleus.py /path/to/llama.cpp
"""
from __future__ import annotations

import sys
from pathlib import Path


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


NUCLEUS_HELPER = r"""
// GeoTier-Nucleus dynamic top-p MoE routing config (parsed once from env).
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
}
"""

NUCLEUS_GRAPH_SNIPPET = r"""    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    // GeoTier-Nucleus dynamic top-p MoE routing:
    // Prune tail experts per token once cumulative probability reaches p, writing -1
    // sentinel IDs (skipped with zero weight I/O by CPU/Metal/CUDA mul_mat_id) and
    // renormalizing kept weights to preserve exact layer output variance.
    const geotier_nucleus_cfg nuc = get_geotier_nucleus_cfg();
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

CPU_STATS_HEADER = r"""
#include <stdlib.h>
static _Atomic int64_t g_geotier_mmid_total_slots = 0;
static _Atomic int64_t g_geotier_mmid_kept_slots  = 0;
static int g_geotier_mmid_stats_init = 0;
static void geotier_mmid_print_stats(void) {
    int64_t tot  = atomic_load(&g_geotier_mmid_total_slots);
    int64_t kept = atomic_load(&g_geotier_mmid_kept_slots);
    if (tot > 0) {
        double pct_kept   = 100.0 * (double) kept / (double) tot;
        double pct_pruned = 100.0 - pct_kept;
        fprintf(stderr, "[GeoTier-Nucleus] mul_mat_id slots kept = %lld / %lld (%.2f%% active, %.2f%% pruned)\n",
                (long long) kept, (long long) tot, pct_kept, pct_pruned);
    }
}
"""


def apply(repo: Path) -> None:
    graph_cpp = repo / "src/llama-graph.cpp"
    replace_once(
        graph_cpp,
        "#include <cmath>\n",
        "#include <cmath>\n#include <cstdlib>\n" + NUCLEUS_HELPER,
        guard="geotier_nucleus_cfg",
    )
    replace_once(
        graph_cpp,
        "    //call early so that topk-moe can be used\n"
        "    ggml_build_forward_expand(gf, weights);",
        NUCLEUS_GRAPH_SNIPPET,
        guard="ffn_moe_topk_nucleus",
    )
    # Disable moe_cache slot lookup when nucleus -1 sentinels are active (prevents out-of-bounds slot_map index)
    replace_once(
        graph_cpp,
        "    const llama_moe_cache_lookup cache = moe_cache == nullptr ? llama_moe_cache_lookup{} :\n",
        "    const llama_moe_cache_lookup cache = (moe_cache == nullptr || use_nucleus) ? llama_moe_cache_lookup{} :\n",
        guard="moe_cache == nullptr || use_nucleus",
    )

    # Guard moe_cache plan() just in case
    moe_cache_cpp = repo / "src/llama-moe-cache.cpp"
    if moe_cache_cpp.exists():
        replace_once(
            moe_cache_cpp,
            "        for (size_t i = 0; i < n_ids; ++i) {\n"
            "            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);",
            "        for (size_t i = 0; i < n_ids; ++i) {\n"
            "            if (ids[i] < 0) continue;\n"
            "            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);",
            guard="if (ids[i] < 0) continue;\n            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);",
        )

    # Guard scheduler host->device expert copy loop in src/llama-context.cpp so -1 slots
    # are skipped with ZERO PCIe / SSD / RAM reads!
    llama_ctx_cpp = repo / "src/llama-context.cpp"
    if llama_ctx_cpp.exists():
        replace_once(
            llama_ctx_cpp,
            "                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];\n"
            "                GGML_ASSERT(id >= 0 && id < n_expert);",
            "                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];\n"
            "                if (id < 0) continue;\n"
            "                GGML_ASSERT(id >= 0 && id < n_expert);",
            guard="if (id < 0) continue;\n                GGML_ASSERT(id >= 0 && id < n_expert);",
        )

    # Optional telemetry in ggml-cpu.c when LLAMA_MOE_NUCLEUS_STATS=1
    cpu_c = repo / "ggml/src/ggml-cpu/ggml-cpu.c"
    replace_once(
        cpu_c,
        "static void ggml_compute_forward_mul_mat_id(\n",
        CPU_STATS_HEADER + "\nstatic void ggml_compute_forward_mul_mat_id(\n",
        guard="g_geotier_mmid_total_slots",
    )
    replace_once(
        cpu_c,
        "                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};\n"
        "                matrix_row_counts[i02] += 1;\n"
        "            }\n"
        "        }\n"
        "    }",
        "                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};\n"
        "                matrix_row_counts[i02] += 1;\n"
        "            }\n"
        "        }\n"
        "        if (!g_geotier_mmid_stats_init) {\n"
        "            g_geotier_mmid_stats_init = getenv(\"LLAMA_MOE_NUCLEUS_STATS\") ? 2 : 1;\n"
        "            if (g_geotier_mmid_stats_init == 2) { atexit(geotier_mmid_print_stats); }\n"
        "        }\n"
        "        if (g_geotier_mmid_stats_init == 2) {\n"
        "            int64_t kept_here = 0;\n"
        "            for (int cur_a = 0; cur_a < n_as; ++cur_a) { kept_here += matrix_row_counts[cur_a]; }\n"
        "            atomic_fetch_add(&g_geotier_mmid_total_slots, ids->ne[1] * n_ids);\n"
        "            atomic_fetch_add(&g_geotier_mmid_kept_slots,  kept_here);\n"
        "        }\n"
        "    }",
        guard="atomic_fetch_add(&g_geotier_mmid_total_slots",
    )

    print("GeoTier-Nucleus dynamic top-p MoE routing applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
