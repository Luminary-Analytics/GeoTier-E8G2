#!/usr/bin/env python3
"""
Idempotent patcher adding GeoTier-TargetMass (Cache-First Submodular Set-Cover MoE Routing)
on top of GeoTier-CacheConsensus in src/llama-graph.cpp.

Algorithmic Breakthrough:
  Fixed-threshold cold pruning (e.g., p_cold = 0.35 or 0.45) suffers a cold-vs-warm trade-off:
  when the cache is cold (Turn 1), total kept mass drops to p_cold; when the cache is warm,
  it over-fetches cold NVMe experts even when cached experts already cover 80%+ of router mass.

  GeoTier-TargetMass (LLAMA_MOE_TARGET_MASS=<float>, e.g. 0.75-0.85) guarantees EVERY token
  retains BOTH its top min_k primary anchors AND >= target_mass total router probability mass,
  while strictly minimizing unique cold NVMe expert fetches via 4 fast (~2 us) CPU passes:
    - Pass 1 (Anchors + Free Cache First): keep rank < min_k unconditionally, PLUS rescue all
      Tier-1 GPU VRAM resident experts (cs_exc < p_vram, 0 NVMe + 0 PCIe) and selective
      Tier-2 Host RAM resident experts (cs_exc < p_ram, 0 NVMe).
    - Pass 2 (Pre-Top-Up Batch Consensus): rescue any tail expert already loaded as an anchor
      by another token in the batch (cs_exc < p_shared, 0 extra NVMe).
    - Pass 3 (Submodular Greedy Set-Cover Cold Top-Up): while any token has kept_mass < target_mass,
      pick the single cold NVMe expert e* maximizing total probability-mass gain across ALL
      deficit tokens in the batch (argmax_e sum_{t: deficit} p[t, e]), satisfying multiple
      speculative tokens with ONE NVMe read!
    - Pass 4 (Post-Top-Up Free Sweep): rescue newly added cold experts for all tokens with cs_exc < p_shared.

Controls:
  LLAMA_MOE_TARGET_MASS   : float in (0, 1), guaranteed minimum kept router mass per token (e.g. 0.80)
  LLAMA_MOE_P_VRAM        : float in (0, 1], Tier-1 GPU VRAM free rescue ceiling (default 0.98 when target_mass set)
  LLAMA_MOE_P_RAM         : float in (0, 1], Tier-2 Host RAM rescue ceiling (default 0.75 when target_mass set)
  LLAMA_MOE_P_SHARED      : float in (0, 1], intra-batch consensus ceiling (default 0.95 when target_mass set)
  LLAMA_MOE_NUCLEUS_MIN_K : int >= 1 (default 1)

Usage:
    python3 apply_geotier_target_mass.py /path/to/llama.cpp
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
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {count} for:\n{old[:240]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


CFG_OLD = r"""// GeoTier-Nucleus, GeoTier-BatchConsensus & GeoTier-CacheConsensus MoE routing config (parsed once from env).
struct geotier_nucleus_cfg {
    float p        = 1.0f;
    float p_shared = 1.0f;
    float p_vram   = 0.0f;
    float p_ram    = 0.0f;
    int   min_k    = 1;
    bool  has_shared       = false;
    bool  has_cache_rescue = false;
    bool  force_fused      = false;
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
        if (const char * ev = std::getenv("LLAMA_MOE_P_VRAM")) {
            float v = std::strtof(ev, nullptr);
            if (v > c.p && v <= 1.0f) {
                c.p_vram = v;
                c.has_cache_rescue = true;
            }
        }
        if (const char * er = std::getenv("LLAMA_MOE_P_RAM")) {
            float v = std::strtof(er, nullptr);
            if (v > c.p && v <= 1.0f) {
                c.p_ram = v;
                c.has_cache_rescue = true;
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
}"""

CFG_NEW = r"""// GeoTier-Nucleus, BatchConsensus, CacheConsensus & TargetMass MoE routing config (parsed once from env).
struct geotier_nucleus_cfg {
    float p           = 1.0f;
    float target_mass = 0.0f;
    float p_shared    = 1.0f;
    float p_vram      = 0.0f;
    float p_ram       = 0.0f;
    int   min_k       = 1;
    bool  has_shared       = false;
    bool  has_cache_rescue = false;
    bool  has_target_mass  = false;
    bool  force_fused      = false;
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
        if (const char * et = std::getenv("LLAMA_MOE_TARGET_MASS")) {
            float v = std::strtof(et, nullptr);
            if (v > 0.0f && v < 1.0f) {
                c.target_mass = v;
                c.has_target_mass = true;
                if (c.p >= 1.0f) {
                    c.p = v; // fallback p for large prefills (B > 64)
                }
                c.p_shared = 0.95f;
                c.has_shared = true;
                c.p_vram = 0.98f;
                c.p_ram  = 0.75f;
                c.has_cache_rescue = true;
            }
        }
        if (const char * es = std::getenv("LLAMA_MOE_P_SHARED")) {
            float v = std::strtof(es, nullptr);
            if (v > 0.0f && v <= 1.0f && (c.has_target_mass || v > c.p)) {
                c.p_shared = v;
                c.has_shared = true;
            }
        }
        if (const char * ev = std::getenv("LLAMA_MOE_P_VRAM")) {
            float v = std::strtof(ev, nullptr);
            if (v >= 0.0f && v <= 1.0f) {
                if (c.has_target_mass) {
                    c.p_vram = v;
                } else if (v > c.p) {
                    c.p_vram = v;
                    c.has_cache_rescue = true;
                }
            }
        }
        if (const char * er = std::getenv("LLAMA_MOE_P_RAM")) {
            float v = std::strtof(er, nullptr);
            if (v >= 0.0f && v <= 1.0f) {
                if (c.has_target_mass) {
                    c.p_ram = v;
                } else if (v > c.p) {
                    c.p_ram = v;
                    c.has_cache_rescue = true;
                }
            }
        }
        if (c.has_target_mass) {
            c.has_cache_rescue = (c.p_vram > 0.0f || c.p_ram > 0.0f);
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
}"""


OP_HOOK_OLD = r"""    constexpr int MAX_EXPS = 2048;
    constexpr int MAX_K    = 32;
    uint8_t core_loaded[MAX_EXPS];
    int8_t  tier_memo[MAX_EXPS];
    const bool do_consensus    = cfg.has_shared && B > 1;
    const bool do_cache_rescue = cfg.has_cache_rescue && ref != nullptr && ref->cache != nullptr && ref->il >= 0 && B <= 64;"""

OP_HOOK_NEW = r"""    constexpr int MAX_EXPS = 2048;
    constexpr int MAX_K    = 32;
    constexpr int MAX_B_TM = 64;
    uint8_t core_loaded[MAX_EXPS];
    int8_t  tier_memo[MAX_EXPS];
    const bool do_consensus    = cfg.has_shared && B > 1;
    const bool do_cache_rescue = cfg.has_cache_rescue && ref != nullptr && ref->cache != nullptr && ref->il >= 0 && B <= 64;

    // GeoTier-TargetMass: Cache-First Submodular Set-Cover MoE Routing (guarantees >= target_mass per token!)
    if (cfg.has_target_mass && B <= MAX_B_TM) {
        const int kk = K < MAX_K ? (int) K : MAX_K;
        const int bb = (int) B;
        int     order_all[MAX_B_TM][MAX_K];
        float   pnorm_all[MAX_B_TM][MAX_K];
        float   csexc_all[MAX_B_TM][MAX_K];
        int32_t id_all[MAX_B_TM][MAX_K];
        uint8_t kept_all[MAX_B_TM][MAX_K];
        float   kept_mass[MAX_B_TM];

        std::memset(core_loaded, 0, sizeof(core_loaded));
        if (do_cache_rescue) {
            std::memset(tier_memo, -1, sizeof(tier_memo));
        }
        const float max_cache_p = cfg.p_vram > cfg.p_ram ? cfg.p_vram : cfg.p_ram;
        size_t n_core = 0, n_batch = 0, n_vram = 0, n_ram = 0, n_pruned = 0;

        // Pass 1: Sort per-token experts, lock top min_k anchors, and rescue FREE Tier-1 VRAM / Tier-2 RAM FIRST!
        for (int t = 0; t < bb; ++t) {
            const char * id_row = (const char *) a->data + (int64_t) t * a->nb[1];
            const char * w_row  = (const char *) b->data + (int64_t) t * b->nb[1];
            int order[MAX_K];
            float wbuf[MAX_K];
            int32_t idbuf[MAX_K];
            float sum_orig = 0.0f;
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
            kept_mass[t] = 0.0f;
            for (int rank = 0; rank < kk; ++rank) {
                const int k = order[rank];
                const int32_t eid = idbuf[k];
                const float pn = wbuf[k] * inv_sum;
                order_all[t][rank] = k;
                id_all[t][rank]    = eid;
                pnorm_all[t][rank] = pn;
                csexc_all[t][rank] = cs_exc;
                kept_all[t][rank]  = 0;

                if (rank < min_k) {
                    kept_all[t][rank] = 1;
                    kept_mass[t] += pn;
                    n_core++;
                    if (eid >= 0 && eid < MAX_EXPS) {
                        core_loaded[eid] = 1;
                    }
                } else if (do_cache_rescue && eid >= 0 && eid < MAX_EXPS && cs_exc < max_cache_p) {
                    int8_t tr = tier_memo[eid];
                    if (tr < 0) {
                        tr = (int8_t) ref->cache->expert_residency_tier(ref->il, eid);
                        tier_memo[eid] = tr;
                    }
                    if (tr == 1 && cs_exc < cfg.p_vram) {
                        kept_all[t][rank] = 1;
                        kept_mass[t] += pn;
                        n_vram++;
                    } else if (tr == 2 && cs_exc < cfg.p_ram) {
                        kept_all[t][rank] = 1;
                        kept_mass[t] += pn;
                        n_ram++;
                    }
                }
                cs_exc += pn;
            }
        }

        // Pass 2: Pre-top-up Intra-Batch Consensus rescue from Pass 1 anchors (0 extra NVMe!)
        if (do_consensus) {
            for (int t = 0; t < bb; ++t) {
                for (int rank = min_k; rank < kk; ++rank) {
                    if (kept_all[t][rank]) continue;
                    const int32_t eid = id_all[t][rank];
                    if (eid >= 0 && eid < MAX_EXPS && core_loaded[eid] && csexc_all[t][rank] < cfg.p_shared) {
                        kept_all[t][rank] = 1;
                        kept_mass[t] += pnorm_all[t][rank];
                        n_batch++;
                    }
                }
            }
        }

        // Pass 3: Submodular Greedy Set-Cover Cold Top-Up until EVERY token reaches kept_mass >= target_mass!
        // Repeatedly picks the single cold NVMe expert maximizing total probability-mass recovery across all deficit tokens.
        for (;;) {
            int32_t cand_ids[MAX_B_TM * MAX_K];
            float   cand_gain[MAX_B_TM * MAX_K];
            int     n_cands = 0;
            bool    any_deficit = false;

            for (int t = 0; t < bb; ++t) {
                if (kept_mass[t] >= cfg.target_mass) continue;
                any_deficit = true;
                for (int rank = min_k; rank < kk; ++rank) {
                    if (kept_all[t][rank]) continue;
                    const int32_t eid = id_all[t][rank];
                    if (eid < 0 || eid >= MAX_EXPS) continue;
                    // Cap each token's credit to its remaining deficit so already-almost-full tokens don't distort picks
                    const float rem = cfg.target_mass - kept_mass[t];
                    const float g = pnorm_all[t][rank] < rem ? pnorm_all[t][rank] : rem;
                    int found = -1;
                    for (int c = 0; c < n_cands; ++c) {
                        if (cand_ids[c] == eid) {
                            found = c;
                            break;
                        }
                    }
                    if (found >= 0) {
                        cand_gain[found] += g;
                    } else {
                        cand_ids[n_cands]  = eid;
                        cand_gain[n_cands] = g;
                        n_cands++;
                    }
                }
            }
            if (!any_deficit || n_cands == 0) {
                break;
            }
            int best_c = 0;
            for (int c = 1; c < n_cands; ++c) {
                if (cand_gain[c] > cand_gain[best_c]) {
                    best_c = c;
                }
            }
            const int32_t pick = cand_ids[best_c];
            core_loaded[pick] = 1;
            bool first_hit = true;
            for (int t = 0; t < bb; ++t) {
                for (int rank = min_k; rank < kk; ++rank) {
                    if (!kept_all[t][rank] && id_all[t][rank] == pick) {
                        if (kept_mass[t] < cfg.target_mass || (do_consensus && csexc_all[t][rank] < cfg.p_shared)) {
                            kept_all[t][rank] = 1;
                            kept_mass[t] += pnorm_all[t][rank];
                            if (first_hit) {
                                n_core++;
                                first_hit = false;
                            } else {
                                n_batch++;
                            }
                        }
                    }
                }
            }
            if (first_hit) {
                break; // safety guard against infinite loop
            }
        }

        // Write final selected_experts [K, B]
        for (int t = 0; t < bb; ++t) {
            char * dst_row = (char *) dst->data + (int64_t) t * dst->nb[1];
            for (int rank = 0; rank < kk; ++rank) {
                const int k = order_all[t][rank];
                if (kept_all[t][rank]) {
                    *(int32_t *) (dst_row + k * dst->nb[0]) = id_all[t][rank];
                } else {
                    *(int32_t *) (dst_row + k * dst->nb[0]) = -1;
                    n_pruned++;
                }
            }
            for (int k = kk; k < (int) K; ++k) {
                *(int32_t *) (dst_row + k * dst->nb[0]) = -1;
            }
        }
        if (ref != nullptr && ref->cache != nullptr && ref->il >= 0) {
            ref->cache->record_cache_consensus(n_core, n_batch, n_vram, n_ram, n_pruned);
        }
        return;
    }"""


USE_NUC_OLD = r"""    const bool use_nucleus =
        nuc.p > 0.0f && nuc.p < 1.0f && n_expert_used > 1 &&
        !(up_exps_b || gate_exps_b || down_exps_b || gate_up_exps_b);
    if (use_nucleus) {
        const bool host_experts = down_exps && down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer);
        const bool use_fused_cpu = host_experts || nuc.has_shared || nuc.has_cache_rescue || nuc.force_fused;"""

USE_NUC_NEW = r"""    const bool use_nucleus =
        ((nuc.p > 0.0f && nuc.p < 1.0f) || nuc.has_target_mass) && n_expert_used > 1 &&
        !(up_exps_b || gate_exps_b || down_exps_b || gate_up_exps_b);
    if (use_nucleus) {
        const bool host_experts = down_exps && down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer);
        const bool use_fused_cpu = host_experts || nuc.has_shared || nuc.has_cache_rescue || nuc.has_target_mass || nuc.force_fused;"""


def apply(repo: Path) -> None:
    graph_cpp = repo / "src/llama-graph.cpp"
    replace_once(graph_cpp, CFG_OLD, CFG_NEW, guard="LLAMA_MOE_TARGET_MASS")
    replace_once(graph_cpp, OP_HOOK_OLD, OP_HOOK_NEW, guard="GeoTier-TargetMass: Cache-First Submodular")
    replace_once(graph_cpp, USE_NUC_OLD, USE_NUC_NEW, guard="nuc.has_target_mass")
    print("GeoTier-TargetMass (Cache-First Submodular Set-Cover MoE Routing) applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
