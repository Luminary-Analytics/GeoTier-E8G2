#!/usr/bin/env python3
"""
Idempotent patcher upgrading GeoTier-LookaheadPrefetch from 1-layer (L -> L+1)
to Multi-Layer Residual Lookahead (L -> L+1, L+2, ..., L+D, D in [1..4]).

100.000% bit-exact output, zero extra GPU syncs, zero extra weights:
  - Packs all D lookahead layers into ONE single contiguous tensor [n_expert_used, n_tokens, D]
    via ggml_concat(..., dim=2), piggybacking on copy()'s single existing backend sync.
  - Queues cold NVMe blocks in strict temporal priority order: L+1 first, then L+2, ..., L+D.
  - start_prefetch() automatically skips any block already in Tier-2 RAM or already completed
    in the staging ring (pf_index), so deep layers never cause duplicate SSD reads and idle
    NVMe workers keep the queue saturated across layer boundaries.
  - Optional confidence filter (LLAMA_MOE_PREFETCH_DEEP_MIN_VOTES, default 1) prevents
    low-confidence single-token guesses at depth >= 2 from wasting NVMe bandwidth.

Controls:
  LLAMA_MOE_PREFETCH_DEPTH=1..4          (default: 1)
  LLAMA_MOE_PREFETCH_DEEP_MIN_VOTES=1..N (default: 1; min batch votes for d >= 1)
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


def apply(repo: Path) -> None:
    cache_h   = repo / "src/llama-moe-cache.h"
    cache_cpp = repo / "src/llama-moe-cache.cpp"
    graph_cpp = repo / "src/llama-graph.cpp"

    # 1. src/llama-moe-cache.h: add prefetch_depth()
    replace_once(
        cache_h,
        "    // true if async cross-layer lookahead NVMe prefetching is enabled\n"
        "    bool prefetch_enabled() const;",
        "    // true if async cross-layer lookahead NVMe prefetching is enabled\n"
        "    bool prefetch_enabled() const;\n"
        "    int32_t prefetch_depth() const;",
        guard="int32_t prefetch_depth() const;",
    )

    # 2. src/llama-moe-cache.cpp: add pf_depth + pf_deep_min_votes fields & env parsing
    replace_once(
        cache_cpp,
        "    bool      pf_enabled     = false;\n"
        "    int32_t   pf_topk_cap    = 0;       // 0 = use n_expert_used",
        "    bool      pf_enabled        = false;\n"
        "    int32_t   pf_topk_cap       = 0;       // 0 = use n_expert_used\n"
        "    int32_t   pf_depth          = 1;       // 1..4 layers ahead (LLAMA_MOE_PREFETCH_DEPTH)\n"
        "    int32_t   pf_deep_min_votes = 1;       // min batch votes for depth >= 2",
        guard="pf_depth          = 1;",
    )
    replace_once(
        cache_cpp,
        "        if (const char * env_k = getenv(\"LLAMA_MOE_PREFETCH_TOPK\")) {\n"
        "            const int k = atoi(env_k);\n"
        "            if (k > 0) {\n"
        "                pf_topk_cap = k;\n"
        "            }\n"
        "        }",
        "        if (const char * env_k = getenv(\"LLAMA_MOE_PREFETCH_TOPK\")) {\n"
        "            const int k = atoi(env_k);\n"
        "            if (k > 0) {\n"
        "                pf_topk_cap = k;\n"
        "            }\n"
        "        }\n"
        "        if (const char * env_d = getenv(\"LLAMA_MOE_PREFETCH_DEPTH\")) {\n"
        "            const int d = atoi(env_d);\n"
        "            if (d >= 1 && d <= 4) {\n"
        "                pf_depth = d;\n"
        "            }\n"
        "        }\n"
        "        if (const char * env_mv = getenv(\"LLAMA_MOE_PREFETCH_DEEP_MIN_VOTES\")) {\n"
        "            const int mv = atoi(env_mv);\n"
        "            if (mv >= 1) {\n"
        "                pf_deep_min_votes = mv;\n"
        "            }\n"
        "        }\n"
        "        if (pf_depth > 1 && getenv(\"LLAMA_MOE_PREFETCH_RING_MIB\") == nullptr && ring_mib < 256) {\n"
        "            ring_mib = 256;\n"
        "        }",
        guard='getenv("LLAMA_MOE_PREFETCH_DEPTH")',
    )
    replace_once(
        cache_cpp,
        "        LLAMA_LOG_INFO(\"geotier_prefetch: enabled lookahead async NVMe prefetch (ring = %zu MiB, %d x %zu KiB slots, topk_cap = %d)\\n\",\n"
        "            ring_mib, pf_n_slots, B / 1024, pf_topk_cap);",
        "        LLAMA_LOG_INFO(\"geotier_prefetch: enabled multi-layer lookahead async NVMe prefetch (depth = %d, deep_min_votes = %d, ring = %zu MiB, %d x %zu KiB slots, topk_cap = %d)\\n\",\n"
        "            pf_depth, pf_deep_min_votes, ring_mib, pf_n_slots, B / 1024, pf_topk_cap);",
        guard="enabled multi-layer lookahead",
    )

    # 3. src/llama-moe-cache.cpp: multi-layer priority queuing in copy()
    old_launch = r"""        // GeoTier-LookaheadPrefetch: overlap Layer il+1 cold NVMe reads with Layer il GPU MoE FFN + Layer il+1 Attention!
        if (has_la && il + 1 < (int32_t) layers.size()) {
            const layer & nl = layers[il + 1];
            if (nl.ig >= 0 && !nl.experts.empty()) {
                const group & ng = groups[nl.ig];
                const int32_t npil = nl.phys_il >= 0 ? nl.phys_il : (il + 1);
                const int32_t * next_slots = ng.lru.slot_map[npil];
                const int32_t n_exp_next = (int32_t) nl.experts[0]->ne[2];
                const int32_t la_k = (int32_t) l.lookahead_ids->ne[0];
                const int32_t la_nt = (int32_t) l.lookahead_ids->ne[1];
                const int32_t k_lim = (reader->pf_topk_cap > 0 && reader->pf_topk_cap < la_k) ? reader->pf_topk_cap : la_k;

                // Score predicted experts by batch-consensus vote count (highest-certainty shared experts prefetched first!)
                std::unordered_map<int32_t, std::pair<int32_t, int32_t>> votes; // expert -> {count, -best_rank}
                votes.reserve((size_t) k_lim * (size_t) la_nt);
                for (int32_t t = 0; t < la_nt; ++t) {
                    for (int32_t r = 0; r < k_lim; ++r) {
                        const int32_t e = la_ids[(size_t) t * la_k + r];
                        if (e < 0 || e >= n_exp_next) {
                            continue;
                        }
                        // Skip experts already hot in Tier-1 GPU VRAM for Layer il+1!
                        if (next_slots != nullptr && next_slots[e] >= 0 && next_slots[e] < ng.n_slots) {
                            continue;
                        }
                        auto & v = votes[e];
                        v.first += 1;
                        if (v.first == 1 || -r > v.second) {
                            v.second = -r;
                        }
                    }
                }
                if (!votes.empty()) {
                    std::vector<std::pair<std::pair<int32_t, int32_t>, int32_t>> ordered;
                    ordered.reserve(votes.size());
                    for (const auto & kv : votes) {
                        ordered.push_back({ kv.second, kv.first });
                    }
                    std::sort(ordered.begin(), ordered.end(), [](const auto & a, const auto & b) {
                        return a.first > b.first;
                    });

                    std::vector<std::pair<const uint8_t *, size_t>> cold_ranges;
                    cold_ranges.reserve(ordered.size() * nl.experts.size());
                    for (const auto & item : ordered) {
                        const int32_t e = item.second;
                        for (const ggml_tensor * w : nl.experts) {
                            if (w != nullptr && w->data != nullptr && !pins.has(w)) {
                                const size_t esz = w->nb[2];
                                cold_ranges.push_back({ (const uint8_t *) w->data + (size_t) e * esz, esz });
                            }
                        }
                    }
                    reader->start_prefetch(cold_ranges);
                }
            }
        }"""

    new_launch = r"""        // GeoTier-MultiLookahead: overlap Layer il+1..il+D cold NVMe reads with Layer il GPU compute!
        if (has_la && il + 1 < (int32_t) layers.size()) {
            const int32_t la_k     = (int32_t) l.lookahead_ids->ne[0];
            const int32_t la_nt    = (int32_t) l.lookahead_ids->ne[1];
            const int32_t la_depth = (int32_t) l.lookahead_ids->ne[2];
            const int32_t k_lim    = (reader->pf_topk_cap > 0 && reader->pf_topk_cap < la_k) ? reader->pf_topk_cap : la_k;
            const size_t  slice_n  = (size_t) la_k * (size_t) la_nt;

            std::vector<std::pair<const uint8_t *, size_t>> cold_ranges;
            cold_ranges.reserve((size_t) k_lim * (size_t) la_nt * 3 * (size_t) la_depth);

            for (int32_t d = 0; d < la_depth; ++d) {
                const int32_t target_il = il + 1 + d;
                if (target_il >= (int32_t) layers.size()) {
                    break;
                }
                const layer & nl = layers[target_il];
                if (nl.ig < 0 || nl.experts.empty()) {
                    continue;
                }
                const group & ng = groups[nl.ig];
                const int32_t npil = nl.phys_il >= 0 ? nl.phys_il : target_il;
                const int32_t * next_slots = ng.lru.slot_map[npil];
                const int32_t n_exp_next = (int32_t) nl.experts[0]->ne[2];
                const int32_t * slice_ids = la_ids.data() + (size_t) d * slice_n;
                const int32_t min_votes = (d == 0) ? 1 : reader->pf_deep_min_votes;

                std::unordered_map<int32_t, std::pair<int32_t, int32_t>> votes;
                votes.reserve((size_t) k_lim * (size_t) la_nt);
                for (int32_t t = 0; t < la_nt; ++t) {
                    for (int32_t r = 0; r < k_lim; ++r) {
                        const int32_t e = slice_ids[(size_t) t * la_k + r];
                        if (e < 0 || e >= n_exp_next) {
                            continue;
                        }
                        if (next_slots != nullptr && next_slots[e] >= 0 && next_slots[e] < ng.n_slots) {
                            continue;
                        }
                        auto & v = votes[e];
                        v.first += 1;
                        if (v.first == 1 || -r > v.second) {
                            v.second = -r;
                        }
                    }
                }
                if (votes.empty()) {
                    continue;
                }
                std::vector<std::pair<std::pair<int32_t, int32_t>, int32_t>> ordered;
                ordered.reserve(votes.size());
                for (const auto & kv : votes) {
                    if (kv.second.first >= min_votes) {
                        ordered.push_back({ kv.second, kv.first });
                    }
                }
                std::sort(ordered.begin(), ordered.end(), [](const auto & a, const auto & b) {
                    return a.first > b.first;
                });
                for (const auto & item : ordered) {
                    const int32_t e = item.second;
                    for (const ggml_tensor * w : nl.experts) {
                        if (w != nullptr && w->data != nullptr && !pins.has(w)) {
                            const size_t esz = w->nb[2];
                            cold_ranges.push_back({ (const uint8_t *) w->data + (size_t) e * esz, esz });
                        }
                    }
                }
            }
            if (!cold_ranges.empty()) {
                reader->start_prefetch(cold_ranges);
            }
        }"""

    replace_once(cache_cpp, old_launch, new_launch, guard="GeoTier-MultiLookahead:")

    replace_once(
        cache_cpp,
        "bool llama_moe_cache::prefetch_enabled() const {\n"
        "    return pimpl->reader && pimpl->reader->pf_enabled;\n"
        "}",
        "bool llama_moe_cache::prefetch_enabled() const {\n"
        "    return pimpl->reader && pimpl->reader->pf_enabled;\n"
        "}\n"
        "\n"
        "int32_t llama_moe_cache::prefetch_depth() const {\n"
        "    return (pimpl->reader && pimpl->reader->pf_enabled) ? pimpl->reader->pf_depth : 0;\n"
        "}",
        guard="int32_t llama_moe_cache::prefetch_depth() const",
    )

    # 4. src/llama-graph.cpp: build D lookahead slices concatenated on dim 2 -> [n_expert_used, n_tokens, D]
    old_graph = r"""    // GeoTier-LookaheadPrefetch: zero-training Layer il -> Layer il+1 router lookahead.
    // Works for both standard MoEs (cur) and Latent MoEs like Kimi-K3.1-Pro (probs_in->src[1] = full-width identity).
    // Runs in the same GPU split as Layer il's router (zero extra syncs, 85.5% recall at top-8).
    ggml_tensor * next_lookahead_ids = nullptr;
    if (moe_cache != nullptr && moe_cache->prefetch_enabled() &&
        n_tokens <= 32 && il >= 0 && il + 1 < (int) model.layers.size()) {
        ggml_tensor * next_gate_inp = model.layers[il + 1].ffn_gate_inp;
        ggml_tensor * la_in = (probs_in != nullptr && probs_in->src[1] != nullptr) ? probs_in->src[1] : cur;
        if (next_gate_inp != nullptr && la_in != nullptr && next_gate_inp->ne[0] == la_in->ne[0] && next_gate_inp->ne[1] == n_expert) {
            ggml_tensor * la_logits = build_lora_mm(next_gate_inp, la_in); // [n_expert, n_tokens]
            if (model.layers[il + 1].ffn_gate_inp_b != nullptr) {
                la_logits = ggml_add(ctx0, la_logits, model.layers[il + 1].ffn_gate_inp_b);
            }
            ggml_tensor * la_probs = la_logits;
            if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) {
                la_probs = ggml_sigmoid(ctx0, la_logits);
            } else if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX) {
                la_probs = ggml_soft_max(ctx0, la_logits);
            } else if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
                la_probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, la_logits));
            }
            ggml_tensor * la_sel_probs = la_probs;
            if (model.layers[il + 1].ffn_exp_probs_b != nullptr) {
                la_sel_probs = ggml_add(ctx0, la_probs, model.layers[il + 1].ffn_exp_probs_b);
            }
            ggml_tensor * la_topk = ggml_argsort_top_k(ctx0, la_sel_probs, n_expert_used); // [n_expert_used, n_tokens]
            if (use_nucleus) {
                // Prune lookahead predictions with exact GeoTier-BatchConsensus rules so we never waste
                // background NVMe bandwidth prefetching tail experts that Layer il+1 will prune!
                ggml_tensor * la_probs_3d = ggml_reshape_3d(ctx0, la_probs, 1, n_expert, n_tokens);
                ggml_tensor * la_w = ggml_get_rows(ctx0, la_probs_3d, la_topk);
                ggml_tensor * la_w2d = ggml_reshape_2d(ctx0, la_w, n_expert_used, n_tokens);
                if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
                    la_w2d = ggml_soft_max(ctx0, la_w2d);
                }
                la_topk = ggml_map_custom2(
                    ctx0, la_topk, la_w2d, geotier_batch_consensus_ids_op, 1,
                    nullptr);
            }
            if (!ggml_is_contiguous(la_topk)) {
                la_topk = ggml_cont(ctx0, la_topk);
            }
            ggml_set_output(la_topk);
            ggml_build_forward_expand(gf, la_topk);
            next_lookahead_ids = la_topk;
        }
    }"""

    new_graph = r"""    // GeoTier-MultiLookahead: zero-training Layer il -> Layer il+1..il+D router lookahead.
    // Works for both standard MoEs (cur) and Latent MoEs like Kimi-K3.1-Pro (probs_in->src[1]).
    // Concatenates all D lookahead slices into ONE [n_expert_used, n_tokens, D] tensor (zero extra syncs!).
    ggml_tensor * next_lookahead_ids = nullptr;
    const int32_t la_max_d = (moe_cache != nullptr && moe_cache->prefetch_enabled() && n_tokens <= 32 && il >= 0) ? moe_cache->prefetch_depth() : 0;
    if (la_max_d > 0) {
        ggml_tensor * la_in = (probs_in != nullptr && probs_in->src[1] != nullptr) ? probs_in->src[1] : cur;
        ggml_tensor * la_cat = nullptr;
        for (int32_t d = 0; d < la_max_d && il + 1 + d < (int) model.layers.size(); ++d) {
            const int target_il = il + 1 + d;
            ggml_tensor * next_gate_inp = model.layers[target_il].ffn_gate_inp;
            if (next_gate_inp == nullptr || la_in == nullptr || next_gate_inp->ne[0] != la_in->ne[0] || next_gate_inp->ne[1] != n_expert) {
                break;
            }
            ggml_tensor * la_logits = build_lora_mm(next_gate_inp, la_in); // [n_expert, n_tokens]
            if (model.layers[target_il].ffn_gate_inp_b != nullptr) {
                la_logits = ggml_add(ctx0, la_logits, model.layers[target_il].ffn_gate_inp_b);
            }
            ggml_tensor * la_probs = la_logits;
            if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) {
                la_probs = ggml_sigmoid(ctx0, la_logits);
            } else if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX) {
                la_probs = ggml_soft_max(ctx0, la_logits);
            } else if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
                la_probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, la_logits));
            }
            ggml_tensor * la_sel_probs = la_probs;
            if (model.layers[target_il].ffn_exp_probs_b != nullptr) {
                la_sel_probs = ggml_add(ctx0, la_probs, model.layers[target_il].ffn_exp_probs_b);
            }
            ggml_tensor * la_topk = ggml_argsort_top_k(ctx0, la_sel_probs, n_expert_used); // [n_expert_used, n_tokens]
            if (use_nucleus) {
                ggml_tensor * la_probs_3d = ggml_reshape_3d(ctx0, la_probs, 1, n_expert, n_tokens);
                ggml_tensor * la_w = ggml_get_rows(ctx0, la_probs_3d, la_topk);
                ggml_tensor * la_w2d = ggml_reshape_2d(ctx0, la_w, n_expert_used, n_tokens);
                if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
                    la_w2d = ggml_soft_max(ctx0, la_w2d);
                }
                la_topk = ggml_map_custom2(
                    ctx0, la_topk, la_w2d, geotier_batch_consensus_ids_op, 1,
                    nullptr);
            }
            if (!ggml_is_contiguous(la_topk)) {
                la_topk = ggml_cont(ctx0, la_topk);
            }
            ggml_tensor * la_slice = ggml_reshape_3d(ctx0, la_topk, n_expert_used, n_tokens, 1);
            la_cat = (la_cat == nullptr) ? la_slice : ggml_concat(ctx0, la_cat, la_slice, 2);
        }
        if (la_cat != nullptr) {
            if (!ggml_is_contiguous(la_cat)) {
                la_cat = ggml_cont(ctx0, la_cat);
            }
            ggml_set_output(la_cat);
            ggml_build_forward_expand(gf, la_cat);
            next_lookahead_ids = la_cat;
        }
    }"""

    replace_once(graph_cpp, old_graph, new_graph, guard="GeoTier-MultiLookahead:")

    print("GeoTier-MultiLookahead applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
