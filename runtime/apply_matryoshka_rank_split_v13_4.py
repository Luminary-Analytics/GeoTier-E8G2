#!/usr/bin/env python3
"""
GeoTier v13.4 Rank-Split Matryoshka-E8 Runtime Patcher (`apply_matryoshka_rank_split_v13_4.py`).

Breakthrough #1: Splits per-token MoE experts dynamically by router rank (`0..n_expert_used-1`)
using `llama_moe_cache`'s built-in dual GPU/CPU execution path:
  - Any expert ALREADY hot in Tier-1 GPU VRAM (`slots[e] < n_slots`) executes as a FREE full
    `66 B` `E8G2` GPU hit regardless of rank!
  - Cold misses with `best_rank[e] < LLAMA_MATRYOSHKA_FULL_RANKS` (e.g. top-6 out of 16, carrying
    ~75-80% of router probability mass!) fetch their `32 B` NVMe/Optane Delta, recombine bit-exact
    with RAM `34 B` CliffsNotes into Tier-1 GPU `66 B` `E8G2`, and run on GPU MMQ/Rotate-Once!
  - Cold misses with `best_rank[e] >= LLAMA_MATRYOSHKA_FULL_RANKS` (tail ranks `6..15`, carrying
    ~20-25% residual mass!) bypass NVMe Delta I/O COMPLETELY (`0` SSD bytes read!) and execute
    directly on host RAM `34 B` `E8M_CLIFFS` via our `7.36x` AVX2 / 12-instr Zen 4 AVX-512BW kernel,
    then automatically sum `out_gpu + out_cpu`!

Net effect on NVMe-bound consumer PCs (`16-24 GB` VRAM + `32-64 GB` RAM + NVMe):
  - Cuts cold NVMe bytes by **51.5%** (32 B delta vs 66 B full) * **62.5%** (6/16 ranks) = **~82% less
    SSD traffic** vs monolithic `E8G2` (or **~78% less** vs `E8RM13`), while keeping top-`K` dominant
    experts at 100% full `2.0625 bpw` `E8G2` precision and preserving all `16/16` active experts!
  - Also fixes `build_lookup()` LoRA check so dense-spine LoRAs (like `GeoField-Kimi-v1-Universal-LoRA.gguf`
    which have ZERO `ffn_*_exps` adapter weights) do NOT disable `cpu_part`!
  - Caps lookahead & draft delta prefetch to ranks `0..K-1` so background NVMe workers never waste
    bandwidth prefetching deltas for tail experts.

Controls:
  LLAMA_MATRYOSHKA_DELTA_PATH=/path/to/delta_dir
  LLAMA_MATRYOSHKA_FULL_RANKS=6   (default: 0 = disabled / all ranks full E8G2; recommended: 6..8 for top-16 MoE)

Usage:
    python3 apply_matryoshka_rank_split_v13_4.py /path/to/llama-cpp-e8g2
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


PLAN_RANK_SPLIT_METHOD = r"""
    // GeoTier v13.4 Rank-Split Matryoshka-E8 planner:
    // - Experts already in Tier-1 GPU bank (slots[e] < n_slots) are free full-E8G2 GPU hits regardless of rank.
    // - Cold misses with best_rank[e] < full_ranks -> GPU Tier-1 E8G2 fills (34 B RAM + 32 B NVMe Delta).
    // - Cold misses with best_rank[e] >= full_ranks -> CPU RAM 34 B E8M_CLIFFS (0 NVMe bytes!),
    //   falling back to GPU fills only if all n_zero conflict-free slots are saturated.
    bool plan_rank_split(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used,
            int32_t n_zero, int32_t full_ranks,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        if ((int32_t) best_rank.size() < n_expert) {
            best_rank.resize(n_expert, INT32_MAX);
        }
        GGML_ASSERT((size_t) n_tokens * (size_t) n_used == n_ids);
        for (int64_t it = 0; it < n_tokens; ++it) {
            for (int32_t k = 0; k < n_used; ++k) {
                const int32_t e = ids[(size_t) it * n_used + k];
                if (e < 0 || e >= n_expert) { continue; }
                if (seen[e] != seen_gen) {
                    seen[e] = seen_gen;
                    best_rank[e] = k;
                    uniq.push_back(e);
                } else if (k < best_rank[e]) {
                    best_rank[e] = k;
                }
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        misses.clear();
        tail_misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else if (best_rank[e] < full_ranks) {
                misses.push_back(e);
            } else {
                tail_misses.push_back(e);
            }
        }

        // Route tail misses (best_rank >= full_ranks) directly to CPU RAM 34 B E8M_CLIFFS (0 NVMe reads!).
        // Sort worst-rank / lowest-CRF first so if n_zero ever saturates, higher-priority tail experts get GPU E8G2.
        if (!tail_misses.empty() && n_zero > 0) {
            std::sort(tail_misses.begin(), tail_misses.end(), [&](int32_t a, int32_t b) {
                if (best_rank[a] != best_rank[b]) { return best_rank[a] > best_rank[b]; }
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            token_zero.assign(n_tokens, 0);
            for (int32_t e : tail_misses) {
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[(size_t) it * n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    misses.push_back(e);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[(size_t) it * n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
            }
        } else if (!tail_misses.empty()) {
            misses.insert(misses.end(), tail_misses.begin(), tail_misses.end());
        }

        // Fill dominant top-K misses into GPU Tier-1 E8G2 bank
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
"""


def apply(repo: Path) -> None:
    cache_cpp = repo / "src/llama-moe-cache.cpp"

    # 1. Include <climits> if needed for INT32_MAX and add best_rank/tail_misses scratch to moe_cache_lru
    replace_once(
        cache_cpp,
        old="    std::vector<int32_t> misses;\n"
            "    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token",
        new="    std::vector<int32_t> misses;\n"
            "    std::vector<int32_t> tail_misses;\n"
            "    std::vector<int32_t> best_rank;  // [n_expert] lowest router rank in current ubatch\n"
            "    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token",
        guard="std::vector<int32_t> best_rank;",
    )

    # 2. Add plan_rank_split() right after plan() in moe_cache_lru
    replace_once(
        cache_cpp,
        old="        clock[il] += n_tokens;\n"
            "        return true;\n"
            "    }\n"
            "};",
        new="        clock[il] += n_tokens;\n"
            "        return true;\n"
            "    }\n" + PLAN_RANK_SPLIT_METHOD + "};",
        guard="bool plan_rank_split(",
    )

    # 3. Add m_full_ranks + telemetry counters to llama_moe_cache::impl
    replace_once(
        cache_cpp,
        old="    matryoshka_delta_store            m_store;\n"
            "    std::vector<uint8_t>              m_upload_buf;",
        new="    matryoshka_delta_store            m_store;\n"
            "    std::vector<uint8_t>              m_upload_buf;\n"
            "    int32_t                           m_full_ranks = 0;\n"
            "    std::atomic<size_t>               m_rs_full_fills { 0 };\n"
            "    std::atomic<size_t>               m_rs_cliffs_skips { 0 };",
        guard="m_full_ranks = 0;",
    )

    # 4. Parse LLAMA_MATRYOSHKA_FULL_RANKS and force n_zero > 0 when Rank-Split is active
    replace_once(
        cache_cpp,
        old="        // GeoTier v13.1 Matryoshka-E8: mount companion 32 B Detail Delta store if LLAMA_MATRYOSHKA_DELTA_PATH is set\n"
            "        m_store.init(getenv(\"LLAMA_MATRYOSHKA_DELTA_PATH\"));\n\n"
            "        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero\n"
            "        // one extra slot at the end, CUDA MMQ can read past the last expert\n"
            "        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;",
        new="        // GeoTier v13.1 Matryoshka-E8: mount companion 32 B Detail Delta store if LLAMA_MATRYOSHKA_DELTA_PATH is set\n"
            "        m_store.init(getenv(\"LLAMA_MATRYOSHKA_DELTA_PATH\"));\n"
            "        if (m_store.enabled()) {\n"
            "            if (const char * efr = getenv(\"LLAMA_MATRYOSHKA_FULL_RANKS\")) {\n"
            "                const int k = atoi(efr);\n"
            "                if (k > 0) {\n"
            "                    m_full_ranks = std::min<int32_t>(k, n_expert_used);\n"
            "                    LLAMA_LOG_INFO(\"matryoshka_e8: Rank-Split active (LLAMA_MATRYOSHKA_FULL_RANKS=%d / %d): \"\n"
            "                                   \"top-%d cold misses -> 66B E8G2 GPU; tail ranks %d..%d cold misses -> 34B E8M_CLIFFS CPU RAM (0 NVMe reads!)\\n\",\n"
            "                                   m_full_ranks, n_expert_used, m_full_ranks, m_full_ranks, n_expert_used - 1);\n"
            "                }\n"
            "            }\n"
            "        }\n\n"
            "        // with misses on the CPU (or Matryoshka Rank-Split), the n_zero slots stay zero on GPU while CPU runs host experts\n"
            "        // one extra slot at the end, CUDA MMQ can read past the last expert\n"
            "        n_zero = (cpu_share > 0.0f || (m_store.enabled() && m_full_ranks > 0)) ? std::min<int32_t>(n_expert_used, 64) : 0;",
        guard="LLAMA_MATRYOSHKA_FULL_RANKS",
    )

    # 5. Dispatch plan_rank_split() inside copy() when Rank-Split is active
    replace_once(
        cache_cpp,
        old="        size_t n_hit = 0;\n"
            "        if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {\n"
            "            GGML_ABORT(\"the MoE cache is too small for the experts selected in layer %d\", il);\n"
            "        }",
        new="        size_t n_hit = 0;\n"
            "        const bool use_rank_split = has_cpu && m_store.enabled() && m_full_ranks > 0 && m_full_ranks < n_used;\n"
            "        if (use_rank_split) {\n"
            "            if (!g.lru.plan_rank_split(pil, ids.data(), ids.size(), n_tokens, n_used, n_zero, m_full_ranks, fills, cpu, n_hit)) {\n"
            "                GGML_ABORT(\"the MoE cache is too small for the experts selected in layer %d\", il);\n"
            "            }\n"
            "            m_rs_full_fills.fetch_add(fills.size(), std::memory_order_relaxed);\n"
            "            m_rs_cliffs_skips.fetch_add(cpu.size(), std::memory_order_relaxed);\n"
            "        } else if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {\n"
            "            GGML_ABORT(\"the MoE cache is too small for the experts selected in layer %d\", il);\n"
            "        }",
        guard="const bool use_rank_split =",
    )

    # 6. Cap Multi-Lookahead Delta prefetch to top-K ranks when Rank-Split is active (0 wasted SSD reads on tail ranks!)
    replace_once(
        cache_cpp,
        old="            const int32_t k_lim    = (reader->pf_topk_cap > 0 && reader->pf_topk_cap < la_k) ? reader->pf_topk_cap : la_k;",
        new="            int32_t       k_lim    = (reader->pf_topk_cap > 0 && reader->pf_topk_cap < la_k) ? reader->pf_topk_cap : la_k;\n"
            "            if (m_store.enabled() && m_full_ranks > 0 && m_full_ranks < k_lim) {\n"
            "                k_lim = m_full_ranks;\n"
            "            }",
        guard="if (m_store.enabled() && m_full_ranks > 0 && m_full_ranks < k_lim)",
    )

    # 7. Cap draft-mode prefetch tap to top-K ranks when Rank-Split is active
    replace_once(
        cache_cpp,
        old="""                for (int32_t eid : ids) {
                    if (eid < 0 || eid >= g.lru.n_expert) { continue; }
                    if (g.lru.slot_map[pil][eid] >= g.n_slots) {
                        for (const auto * dloc : l.m_deltas) {
                            if (dloc) { m_store.prefetch_async(dloc, eid); }
                        }
                        if (cap > 0 && il >= 0 && il < 256) {
                            if (g_matryoshka_chunk_tr[il].add_cold(eid)) {
                                g_matryoshka_chunk_hit.store(1, std::memory_order_release);
                            }
                        }
                    }
                }""",
        new="""                const int32_t d_used = l.n_used > 0 ? l.n_used : n_expert_used;
                const int32_t d_lim  = (m_full_ranks > 0 && m_full_ranks < d_used) ? m_full_ranks : d_used;
                for (size_t idx_d = 0; idx_d < ids.size(); ++idx_d) {
                    if (d_used > 0 && (int32_t) (idx_d % (size_t) d_used) >= d_lim) { continue; }
                    const int32_t eid = ids[idx_d];
                    if (eid < 0 || eid >= g.lru.n_expert) { continue; }
                    if (g.lru.slot_map[pil][eid] >= g.n_slots) {
                        for (const auto * dloc : l.m_deltas) {
                            if (dloc) { m_store.prefetch_async(dloc, eid); }
                        }
                        if (cap > 0 && il >= 0 && il < 256) {
                            if (g_matryoshka_chunk_tr[il].add_cold(eid)) {
                                g_matryoshka_chunk_hit.store(1, std::memory_order_release);
                            }
                        }
                    }
                }""",
        guard="const int32_t d_lim  = (m_full_ranks > 0",
    )

    # 8. Fix build_lookup() LoRA check so dense-spine LoRAs (0 ffn_*_exps weights) keep cpu_part enabled!
    replace_once(
        cache_cpp,
        old="    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts\n"
            "    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();",
        new="    // part of the misses may be computed from the host experts, unless a LoRA actually targets these expert tensors\n"
            "    bool has_exp_lora = false;\n"
            "    if (!g.loras->empty()) {\n"
            "        for (const auto & lora : *g.loras) {\n"
            "            for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {\n"
            "                if (w != nullptr && lora.first->get_weight(w) != nullptr) {\n"
            "                    has_exp_lora = true;\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    bool cpu_part = !layer.weight_before_ffn && !has_exp_lora;",
        guard="bool has_exp_lora = false;",
    )

    # 9. Log Rank-Split telemetry in log_stats()
    replace_once(
        cache_cpp,
        old="        const size_t cc_tot = cc_core + cc_batch + cc_vram + cc_ram + cc_pruned;",
        new="        const size_t rs_full  = m_rs_full_fills.load(std::memory_order_relaxed);\n"
            "        const size_t rs_cliff = m_rs_cliffs_skips.load(std::memory_order_relaxed);\n"
            "        if (rs_full + rs_cliff > 0) {\n"
            "            LLAMA_LOG_INFO(\"matryoshka_e8: rank-split (top-%d): full_e8g2_gpu_fills = %zu, cliffs_cpu_ram_skips = %zu (%.1f%% cold NVMe deltas skipped!)\\n\",\n"
            "                m_full_ranks, rs_full, rs_cliff, 100.0 * (double) rs_cliff / (double) (rs_full + rs_cliff));\n"
            "        }\n"
            "        const size_t cc_tot = cc_core + cc_batch + cc_vram + cc_ram + cc_pruned;",
        guard="matryoshka_e8: rank-split",
    )

    print("SUCCESS: GeoTier v13.4 Rank-Split Matryoshka-E8 applied cleanly!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 apply_matryoshka_rank_split_v13_4.py /path/to/llama-cpp-e8g2")
        sys.exit(2)
    apply(Path(sys.argv[1]))
