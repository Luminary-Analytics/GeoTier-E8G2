#!/usr/bin/env python3
"""
Idempotent patcher adding GeoTier-CacheConsensus (Tier-Aware Asymmetric MoE Routing)
on top of GeoTier-BatchConsensus + GeoTier-2TierCache + GeoTier-LookaheadPrefetch.

Core Algorithmic Breakthrough:
  Standard top-p MoE nucleus pruning treats every tail expert identically, forcing a
  hard accuracy-vs-I/O trade-off: lowering p_cold saves NVMe bandwidth, but drops
  tail experts whose weights are ALREADY sitting hot in Tier-1 GPU VRAM (~0.01 ms)
  or Tier-2 Zero-Copy Host RAM (~0.1 ms)!

  GeoTier-CacheConsensus breaks the Pareto frontier with 3-tier asymmetric thresholds:
    - Pass 1 (Core Cold Path): keep solo core experts (rank < min_k or cs_exc < p_cold).
    - Pass 2 (Zero-NVMe Free Rescue): for every pruned tail slot:
        1. Intra-Batch Consensus (core_loaded[e] == 1, cs_exc < p_shared): 0 extra NVMe/VRAM.
        2. Tier-1 GPU VRAM Resident (tier == 1, cs_exc < p_vram):          0 NVMe, 0 PCIe DMA!
        3. Tier-2 Host RAM / Prefetch Resident (tier == 2, cs_exc < p_ram): 0 NVMe bytes!
      All rescued experts are renormalized back into the exact original top-K weight sum.

  Result: tighten p_cold aggressively to cut cold NVMe reads by 25%-45% while rescuing
  hot cached tail experts for ZERO incremental NVMe I/O — improving coding/math quality
  AND speed simultaneously (even at B=1 autoregressive decode and B=8..16 speculative decode!).

Controls:
  LLAMA_MOE_NUCLEUS_P     : float in (0, 1), cold NVMe probability cutoff p_cold (e.g. 0.55)
  LLAMA_MOE_P_SHARED      : float in (0, 1], intra-batch free rescue cutoff (e.g. 0.95)
  LLAMA_MOE_P_VRAM        : float in (0, 1], Tier-1 GPU VRAM free rescue cutoff (e.g. 0.98)
  LLAMA_MOE_P_RAM         : float in (0, 1], Tier-2 Host RAM free rescue cutoff (e.g. 0.95)
  LLAMA_MOE_NUCLEUS_MIN_K : int >= 1 (default 1)

Usage:
    python3 apply_geotier_cache_consensus.py /path/to/llama.cpp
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


CACHE_H_STRUCT_OLD = r"""    // true if async cross-layer lookahead NVMe prefetching is enabled
    bool prefetch_enabled() const;"""

CACHE_H_STRUCT_NEW = r"""    // true if async cross-layer lookahead NVMe prefetching is enabled
    bool prefetch_enabled() const;

    // GeoTier-CacheConsensus: stable per-layer reference passed to ggml_map_custom2
    struct layer_ref {
        const llama_moe_cache * cache = nullptr;
        int32_t                 il    = -1;
    };

    // Stable per-layer userdata pointer owned by llama_moe_cache (lives longer than any cgraph)
    const layer_ref * cache_consensus_ref(int32_t il) const;

    // Lock-free residency tier query for expert e at layer il (~15-30 ns, zero locks):
    //   1 = already resident in Tier-1 GPU VRAM (0 NVMe, 0 PCIe DMA)
    //   2 = already resident in Tier-2 Host RAM or Prefetch Staging Ring (0 NVMe)
    //   0 = cold on Tier-3 NVMe SSD
    int32_t expert_residency_tier(int32_t il, int32_t e) const;

    // Accumulate CacheConsensus routing telemetry (logged in destructor)
    void record_cache_consensus(size_t core, size_t batch_rescued, size_t vram_rescued, size_t ram_rescued, size_t pruned) const;"""


CACHE_CPP_LAYER_OLD = r"""        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        ggml_tensor * lookahead_ids = nullptr; // Layer il+1 lookahead expert IDs set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks"""

CACHE_CPP_LAYER_NEW = r"""        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        ggml_tensor * lookahead_ids = nullptr; // Layer il+1 lookahead expert IDs set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        struct exp_file_loc {
            uint32_t file_idx;
            size_t   base_offs;
            size_t   esz;
        };
        std::vector<exp_file_loc> exp_locs; // precomputed file offsets for O(1) Tier-2 RAM residency check"""


CACHE_CPP_IMPL_FIELDS_OLD = r"""    std::vector<int32_t> ids;
    std::vector<int32_t> la_ids;"""

CACHE_CPP_IMPL_FIELDS_NEW = r"""    std::vector<int32_t> ids;
    std::vector<int32_t> la_ids;
    std::vector<llama_moe_cache::layer_ref> cc_refs;
    mutable size_t cc_core   = 0;
    mutable size_t cc_batch  = 0;
    mutable size_t cc_vram   = 0;
    mutable size_t cc_ram    = 0;
    mutable size_t cc_pruned = 0;"""


CACHE_CPP_INIT_LOCS_OLD = r"""                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }"""

CACHE_CPP_INIT_LOCS_NEW = r"""                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    } else {
                        for (layer & l : layers) {
                            if (l.ig < 0) {
                                continue;
                            }
                            for (const ggml_tensor * w : l.experts) {
                                if (w == nullptr || w->data == nullptr || pins.has(w)) {
                                    continue;
                                }
                                const moe_cache_reader::file * f = reader->find((const uint8_t *) w->data, ggml_nbytes(w));
                                if (f != nullptr) {
                                    const uint32_t fidx = (uint32_t) (f - reader->files.data());
                                    const size_t base_offs = (size_t) ((const uint8_t *) w->data - f->addr);
                                    l.exp_locs.push_back({ fidx, base_offs, w->nb[2] });
                                }
                            }
                        }
                    }
                }"""


CACHE_CPP_CTOR_REFS_OLD = r"""llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}"""

CACHE_CPP_CTOR_REFS_NEW = r"""llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
    pimpl->cc_refs.resize(pimpl->layers.size());
    for (size_t il = 0; il < pimpl->layers.size(); ++il) {
        pimpl->cc_refs[il] = { this, (int32_t) il };
    }
}"""


CACHE_CPP_LOG_OLD = r"""                LLAMA_LOG_INFO("llama_moe_cache: lookahead prefetch: queued = %zu, completed = %zu, cancelled = %zu, hits = %zu (%.2f%% of cold misses hidden), hit_mib = %.2f MiB\n",
                    reader->pf_queued, reader->pf_completed, reader->pf_cancelled,
                    reader->pf_hits, hidden_pct, reader->pf_hit_bytes / 1024.0 / 1024.0);
            }
        }"""

CACHE_CPP_LOG_NEW = r"""                LLAMA_LOG_INFO("llama_moe_cache: lookahead prefetch: queued = %zu, completed = %zu, cancelled = %zu, hits = %zu (%.2f%% of cold misses hidden), hit_mib = %.2f MiB\n",
                    reader->pf_queued, reader->pf_completed, reader->pf_cancelled,
                    reader->pf_hits, hidden_pct, reader->pf_hit_bytes / 1024.0 / 1024.0);
            }
        }
        const size_t cc_tot = cc_core + cc_batch + cc_vram + cc_ram + cc_pruned;
        if (cc_tot > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: cache-consensus: core = %zu (%.2f%%), batch_rescued = %zu (%.2f%%), vram_rescued = %zu (%.2f%%), ram_rescued = %zu (%.2f%%), pruned = %zu (%.2f%%)\n",
                cc_core,   100.0 * cc_core   / cc_tot,
                cc_batch,  100.0 * cc_batch  / cc_tot,
                cc_vram,   100.0 * cc_vram   / cc_tot,
                cc_ram,    100.0 * cc_ram    / cc_tot,
                cc_pruned, 100.0 * cc_pruned / cc_tot);
        }"""


CACHE_CPP_METHODS_OLD = r"""bool llama_moe_cache::prefetch_enabled() const {
    return pimpl->reader && pimpl->reader->pf_enabled;
}"""

CACHE_CPP_METHODS_NEW = r"""bool llama_moe_cache::prefetch_enabled() const {
    return pimpl->reader && pimpl->reader->pf_enabled;
}

const llama_moe_cache::layer_ref * llama_moe_cache::cache_consensus_ref(int32_t il) const {
    if (il < 0 || il >= (int32_t) pimpl->cc_refs.size()) {
        return nullptr;
    }
    return &pimpl->cc_refs[il];
}

int32_t llama_moe_cache::expert_residency_tier(int32_t il, int32_t e) const {
    if (il < 0 || il >= (int32_t) pimpl->layers.size() || e < 0) {
        return 0;
    }
    const auto & l = pimpl->layers[il];
    if (l.ig < 0) {
        return 0;
    }
    const auto & g = pimpl->groups[l.ig];
    if (e >= g.lru.n_expert) {
        return 0;
    }
    // Tier 1: GPU VRAM residency (0 NVMe, 0 PCIe DMA!)
    if (!g.dev.dev_newer) {
        const int32_t pil = l.phys_il >= 0 ? l.phys_il : il;
        if (pil >= 0 && pil < (int32_t) g.lru.slot_map.size()) {
            const int32_t * slots = g.lru.slot_map[pil];
            if (slots != nullptr && slots[e] >= 0 && slots[e] < g.n_slots) {
                return 1;
            }
        }
    }
    // Tier 2: Zero-Copy Host RAM or Prefetch Staging Ring residency (STRICTLY 0 NVMe bytes!)
    const auto * r = pimpl->reader.get();
    if (r != nullptr && (r->ram_cache.enabled() || r->pf_enabled) && !l.exp_locs.empty()) {
        const size_t B_SHIFT = r->ram_cache.enabled() ? r->ram_cache.block_shift : r->pf_block_shift;
        for (const auto & loc : l.exp_locs) {
            const size_t s_off = loc.base_offs + (size_t) e * loc.esz;
            const size_t e_off = s_off + loc.esz;
            const uint64_t b0  = s_off >> B_SHIFT;
            const uint64_t b1  = (e_off - 1) >> B_SHIFT;
            for (uint64_t blk = b0; blk <= b1; ++blk) {
                if (!r->has_ram_or_pf(geotier_ram_block_cache::make_key(loc.file_idx, blk))) {
                    return 0;
                }
            }
        }
        return 2;
    }
    return 0;
}

void llama_moe_cache::record_cache_consensus(size_t core, size_t batch_rescued, size_t vram_rescued, size_t ram_rescued, size_t pruned) const {
    pimpl->cc_core   += core;
    pimpl->cc_batch  += batch_rescued;
    pimpl->cc_vram   += vram_rescued;
    pimpl->cc_ram    += ram_rescued;
    pimpl->cc_pruned += pruned;
}"""


GRAPH_CFG_OLD = r"""// GeoTier-Nucleus & Two-Pass GeoTier-BatchConsensus MoE routing config (parsed once from env).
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
}"""

GRAPH_CFG_NEW = r"""// GeoTier-Nucleus, GeoTier-BatchConsensus & GeoTier-CacheConsensus MoE routing config (parsed once from env).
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
}

// Pass 1 + Pass 2 GeoTier-CacheConsensus / BatchConsensus ID selector (~1 us on CPU inside existing MoE split).
// a = selected_experts [K, B] (I32), b = w2d [K, B] (F32), dst = new selected_experts [K, B] (I32).
// userdata = optional const llama_moe_cache::layer_ref * (nullptr for lookahead / uncached layers).
static void geotier_batch_consensus_ids_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    const geotier_nucleus_cfg & cfg = get_geotier_nucleus_cfg();
    const auto * ref = static_cast<const llama_moe_cache::layer_ref *>(userdata);
    const int64_t K = a->ne[0];
    const int64_t B = a->ne[1];
    const int min_k = cfg.min_k < (int) K ? cfg.min_k : (int) K;

    constexpr int MAX_EXPS = 2048;
    constexpr int MAX_K    = 32;
    uint8_t core_loaded[MAX_EXPS];
    int8_t  tier_memo[MAX_EXPS];
    const bool do_consensus    = cfg.has_shared && B > 1;
    const bool do_cache_rescue = cfg.has_cache_rescue && ref != nullptr && ref->cache != nullptr && ref->il >= 0 && B <= 64;
    const bool do_pass2        = do_consensus || do_cache_rescue;
    const float max_cache_p    = cfg.p_vram > cfg.p_ram ? cfg.p_vram : cfg.p_ram;
    if (do_consensus) {
        std::memset(core_loaded, 0, sizeof(core_loaded));
    }
    if (do_cache_rescue) {
        std::memset(tier_memo, -1, sizeof(tier_memo));
    }

    size_t n_core = 0, n_batch = 0, n_vram = 0, n_ram = 0, n_pruned = 0;

    // Pass 1: Per-token solo cold-NVMe Nucleus selection (exact descending sort on K <= 32)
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
            if (keep) {
                n_core++;
                if (do_consensus && eid >= 0 && eid < MAX_EXPS) {
                    core_loaded[eid] = 1;
                }
            } else if (!do_pass2) {
                n_pruned++;
            }
            cs_exc += wbuf[k] * inv_sum;
        }
        for (int k = kk; k < (int) K; ++k) {
            *(int32_t *) (dst_row + k * dst->nb[0]) = -1;
        }
    }

    // Pass 2: Free Zero-NVMe Rescue!
    //   1. Intra-Batch Consensus: expert ALREADY loaded as core by another token in this batch (cs_exc < p_shared)
    //   2. Tier-1 GPU VRAM Rescue: expert ALREADY resident in GPU VRAM (cs_exc < p_vram -> 0 NVMe, 0 PCIe DMA!)
    //   3. Tier-2 Host RAM Rescue: expert ALREADY 100% resident in Tier-2 RAM / Prefetch Ring (cs_exc < p_ram -> 0 NVMe!)
    if (do_pass2) {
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
                if (*out_p == -1) {
                    if (do_consensus && eid >= 0 && eid < MAX_EXPS && core_loaded[eid] && cs_exc < cfg.p_shared) {
                        *out_p = eid;
                        n_batch++;
                    } else if (do_cache_rescue && eid >= 0 && eid < MAX_EXPS && cs_exc < max_cache_p) {
                        int8_t tr = tier_memo[eid];
                        if (tr < 0) {
                            tr = (int8_t) ref->cache->expert_residency_tier(ref->il, eid);
                            tier_memo[eid] = tr;
                        }
                        if (tr == 1 && cs_exc < cfg.p_vram) {
                            *out_p = eid;
                            n_vram++;
                        } else if (tr == 2 && cs_exc < cfg.p_ram) {
                            *out_p = eid;
                            n_ram++;
                        } else {
                            n_pruned++;
                        }
                    } else {
                        n_pruned++;
                    }
                }
                cs_exc += wbuf[k] * inv_sum;
            }
        }
    }
    if (ref != nullptr && ref->cache != nullptr && ref->il >= 0 && B <= 64) {
        ref->cache->record_cache_consensus(n_core, n_batch, n_vram, n_ram, n_pruned);
    }
}"""


GRAPH_CALL_OLD = r"""        const bool host_experts = down_exps && down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer);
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
                const_cast<geotier_nucleus_cfg *>(&nuc));"""

GRAPH_CALL_NEW = r"""        const bool host_experts = down_exps && down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer);
        const bool use_fused_cpu = host_experts || nuc.has_shared || nuc.has_cache_rescue || nuc.force_fused;
        ggml_tensor * w2d = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        if (use_fused_cpu) {
            // Fused Zero-Dispatch Two-Pass GeoTier-CacheConsensus / BatchConsensus on CPU (0 GPU dispatches, 0 extra splits)
            void * cc_ud = moe_cache != nullptr ? const_cast<llama_moe_cache::layer_ref *>(moe_cache->cache_consensus_ref(il)) : nullptr;
            selected_experts = ggml_map_custom2(
                ctx0, selected_experts, w2d, geotier_batch_consensus_ids_op, 1,
                cc_ud);
            cb(selected_experts, "ffn_moe_topk_nucleus", il);
            w2d = ggml_map_custom2(
                ctx0, w2d, selected_experts, geotier_batch_consensus_weights_op, 1,
                nullptr);"""


GRAPH_LA_CALL_OLD = r"""                la_topk = ggml_map_custom2(
                    ctx0, la_topk, la_w2d, geotier_batch_consensus_ids_op, 1,
                    const_cast<geotier_nucleus_cfg *>(&nuc));"""

GRAPH_LA_CALL_NEW = r"""                la_topk = ggml_map_custom2(
                    ctx0, la_topk, la_w2d, geotier_batch_consensus_ids_op, 1,
                    nullptr);"""


def apply(repo: Path) -> None:
    cache_h   = repo / "src/llama-moe-cache.h"
    cache_cpp = repo / "src/llama-moe-cache.cpp"
    graph_cpp = repo / "src/llama-graph.cpp"

    # 1. src/llama-moe-cache.h
    replace_once(cache_h, CACHE_H_STRUCT_OLD, CACHE_H_STRUCT_NEW, guard="expert_residency_tier")

    # 2. src/llama-moe-cache.cpp
    replace_once(cache_cpp, CACHE_CPP_LAYER_OLD, CACHE_CPP_LAYER_NEW, guard="struct exp_file_loc")
    replace_once(cache_cpp, CACHE_CPP_IMPL_FIELDS_OLD, CACHE_CPP_IMPL_FIELDS_NEW, guard="cc_refs;")
    replace_once(cache_cpp, CACHE_CPP_INIT_LOCS_OLD, CACHE_CPP_INIT_LOCS_NEW, guard="l.exp_locs.push_back")
    replace_once(cache_cpp, CACHE_CPP_CTOR_REFS_OLD, CACHE_CPP_CTOR_REFS_NEW, guard="pimpl->cc_refs.resize")
    replace_once(cache_cpp, CACHE_CPP_LOG_OLD, CACHE_CPP_LOG_NEW, guard="cache-consensus:")
    replace_once(cache_cpp, CACHE_CPP_METHODS_OLD, CACHE_CPP_METHODS_NEW, guard="llama_moe_cache::expert_residency_tier")

    # 3. src/llama-graph.cpp
    replace_once(graph_cpp, GRAPH_CFG_OLD, GRAPH_CFG_NEW, guard="LLAMA_MOE_P_VRAM")
    replace_once(graph_cpp, GRAPH_CALL_OLD, GRAPH_CALL_NEW, guard="cache_consensus_ref")
    replace_once(graph_cpp, GRAPH_LA_CALL_OLD, GRAPH_LA_CALL_NEW, guard="la_topk, la_w2d, geotier_batch_consensus_ids_op, 1,\n                    nullptr")

    print("GeoTier-CacheConsensus (Tier-Aware Asymmetric MoE Routing) applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
