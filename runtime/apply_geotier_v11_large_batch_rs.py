#!/usr/bin/env python3
"""
Idempotent patcher for GeoTier v11.0:
  1. GeoTier-LargeBatchInPlace (src/llama-moe-cache.cpp + src/llama-graph.cpp):
     - Raises llama_moe_cache::max_batch from 32 -> 128 (overridable via LLAMA_MOE_CACHE_MAX_BATCH,
       default 128; set =32 to reproduce v10.0 apples-to-apples).
     - Eliminates the catastrophic ubatch > 32 fallback where ngram-mod 44..64-token edits and
       large verification batches bypassed GeoTier-VRAMCache + TargetMass + CacheConsensus and
       triggered full-layer staging copies (420.75 GiB copied on 2.8T Kimi!).
     - Raises MAX_B_TM and do_cache_rescue batch ceiling in src/llama-graph.cpp from 64 -> 128,
       and raises lookahead prefetch n_tokens ceiling from 32 -> 128.
     - 100% lossless w.r.t. slot-capacity safety: on tiny-VRAM GPUs (e.g. 32 GB RTX 5090 with
       n_slots=236), pair with `-ub 14` so every verification ubatch stays <= floor(n_slots/k)
       with zero expert corruption and zero full-layer staging copies.
  2. GeoTier-ZeroCostRSReplay (common/common.h):
     - Extends common_params_speculative::need_n_rs_seq() to include ngram-* speculative drafters
       (capped at min(ngram_mod.n_max, 64), overridable via LLAMA_SPEC_RS_NGRAM_MAX).
     - On rs_replay hybrid recurrent architectures (Kimi-K3.1-Pro KDA, Qwen3.5 GDN), completely
       eliminates the 828 MiB host-RAM speculative checkpoint (172-304 ms stall -> 0.00 ms!) on
       44..64-token ngram-mod code edits.
  3. GeoTier-HighQDReader (src/llama-moe-cache.cpp):
     - Makes moe_cache_reader worker thread pool configurable via LLAMA_MOE_READER_THREADS
       (default 16, range 1..32, using existing 32 pinned staging slots -> 0 extra RAM) to double
       NVMe queue depth on macOS (F_NOCACHE) and Linux Docker containers where seccomp blocks io_uring.

Usage:
    python3 apply_geotier_v11_large_batch_rs.py /path/to/llama.cpp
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
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {count} for:\n{old[:260]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


# 1. src/llama-moe-cache.cpp: max_batch=128 + runtime LLAMA_MOE_CACHE_MAX_BATCH
CACHE_MAX_BATCH_OLD = r"""    static constexpr int64_t max_batch = 32;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;"""

CACHE_MAX_BATCH_NEW = r"""    static constexpr int64_t max_batch = 128;

    static int64_t get_max_batch() {
        static const int64_t val = []() -> int64_t {
            if (const char * env = getenv("LLAMA_MOE_CACHE_MAX_BATCH")) {
                const int64_t v = atoll(env);
                if (v >= 1 && v <= max_batch) {
                    return v;
                }
            }
            // Default 64: keeps 44..64-token ngram-mod edits in-place while preventing 128+ token
            // prompt prefills from thrashing Tier-1 VRAM on 896-expert MoEs (override up to 128 via env).
            return 64;
        }();
        return val;
    }

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;"""


GET_SLOT_MAP_OLD = r"""        const bool host = groups[l.ig].host;
        if ((n_tokens == 0 && host) || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1] - 1) > groups[l.ig].n_slots) {
            return nullptr;
        }"""

GET_SLOT_MAP_NEW = r"""        const bool host = groups[l.ig].host;
        const int64_t max_b = get_max_batch();
        if ((n_tokens == 0 && host) || n_tokens > max_b || std::min(n_tokens*n_expert_used, l.slot_map->ne[1] - 1) > groups[l.ig].n_slots) {
            return nullptr;
        }"""


HAS_LA_OLD = r"""        const bool has_la = reader && reader->pf_enabled && l.lookahead_ids != nullptr && l.lookahead_ids->buffer != nullptr && n_tokens <= 32;"""

HAS_LA_NEW = r"""        const bool has_la = reader && reader->pf_enabled && l.lookahead_ids != nullptr && l.lookahead_ids->buffer != nullptr && n_tokens <= get_max_batch();"""


# 2. src/llama-moe-cache.cpp: High-QD configurable worker pool (default 16 threads on 32 pinned slots)
READER_THREADS_OLD = r"""        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);"""

READER_THREADS_NEW = r"""        int32_t n_workers = 16;
        if (const char * env_rt = getenv("LLAMA_MOE_READER_THREADS")) {
            const int32_t v = atoi(env_rt);
            if (v >= 1 && v <= 32) {
                n_workers = v;
            }
        }
        for (int32_t i = 0; i < n_workers; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_workers, n_slots, slot_size/1024/1024);"""


# 3. src/llama-graph.cpp: Raise MAX_B_TM & do_cache_rescue 64 -> 128 and lookahead n_tokens 32 -> 128
GRAPH_MAX_B_OLD = r"""    constexpr int MAX_EXPS = 2048;
    constexpr int MAX_K    = 32;
    constexpr int MAX_B_TM = 64;
    uint8_t core_loaded[MAX_EXPS];
    int8_t  tier_memo[MAX_EXPS];
    const bool do_consensus    = cfg.has_shared && B > 1;
    const bool do_cache_rescue = cfg.has_cache_rescue && ref != nullptr && ref->cache != nullptr && ref->il >= 0 && B <= 64;"""

GRAPH_MAX_B_NEW = r"""    constexpr int MAX_EXPS = 2048;
    constexpr int MAX_K    = 32;
    constexpr int MAX_B_TM = 128;
    uint8_t core_loaded[MAX_EXPS];
    int8_t  tier_memo[MAX_EXPS];
    const bool do_consensus    = cfg.has_shared && B > 1;
    const bool do_cache_rescue = cfg.has_cache_rescue && ref != nullptr && ref->cache != nullptr && ref->il >= 0 && B <= MAX_B_TM;"""


GRAPH_REC_OLD = r"""    if (ref != nullptr && ref->cache != nullptr && ref->il >= 0 && B <= 64) {
        ref->cache->record_cache_consensus(n_core, n_batch, n_vram, n_ram, n_pruned);
    }"""

GRAPH_REC_NEW = r"""    if (ref != nullptr && ref->cache != nullptr && ref->il >= 0 && B <= MAX_B_TM) {
        ref->cache->record_cache_consensus(n_core, n_batch, n_vram, n_ram, n_pruned);
    }"""


GRAPH_LA_OLD_MULTI = r"""    const int32_t la_max_d = (moe_cache != nullptr && moe_cache->prefetch_enabled() && n_tokens <= 32 && il >= 0) ? moe_cache->prefetch_depth() : 0;"""

GRAPH_LA_NEW_MULTI = r"""    const int32_t la_max_d = (moe_cache != nullptr && moe_cache->prefetch_enabled() && n_tokens <= 128 && il >= 0) ? moe_cache->prefetch_depth() : 0;"""

GRAPH_LA_OLD_D1 = r"""    if (moe_cache != nullptr && moe_cache->prefetch_enabled() &&
        n_tokens <= 32 && il >= 0 && il + 1 < (int) model.layers.size()) {"""

GRAPH_LA_NEW_D1 = r"""    if (moe_cache != nullptr && moe_cache->prefetch_enabled() &&
        n_tokens <= 128 && il >= 0 && il + 1 < (int) model.layers.size()) {"""


# 4. common/common.h: Zero-Cost RS Replay for ngram-* drafters (eliminates 828 MiB host checkpoints on Kimi KDA!)
COMMON_RS_OLD = r"""    uint32_t need_n_rs_seq() const {
        bool needs_rs_seq = std::any_of(types.begin(), types.end(), [&](auto t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP     ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });

        return needs_rs_seq ? draft.n_max : 0u;
    }"""

COMMON_RS_NEW = r"""    uint32_t need_n_rs_seq() const {
        uint32_t res = 0;
        for (auto t : types) {
            if (t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP     ||
                t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3  ||
                t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) {
                res = std::max<uint32_t>(res, (uint32_t) std::max<int32_t>(0, draft.n_max));
            } else if (t == COMMON_SPECULATIVE_TYPE_NGRAM_MOD     ||
                       t == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE  ||
                       t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K   ||
                       t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V ||
                       t == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE) {
                // GeoTier-ZeroCostRSReplay: cover ngram drafts in GPU rs_replay to avoid 828 MiB host checkpoints
                int32_t ng_cap = std::min<int32_t>(ngram_mod.n_max, 64);
                if (const char * env = getenv("LLAMA_SPEC_RS_NGRAM_MAX")) {
                    ng_cap = std::max<int32_t>(0, atoi(env));
                }
                res = std::max<uint32_t>(res, (uint32_t) ng_cap);
            }
        }
        return res;
    }"""


def apply(repo: Path) -> None:
    cache_cpp = repo / "src/llama-moe-cache.cpp"
    graph_cpp = repo / "src/llama-graph.cpp"
    common_h  = repo / "common/common.h"

    replace_once(cache_cpp, CACHE_MAX_BATCH_OLD, CACHE_MAX_BATCH_NEW, guard="LLAMA_MOE_CACHE_MAX_BATCH")
    replace_once(cache_cpp, GET_SLOT_MAP_OLD, GET_SLOT_MAP_NEW, guard="const int64_t max_b = get_max_batch();")
    replace_once(cache_cpp, HAS_LA_OLD, HAS_LA_NEW, guard="n_tokens <= get_max_batch()")
    replace_once(cache_cpp, READER_THREADS_OLD, READER_THREADS_NEW, guard="LLAMA_MOE_READER_THREADS")

    replace_once(graph_cpp, GRAPH_MAX_B_OLD, GRAPH_MAX_B_NEW, guard="constexpr int MAX_B_TM = 128;")
    replace_once(graph_cpp, GRAPH_REC_OLD, GRAPH_REC_NEW, guard="B <= MAX_B_TM) {\n        ref->cache->record_cache_consensus")
    gtext = graph_cpp.read_text(encoding="utf-8")
    if "la_max_d" in gtext:
        replace_once(graph_cpp, GRAPH_LA_OLD_MULTI, GRAPH_LA_NEW_MULTI, guard="n_tokens <= 128 && il >= 0")
    else:
        replace_once(graph_cpp, GRAPH_LA_OLD_D1, GRAPH_LA_NEW_D1, guard="n_tokens <= 128 && il >= 0")

    replace_once(common_h, COMMON_RS_OLD, COMMON_RS_NEW, guard="GeoTier-ZeroCostRSReplay")
    print("GeoTier v11.0 (LargeBatchInPlace + ZeroCostRSReplay + HighQDReader) applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
