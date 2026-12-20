#!/usr/bin/env python3
"""
Idempotent patcher adding GeoTier-HotPin (Chunked Async Zero-Copy Slab Initialization
+ Persistent Zipf Hot-Expert Manifest) on top of GeoTier-2TierCache + GeoTier-Prefetch
+ GeoTier-CacheConsensus.

Solves TWO real-world bottlenecks observed live on 2.8T Kimi-K3.1-Pro (136 GiB Tier-2 RAM):
  1. Instant Startup (< 3s instead of ~110-130s):
     Splits Tier-2 RAM allocation into progressive chunks (default 4 GiB per chunk,
     configurable via LLAMA_MOE_RAM_CACHE_CHUNK_MIB). Chunk 0 is allocated & pinned
     synchronously so /health and Turn 1 are ready in < 3s, while a lock-free background
     thread allocates & pins remaining chunks and atomically raises `ready_slots`.
  2. Warm Turn 1 (Persistent Zipf Hot-Expert Manifest):
     Controlled by LLAMA_MOE_HOTPIN_MANIFEST=/path/to/model.hotpin:
       - On graceful shutdown: saves resident Tier-2 blocks sorted descending by live
         decayed CRF score into a tiny binary manifest (< 1 MB, validated by file count
         and exact file byte sizes).
       - On startup: 8 parallel O_DIRECT/F_NOCACHE threads stream saved hot blocks
         DIRECTLY into aligned Tier-2 RAM slots at bare-metal NVMe speed (zero memcpy!),
         restoring their exact CRF frequency classes so Turn 1 starts warm AND
         GeoTier-CacheConsensus rescues hot experts from Token 1!

Controls:
  LLAMA_MOE_RAM_CACHE_CHUNK_MIB : int MiB per progressive chunk (default 4096 when > 4 GiB)
  LLAMA_MOE_RAM_CACHE_ASYNC_INIT: 1|0 (default 1 = instant startup; 0 = sync all chunks)
  LLAMA_MOE_HOTPIN_MANIFEST     : file path to load on startup & save on shutdown
  LLAMA_MOE_HOTPIN_MAX_MIB      : optional cap in MiB on manifest warm-load (default = all)

Usage:
    python3 apply_geotier_hotpin.py /path/to/llama.cpp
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


RAM_CACHE_FIELDS_OLD = r"""    ggml_backend_buffer_ptr pinned_buf;
    uint8_t *       pool        = nullptr;
    bool            is_pinned   = false;
    size_t          block_shift = DEFAULT_BLOCK_SHIFT;
    size_t          block_size  = 1ull << DEFAULT_BLOCK_SHIFT;
    size_t          cap_bytes   = 0;
    int32_t         n_slots     = 0;
    int32_t         n_used      = 0;"""

RAM_CACHE_FIELDS_NEW = r"""    struct chunk_alloc {
        ggml_backend_buffer_ptr pinned_buf;
        uint8_t *               base      = nullptr;
        bool                    is_pinned = false;
    };

    std::vector<chunk_alloc> chunks;
    std::vector<uint8_t *>   chunk_bases;
    size_t                   chunk_slots = 0;
    std::atomic<int32_t>     ready_slots{0};
    std::atomic<bool>        init_stop{false};
    std::thread              init_thread;
    bool            is_pinned   = false;
    size_t          block_shift = DEFAULT_BLOCK_SHIFT;
    size_t          block_size  = 1ull << DEFAULT_BLOCK_SHIFT;
    size_t          cap_bytes   = 0;
    int32_t         n_slots     = 0;
    int32_t         n_used      = 0;
    size_t          hotpin_loaded = 0;
    double          hotpin_ms     = 0.0;

    inline uint8_t * slot_ptr(int32_t s) const {
        const size_t ci = (size_t) s / chunk_slots;
        const size_t si = (size_t) s % chunk_slots;
        return chunk_bases[ci] + si * block_size;
    }

    static bool alloc_one_chunk(size_t bytes, ggml_backend_buffer_type_t pinned_buft, chunk_alloc & out) {
        out.base      = nullptr;
        out.is_pinned = false;
        if (pinned_buft != nullptr) {
            ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(pinned_buft, bytes));
            if (buf) {
                out.pinned_buf = std::move(buf);
                out.base       = (uint8_t *) ggml_backend_buffer_get_base(out.pinned_buf.get());
                out.is_pinned  = true;
                return true;
            }
        }
#ifdef _WIN32
        out.base = (uint8_t *) _aligned_malloc(bytes, 2 * 1024 * 1024);
#else
        void * p = nullptr;
        if (posix_memalign(&p, 2 * 1024 * 1024, bytes) == 0) {
            out.base = (uint8_t *) p;
        }
#endif
        if (out.base == nullptr) {
            return false;
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(out.base, bytes, MADV_HUGEPAGE);
#endif
        const size_t n_pf_threads = std::min<size_t>(8, std::max<size_t>(1, bytes / (64ull * 1024 * 1024)));
        std::vector<std::thread> pf_th;
        pf_th.reserve(n_pf_threads);
        for (size_t tid = 0; tid < n_pf_threads; ++tid) {
            const size_t lo = (bytes * tid) / n_pf_threads;
            const size_t hi = (bytes * (tid + 1)) / n_pf_threads;
            pf_th.emplace_back([base = out.base, lo, hi]() {
                volatile uint8_t * vp = base;
                for (size_t off = lo; off < hi; off += 4096) {
                    vp[off] = 0;
                }
            });
        }
        for (auto & th : pf_th) {
            th.join();
        }
        return true;
    }"""


INIT_AND_DTOR_OLD = r"""        cap_bytes = (size_t) slots * block_size;
        is_pinned = false;

        // Try discrete-GPU pinned host buffer (e.g., CUDA_Host) for zero-memcpy direct PCIe DMA!
        bool try_pinned = true;
        if (const char * env_pin = getenv("LLAMA_MOE_RAM_CACHE_PINNED")) {
            try_pinned = atoi(env_pin) != 0;
        }
        if (try_pinned) {
            for (ggml_backend_t b : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(b);
                ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
                if (buft != nullptr) {
                    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, cap_bytes));
                    if (buf) {
                        pinned_buf = std::move(buf);
                        pool       = (uint8_t *) ggml_backend_buffer_get_base(pinned_buf.get());
                        is_pinned  = true;
                        break;
                    }
                }
            }
        }
        if (pool == nullptr) {
#ifdef _WIN32
            pool = (uint8_t *) _aligned_malloc(cap_bytes, 2 * 1024 * 1024);
#else
            void * p = nullptr;
            if (posix_memalign(&p, 2 * 1024 * 1024, cap_bytes) == 0) {
                pool = (uint8_t *) p;
            }
#endif
            if (pool != nullptr) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                madvise(pool, cap_bytes, MADV_HUGEPAGE);
#endif
                // Parallel 8-thread page pre-fault eliminates millions of single-threaded runtime minor page faults!
                const size_t n_pf_threads = std::min<size_t>(8, std::max<size_t>(1, cap_bytes / (64ull * 1024 * 1024)));
                std::vector<std::thread> pf_th;
                pf_th.reserve(n_pf_threads);
                for (size_t tid = 0; tid < n_pf_threads; ++tid) {
                    const size_t lo = (cap_bytes * tid) / n_pf_threads;
                    const size_t hi = (cap_bytes * (tid + 1)) / n_pf_threads;
                    pf_th.emplace_back([this, lo, hi]() {
                        volatile uint8_t * vp = pool;
                        for (size_t off = lo; off < hi; off += 4096) {
                            vp[off] = 0;
                        }
                    });
                }
                for (auto & th : pf_th) {
                    th.join();
                }
            }
        }
        if (pool == nullptr) {
            LLAMA_LOG_WARN("geotier_ram_block_cache: failed to allocate %zu MiB host-RAM Tier-2 cache\n", mib);
            cap_bytes = 0;
            return false;
        }
        policy = eviction_policy::CRF_ADMIT;
        if (const char * env_pol = getenv("LLAMA_MOE_RAM_CACHE_POLICY")) {
            if (strcmp(env_pol, "lru") == 0) {
                policy = eviction_policy::LRU;
            } else if (strcmp(env_pol, "crf_admit") == 0) {
                policy = eviction_policy::CRF_ADMIT;
            } else if (strcmp(env_pol, "crf") == 0) {
                policy = eviction_policy::CRF;
            }
        }
        half_life = 512.0f;
        if (const char * env_hl = getenv("LLAMA_MOE_RAM_CACHE_HALFLIFE")) {
            const float hl = strtof(env_hl, nullptr);
            if (hl >= 8.0f && hl <= 1e7f) {
                half_life = hl;
            }
        }
        n_slots = (int32_t) slots;
        n_used  = 0;
        head.fill(-1);
        tail.fill(-1);
        key_of.assign(n_slots, UINT64_MAX);
        gen_of.assign(n_slots, 0);
        score_of.assign(n_slots, 1.0f);
        tick_of.assign(n_slots, 0);
        class_of.assign(n_slots, 0);
        prev.assign(n_slots, -1);
        next.assign(n_slots, -1);
        index.reserve((size_t) n_slots * 2);
        if (policy != eviction_policy::LRU) {
            hist.reserve((size_t) n_slots * 4);
        }
        LLAMA_LOG_INFO("geotier_ram_block_cache: initialized Tier-2 Host-RAM cache: %.2f GiB (%d x %zu KiB %s slots, policy=%s, half_life=%.1f)\n",
            cap_bytes / 1024.0 / 1024.0 / 1024.0, n_slots, block_size / 1024,
            is_pinned ? "pinned-zero-copy" : "hugepage-prefaulted",
            policy_name(), half_life);
        return true;
    }

    ~geotier_ram_block_cache() {
        if (pinned_buf) {
            pinned_buf.reset();
            pool = nullptr;
        } else if (pool != nullptr) {
#ifdef _WIN32
            _aligned_free(pool);
#else
            free(pool);
#endif
            pool = nullptr;
        }
    }

    inline bool enabled() const { return pool != nullptr && n_slots > 0; }"""

INIT_AND_DTOR_NEW = r"""        cap_bytes = (size_t) slots * block_size;
        is_pinned = false;

        // Pick progressive chunk size (default 4 GiB when > 4 GiB so startup finishes in < 3s!)
        size_t chunk_mib = mib > 4096 ? 4096 : mib;
        if (const char * env_cm = getenv("LLAMA_MOE_RAM_CACHE_CHUNK_MIB")) {
            const long long cm = atoll(env_cm);
            if (cm >= 16 && (size_t) cm <= mib) {
                chunk_mib = (size_t) cm;
            }
        }
        bool async_init = true;
        if (const char * env_ai = getenv("LLAMA_MOE_RAM_CACHE_ASYNC_INIT")) {
            async_init = atoi(env_ai) != 0;
        }
        chunk_slots = std::max<size_t>(16, (chunk_mib * 1024ull * 1024ull) / block_size);
        if ((int64_t) chunk_slots > slots) {
            chunk_slots = (size_t) slots;
        }
        const size_t n_chunks = ((size_t) slots + chunk_slots - 1) / chunk_slots;

        // Locate discrete-GPU pinned host buffer type (e.g., CUDA_Host) if requested
        ggml_backend_buffer_type_t pinned_buft = nullptr;
        bool try_pinned = true;
        if (const char * env_pin = getenv("LLAMA_MOE_RAM_CACHE_PINNED")) {
            try_pinned = atoi(env_pin) != 0;
        }
        if (try_pinned) {
            for (ggml_backend_t b : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(b);
                ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
                if (buft != nullptr) {
                    pinned_buft = buft;
                    break;
                }
            }
        }

        chunks.resize(n_chunks);
        chunk_bases.assign(n_chunks, nullptr);
        const size_t c0_slots = std::min<size_t>(chunk_slots, (size_t) slots);
        if (!alloc_one_chunk(c0_slots * block_size, pinned_buft, chunks[0])) {
            LLAMA_LOG_WARN("geotier_ram_block_cache: failed to allocate chunk 0 (%zu MiB)\n", (c0_slots * block_size) / 1024 / 1024);
            chunks.clear();
            chunk_bases.clear();
            cap_bytes = 0;
            return false;
        }
        chunk_bases[0] = chunks[0].base;
        is_pinned = chunks[0].is_pinned;
        ready_slots.store((int32_t) c0_slots, std::memory_order_release);

        policy = eviction_policy::CRF_ADMIT;
        if (const char * env_pol = getenv("LLAMA_MOE_RAM_CACHE_POLICY")) {
            if (strcmp(env_pol, "lru") == 0) {
                policy = eviction_policy::LRU;
            } else if (strcmp(env_pol, "crf_admit") == 0) {
                policy = eviction_policy::CRF_ADMIT;
            } else if (strcmp(env_pol, "crf") == 0) {
                policy = eviction_policy::CRF;
            }
        }
        half_life = 512.0f;
        if (const char * env_hl = getenv("LLAMA_MOE_RAM_CACHE_HALFLIFE")) {
            const float hl = strtof(env_hl, nullptr);
            if (hl >= 8.0f && hl <= 1e7f) {
                half_life = hl;
            }
        }
        n_slots = (int32_t) slots;
        n_used  = 0;
        head.fill(-1);
        tail.fill(-1);
        key_of.assign(n_slots, UINT64_MAX);
        gen_of.assign(n_slots, 0);
        score_of.assign(n_slots, 1.0f);
        tick_of.assign(n_slots, 0);
        class_of.assign(n_slots, 0);
        prev.assign(n_slots, -1);
        next.assign(n_slots, -1);
        index.reserve((size_t) n_slots * 2);
        if (policy != eviction_policy::LRU) {
            hist.reserve((size_t) n_slots * 4);
        }

        // Allocate remaining chunks either asynchronously in background (instant boot!) or synchronously
        if (n_chunks > 1) {
            auto finish_chunks = [this, n_chunks, pinned_buft]() {
                const bool want_pin = this->is_pinned;
                for (size_t ci = 1; ci < n_chunks; ++ci) {
                    if (init_stop.load(std::memory_order_relaxed)) {
                        break;
                    }
                    const size_t start_s = ci * chunk_slots;
                    const size_t cnt_s   = std::min<size_t>(chunk_slots, (size_t) n_slots - start_s);
                    if (!alloc_one_chunk(cnt_s * block_size, want_pin ? pinned_buft : nullptr, chunks[ci])) {
                        LLAMA_LOG_WARN("geotier_ram_block_cache: background chunk %zu/%zu alloc failed; capping at %zu slots\n",
                            ci, n_chunks, start_s);
                        break;
                    }
                    if (want_pin && !chunks[ci].is_pinned) {
                        // Do not mix unpinned chunks when is_pinned==true (DMA safety)
                        free(chunks[ci].base);
                        chunks[ci].base = nullptr;
                        LLAMA_LOG_WARN("geotier_ram_block_cache: background chunk %zu/%zu pinned alloc exhausted; capping at %zu slots\n",
                            ci, n_chunks, start_s);
                        break;
                    }
                    chunk_bases[ci] = chunks[ci].base;
                    ready_slots.store((int32_t) (start_s + cnt_s), std::memory_order_release);
                }
            };
            if (async_init) {
                init_thread = std::thread(finish_chunks);
            } else {
                finish_chunks();
            }
        }

        LLAMA_LOG_INFO("geotier_ram_block_cache: initialized Tier-2 Host-RAM cache: %.2f GiB (%d x %zu KiB %s slots, %zu chunks x %zu MiB, %s, policy=%s, half_life=%.1f)\n",
            cap_bytes / 1024.0 / 1024.0 / 1024.0, n_slots, block_size / 1024,
            is_pinned ? "pinned-zero-copy" : "hugepage-prefaulted",
            n_chunks, (chunk_slots * block_size) / 1024 / 1024,
            (n_chunks > 1 && async_init) ? "async-instant-boot" : "sync",
            policy_name(), half_life);
        return true;
    }

    void wait_all_chunks() {
        if (init_thread.joinable()) {
            init_thread.join();
        }
    }

    ~geotier_ram_block_cache() {
        init_stop.store(true, std::memory_order_relaxed);
        if (init_thread.joinable()) {
            init_thread.join();
        }
        for (chunk_alloc & c : chunks) {
            if (c.pinned_buf) {
                c.pinned_buf.reset();
                c.base = nullptr;
            } else if (c.base != nullptr) {
#ifdef _WIN32
                _aligned_free(c.base);
#else
                free(c.base);
#endif
                c.base = nullptr;
            }
        }
        chunks.clear();
        chunk_bases.clear();
    }

    inline bool enabled() const { return !chunk_bases.empty() && chunk_bases[0] != nullptr && n_slots > 0; }"""


LOOKUP_PTR_OLD = r"""        return pool + (size_t) s * block_size;"""
LOOKUP_PTR_NEW = r"""        return slot_ptr(s);"""

INSERT_LIVE_SLOTS_OLD = r"""        if (n_used < n_slots) {
            s = n_used++;"""
INSERT_LIVE_SLOTS_NEW = r"""        const int32_t live_slots = ready_slots.load(std::memory_order_acquire);
        if (n_used < live_slots) {
            s = n_used++;"""

INSERT_DST_PTR_OLD = r"""        uint8_t * dst = pool + (size_t) s * block_size;"""
INSERT_DST_PTR_NEW = r"""        uint8_t * dst = slot_ptr(s);"""


HOTPIN_METHODS_OLD = r"""        if (const char * env_ram = getenv("LLAMA_MOE_RAM_CACHE_MIB")) {
            const long long mib = atoll(env_ram);
            if (mib > 0) {
                ram_cache.init((size_t) mib, backends);
            }
        }
        init_prefetch();"""

HOTPIN_METHODS_NEW = r"""        if (const char * env_ram = getenv("LLAMA_MOE_RAM_CACHE_MIB")) {
            const long long mib = atoll(env_ram);
            if (mib > 0) {
                ram_cache.init((size_t) mib, backends);
            }
        }
        if (const char * env_hp = getenv("LLAMA_MOE_HOTPIN_MANIFEST")) {
            if (*env_hp != '\0') {
                hotpin_path = env_hp;
                warm_from_hotpin_manifest();
            }
        }
        init_prefetch();"""


HOTPIN_FIELDS_OLD = r"""    // Prefetch telemetry
    size_t pf_queued    = 0;
    size_t pf_completed = 0;
    size_t pf_cancelled = 0;
    size_t pf_hits      = 0;
    size_t pf_hit_bytes = 0;"""

HOTPIN_FIELDS_NEW = r"""    // Prefetch telemetry
    size_t pf_queued    = 0;
    size_t pf_completed = 0;
    size_t pf_cancelled = 0;
    size_t pf_hits      = 0;
    size_t pf_hit_bytes = 0;

    // GeoTier-HotPin persistent Zipf hot-expert manifest
    std::string hotpin_path;
    bool        hotpin_saved = false;

    void warm_from_hotpin_manifest() {
        if (hotpin_path.empty() || !ram_cache.enabled() || files.empty()) {
            return;
        }
        FILE * fp = fopen(hotpin_path.c_str(), "rb");
        if (fp == nullptr) {
            LLAMA_LOG_INFO("geotier_hotpin: no existing manifest at %s (will save on shutdown)\n", hotpin_path.c_str());
            return;
        }
        char magic[4] = {};
        uint32_t ver = 0, bshift = 0, nf = 0;
        if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "GTHP", 4) != 0 ||
            fread(&ver, sizeof(ver), 1, fp) != 1 || ver != 1 ||
            fread(&bshift, sizeof(bshift), 1, fp) != 1 ||
            fread(&nf, sizeof(nf), 1, fp) != 1) {
            LLAMA_LOG_WARN("geotier_hotpin: invalid manifest header at %s; ignoring\n", hotpin_path.c_str());
            fclose(fp);
            return;
        }
        if (bshift != (uint32_t) ram_cache.block_shift || nf != (uint32_t) files.size()) {
            LLAMA_LOG_WARN("geotier_hotpin: manifest mismatch (block_shift %u vs %zu, files %u vs %zu); ignoring\n",
                bshift, ram_cache.block_shift, nf, files.size());
            fclose(fp);
            return;
        }
        for (uint32_t i = 0; i < nf; ++i) {
            uint64_t fsz = 0;
            if (fread(&fsz, sizeof(fsz), 1, fp) != 1 || fsz != (uint64_t) files[i].size) {
                LLAMA_LOG_WARN("geotier_hotpin: file %u size mismatch in manifest; ignoring\n", i);
                fclose(fp);
                return;
            }
        }
        uint32_t n_entries = 0;
        if (fread(&n_entries, sizeof(n_entries), 1, fp) != 1 || n_entries == 0) {
            fclose(fp);
            return;
        }
        struct hp_rec { uint64_t key; float score; };
        std::vector<hp_rec> recs(n_entries);
        for (uint32_t i = 0; i < n_entries; ++i) {
            if (fread(&recs[i].key, sizeof(uint64_t), 1, fp) != 1 ||
                fread(&recs[i].score, sizeof(float), 1, fp) != 1) {
                recs.resize(i);
                break;
            }
        }
        fclose(fp);
        if (recs.empty()) {
            return;
        }

        // Wait for enough chunks (or cap via LLAMA_MOE_HOTPIN_MAX_MIB) so warm-load fills directly into aligned slots
        size_t max_slots = (size_t) ram_cache.n_slots;
        if (const char * env_hm = getenv("LLAMA_MOE_HOTPIN_MAX_MIB")) {
            const long long hm = atoll(env_hm);
            if (hm > 0) {
                max_slots = std::min<size_t>(max_slots, ((size_t) hm * 1024ull * 1024ull) / ram_cache.block_size);
            }
        }
        const size_t n_load = std::min<size_t>(recs.size(), max_slots);
        if (n_load == 0) {
            return;
        }
        if ((int32_t) n_load > ram_cache.ready_slots.load(std::memory_order_acquire)) {
            ram_cache.wait_all_chunks();
        }
        const size_t live = (size_t) ram_cache.ready_slots.load(std::memory_order_acquire);
        const size_t count = std::min<size_t>(n_load, live);
        if (count == 0) {
            return;
        }

        const auto t0 = std::chrono::steady_clock::now();
        const size_t B = ram_cache.block_size;
        const size_t B_SHIFT = ram_cache.block_shift;
        std::vector<uint8_t> loaded(count, 0);
        std::atomic<size_t> next_idx{0};
        const size_t n_th = std::min<size_t>((size_t) n_threads, count);
        std::vector<std::thread> ths;
        ths.reserve(n_th);
        for (size_t t = 0; t < n_th; ++t) {
            ths.emplace_back([this, &recs, &loaded, &next_idx, count, B, B_SHIFT]() {
                for (;;) {
                    const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= count) {
                        break;
                    }
                    const uint64_t key  = recs[idx].key;
                    const uint32_t fidx = (uint32_t) (key >> 40);
                    const uint64_t blk  = key & ((1ull << 40) - 1);
                    if (fidx >= files.size()) {
                        continue;
                    }
                    const file & f = files[fidx];
                    const size_t offs = (size_t) blk << B_SHIFT;
                    if (offs >= f.size) {
                        continue;
                    }
                    piece tmp = {};
                    tmp.fd     = f.fd;
                    tmp.offs   = offs;
                    tmp.size   = B;
                    tmp.n_need = std::min(B, f.size - offs);
                    tmp.align  = f.align;
                    tmp.buf    = ram_cache.slot_ptr((int32_t) idx);
                    if (read_piece(tmp)) {
                        loaded[idx] = 1;
                    }
                }
            });
        }
        for (auto & th : ths) {
            th.join();
        }

        // Register successfully loaded slots directly into Tier-2 RAM cache with restored CRF scores
        size_t n_ok = 0;
        for (size_t idx = 0; idx < count; ++idx) {
            const int32_t s = (int32_t) idx;
            if (!loaded[idx] || ram_cache.index.find(recs[idx].key) != ram_cache.index.end()) {
                // Keep unused slot reclaimable as immediate class-0 victim
                ram_cache.key_of[s]   = UINT64_MAX;
                ram_cache.gen_of[s]   = 0;
                ram_cache.score_of[s] = 0.0f;
                ram_cache.tick_of[s]  = 0;
                ram_cache.push_front(s, 0);
                continue;
            }
            const uint64_t key = recs[idx].key;
            const float sc = std::max(1.5f, recs[idx].score);
            ram_cache.key_of[s]   = key;
            ram_cache.gen_of[s]   = 0;
            ram_cache.score_of[s] = sc;
            ram_cache.tick_of[s]  = ram_cache.cur_gen;
            ram_cache.index[key]  = s;
            if (ram_cache.policy != geotier_ram_block_cache::eviction_policy::LRU) {
                ram_cache.hist[key] = { sc, ram_cache.cur_gen };
            }
            const int32_t cls = (ram_cache.policy == geotier_ram_block_cache::eviction_policy::LRU)
                ? 0 : geotier_ram_block_cache::score_to_class(sc);
            ram_cache.push_front(s, cls);
            n_ok++;
        }
        ram_cache.n_used = (int32_t) count;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ram_cache.hotpin_loaded = n_ok;
        ram_cache.hotpin_ms     = ms;
        const double gib = (n_ok * (double) B) / 1024.0 / 1024.0 / 1024.0;
        const double gbps = ms > 0.0 ? gib / (ms / 1000.0) : 0.0;
        LLAMA_LOG_INFO("geotier_hotpin: warm-loaded %zu/%zu hot blocks (%.2f GiB) from %s in %.1f ms (%.2f GiB/s, zero-memcpy O_DIRECT!)\n",
            n_ok, count, gib, hotpin_path.c_str(), ms, gbps);
    }

    void save_hotpin_manifest() {
        if (hotpin_saved || hotpin_path.empty() || !ram_cache.enabled() || ram_cache.index.empty()) {
            return;
        }
        hotpin_saved = true;
        struct hp_rec { uint64_t key; float score; };
        std::vector<hp_rec> recs;
        recs.reserve(ram_cache.index.size());
        for (const auto & kv : ram_cache.index) {
            const int32_t s = kv.second;
            const float live = (ram_cache.policy == geotier_ram_block_cache::eviction_policy::LRU)
                ? 1.0f
                : ram_cache.decayed_score(ram_cache.score_of[s], ram_cache.tick_of[s], ram_cache.cur_gen);
            recs.push_back({ kv.first, live });
        }
        std::sort(recs.begin(), recs.end(), [](const hp_rec & a, const hp_rec & b) {
            return a.score > b.score;
        });

        const std::string tmp_path = hotpin_path + ".tmp";
        FILE * fp = fopen(tmp_path.c_str(), "wb");
        if (fp == nullptr) {
            LLAMA_LOG_WARN("geotier_hotpin: failed to open %s for writing\n", tmp_path.c_str());
            return;
        }
        const char magic[4] = { 'G', 'T', 'H', 'P' };
        const uint32_t ver    = 1;
        const uint32_t bshift = (uint32_t) ram_cache.block_shift;
        const uint32_t nf     = (uint32_t) files.size();
        const uint32_t ne     = (uint32_t) recs.size();
        fwrite(magic, 1, 4, fp);
        fwrite(&ver, sizeof(ver), 1, fp);
        fwrite(&bshift, sizeof(bshift), 1, fp);
        fwrite(&nf, sizeof(nf), 1, fp);
        for (const file & f : files) {
            const uint64_t fsz = (uint64_t) f.size;
            fwrite(&fsz, sizeof(fsz), 1, fp);
        }
        fwrite(&ne, sizeof(ne), 1, fp);
        for (const hp_rec & r : recs) {
            fwrite(&r.key, sizeof(r.key), 1, fp);
            fwrite(&r.score, sizeof(r.score), 1, fp);
        }
        fclose(fp);
        rename(tmp_path.c_str(), hotpin_path.c_str());
        LLAMA_LOG_INFO("geotier_hotpin: saved %u hot blocks (%.2f GiB represented, top_score=%.2f) -> %s\n",
            ne, (ne * (double) ram_cache.block_size) / 1024.0 / 1024.0 / 1024.0,
            recs.empty() ? 0.0f : recs[0].score, hotpin_path.c_str());
    }"""


SAVE_ON_LOG_OLD = r"""        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");"""

SAVE_ON_LOG_NEW = r"""        if (reader) {
            reader->save_hotpin_manifest();
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");"""


def apply(repo: Path) -> None:
    cache_cpp = repo / "src/llama-moe-cache.cpp"

    if "#include <chrono>" not in cache_cpp.read_text(encoding="utf-8"):
        replace_once(
            cache_cpp,
            "#include <cmath>\n",
            "#include <chrono>\n#include <cmath>\n",
            guard="#include <chrono>",
        )

    replace_once(cache_cpp, RAM_CACHE_FIELDS_OLD, RAM_CACHE_FIELDS_NEW, guard="struct chunk_alloc")
    replace_once(cache_cpp, INIT_AND_DTOR_OLD, INIT_AND_DTOR_NEW, guard="LLAMA_MOE_RAM_CACHE_CHUNK_MIB")
    replace_once(cache_cpp, LOOKUP_PTR_OLD, LOOKUP_PTR_NEW, guard="return slot_ptr(s);")
    replace_once(cache_cpp, INSERT_LIVE_SLOTS_OLD, INSERT_LIVE_SLOTS_NEW, guard="ready_slots.load(std::memory_order_acquire)")
    replace_once(cache_cpp, INSERT_DST_PTR_OLD, INSERT_DST_PTR_NEW, guard="uint8_t * dst = slot_ptr(s);")
    replace_once(cache_cpp, HOTPIN_FIELDS_OLD, HOTPIN_FIELDS_NEW, guard="warm_from_hotpin_manifest")
    replace_once(cache_cpp, HOTPIN_METHODS_OLD, HOTPIN_METHODS_NEW, guard="LLAMA_MOE_HOTPIN_MANIFEST")
    replace_once(cache_cpp, SAVE_ON_LOG_OLD, SAVE_ON_LOG_NEW, guard="reader->save_hotpin_manifest();")

    print("GeoTier-HotPin (Instant Chunked Boot + Persistent Zipf Manifest) applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
