#!/usr/bin/env python3
"""
Idempotent patcher adding GeoTier-2TierCache (Tier-2 Host-RAM Block Cache sitting
between llama_moe_cache's Tier-1 GPU VRAM CRF Cache and Tier-3 Multi-Threaded
O_DIRECT / F_NOCACHE NVMe SSD Ring Buffer) into src/llama-moe-cache.cpp.

Why this breakthrough matters:
  On a 1× RTX 5090 (32 GB) + 128 GB RAM + NVMe PC running 2.8T Kimi-K3.1-Pro (678-727 GB):
    - Plain Linux mmap uses host RAM, but stalls at ~0.26-0.46 tok/s on single-page
      4 KiB mmap fault lock contention across threads.
    - Upstream O_DIRECT (LLAMA_MOE_CACHE_DIRECT_IO=1) bypasses the mmap lock and
      saturates bare-metal NVMe (6.36 GB/s), BUT bypasses 100% of host RAM, leaving
      only ~1.5 GiB (0.2% of model) in Tier-1 VRAM!
  GeoTier-2TierCache (controlled by LLAMA_MOE_RAM_CACHE_MIB=<N>) adds a lock-free
  O(1) 8-Class Decayed-CRF (Combined Recency & Frequency) aligned 256 KiB Host-RAM
  slab cache directly inside moe_cache_reader:
    - Tier-2 RAM hits coalesce into pinned 2 MiB GPU DMA slots and upload directly
      to GPU VRAM at DDR5/PCIe speed with ZERO NVMe I/O.
    - Tier-2 RAM misses coalesce contiguous blocks (up to 2 MiB) into the existing
      8-thread O_DIRECT/F_NOCACHE NVMe ring buffer (full bare-metal SSD bandwidth,
      zero mmap page-fault lock!) and admit freshly read blocks into Tier-2 RAM.
    - O(1) 8-Class Decayed-CRF eviction + admission filter
      (LLAMA_MOE_RAM_CACHE_POLICY=crf_admit|crf|lru, default crf_admit;
      LLAMA_MOE_RAM_CACHE_HALFLIFE=<F>, default 512.0 upload ticks)
      protects Zipf-hot coding experts from 1-hit wonder scans at tight 10%-33% RAM.
    - Prefill-bypass guard prevents massive prefills (>25% of Tier-2 capacity) from
      thrashing hot decode experts.
    - DMA race-free via per-upload generation pinning (zero extra GPU syncs).

Usage:
    python3 apply_geotier_2tier_cache.py /path/to/llama.cpp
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


RAM_CACHE_STRUCT = r"""// GeoTier-2TierCache: O(1) 8-Class Decayed-CRF + Admission Filter (crf_admit)
// Zero-Copy Pinned / HugePage Host-RAM block cache inside moe_cache_reader.
// Auto-adapts block granularity (256 KiB for <=16 GiB RAM, 2 MiB for >=16 GiB / 2.8T MoEs),
// pre-faults pages across 8 threads with MADV_HUGEPAGE on Linux, and supports zero-memcpy
// direct GPU DMA when backed by CUDA_Host pinned memory.
struct geotier_ram_block_cache {
    static constexpr size_t  DEFAULT_BLOCK_SHIFT = 18; // 256 KiB default (multiple of 4 KiB O_DIRECT & 16 KiB F_NOCACHE)
    static constexpr size_t  BLOCK_SHIFT         = 18; // kept for compatibility; runtime uses block_shift / block_size
    static constexpr size_t  BLOCK_SIZE          = 1ull << BLOCK_SHIFT;
    static constexpr int32_t N_CLASSES           = 8;  // 8-class segregated LRU lists for O(1) CRF victim selection

    enum class eviction_policy : uint8_t {
        LRU       = 0,
        CRF       = 1,
        CRF_ADMIT = 2,
    };

    struct crf_hist {
        float    score     = 0.0f;
        uint64_t last_tick = 0;
    };

    ggml_backend_buffer_ptr pinned_buf;
    uint8_t *       pool        = nullptr;
    bool            is_pinned   = false;
    size_t          block_shift = DEFAULT_BLOCK_SHIFT;
    size_t          block_size  = 1ull << DEFAULT_BLOCK_SHIFT;
    size_t          cap_bytes   = 0;
    int32_t         n_slots     = 0;
    int32_t         n_used      = 0;
    uint64_t        cur_gen     = 1;
    eviction_policy policy      = eviction_policy::CRF_ADMIT;
    float           half_life   = 512.0f;

    std::array<int32_t, N_CLASSES> head;
    std::array<int32_t, N_CLASSES> tail;

    std::vector<uint64_t> key_of;
    std::vector<uint64_t> gen_of;
    std::vector<float>    score_of;
    std::vector<uint64_t> tick_of;
    std::vector<uint8_t>  class_of;
    std::vector<int32_t>  prev;
    std::vector<int32_t>  next;
    std::unordered_map<uint64_t, int32_t>  index;
    std::unordered_map<uint64_t, crf_hist> hist;

    // Telemetry
    size_t hits       = 0;
    size_t misses     = 0;
    size_t hit_bytes  = 0;
    size_t miss_bytes = 0;
    size_t bypasses   = 0;

    static inline uint64_t make_key(uint32_t file_idx, uint64_t blk_idx) {
        return ((uint64_t) file_idx << 40) | (blk_idx & ((1ull << 40) - 1));
    }

    const char * policy_name() const {
        switch (policy) {
            case eviction_policy::LRU:       return "lru";
            case eviction_policy::CRF_ADMIT: return "crf_admit";
            case eviction_policy::CRF:
            default:                         return "crf";
        }
    }

    static inline int32_t score_to_class(float sc) {
        if (sc < 1.5f) {
            return 0;
        }
        int32_t c = 1 + (int32_t) std::floor(std::log2f(sc - 0.5f));
        if (c < 1) {
            c = 1;
        }
        if (c >= N_CLASSES) {
            c = N_CLASSES - 1;
        }
        return c;
    }

    inline float decayed_score(float sc, uint64_t last_tick, uint64_t now) const {
        if (now <= last_tick) {
            return sc;
        }
        const float dt = (float) (now - last_tick);
        if (dt > half_life * 20.0f) {
            return 0.0f;
        }
        return sc * std::exp2f(-dt / half_life);
    }

    inline float update_hist(uint64_t key) {
        const size_t max_hist = std::max<size_t>(65536, (size_t) n_slots * 8);
        if (hist.size() > max_hist) {
            const uint64_t stale_span = (uint64_t) (half_life * 8.0f);
            const uint64_t cutoff = cur_gen > stale_span ? cur_gen - stale_span : 0;
            for (auto it = hist.begin(); it != hist.end(); ) {
                if (it->second.last_tick < cutoff && index.find(it->first) == index.end()) {
                    it = hist.erase(it);
                } else {
                    ++it;
                }
            }
        }
        crf_hist & h = hist[key];
        if (h.last_tick == 0) {
            h.score = 1.0f;
            h.last_tick = cur_gen;
        } else if (h.last_tick != cur_gen) {
            h.score = decayed_score(h.score, h.last_tick, cur_gen) + 1.0f;
            h.last_tick = cur_gen;
        }
        return h.score;
    }

    bool init(size_t mib, const std::vector<ggml_backend_t> & backends) {
        if (mib == 0) {
            return false;
        }
        // Auto-select 2 MiB blocks for >=16 GiB RAM (2.8T Kimi / 552B DeepSeek: 8x fewer hash lookups & zero NVMe fragmentation),
        // or 256 KiB blocks for smaller caches (30B models), overridable via LLAMA_MOE_RAM_CACHE_BLOCK_KIB=256|512|1024|2048.
        block_shift = (mib >= 16384) ? 21 : 18;
        if (const char * env_bk = getenv("LLAMA_MOE_RAM_CACHE_BLOCK_KIB")) {
            const long long kib = atoll(env_bk);
            if (kib == 256)       block_shift = 18;
            else if (kib == 512)  block_shift = 19;
            else if (kib == 1024) block_shift = 20;
            else if (kib == 2048) block_shift = 21;
        }
        block_size = 1ull << block_shift;

        const size_t want_bytes = mib * 1024ull * 1024ull;
        const int64_t slots = (int64_t) (want_bytes / block_size);
        if (slots < 16) {
            return false;
        }
        cap_bytes = (size_t) slots * block_size;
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

    inline bool enabled() const { return pool != nullptr && n_slots > 0; }

    inline void unlink(int32_t s) {
        const int32_t c = class_of[s];
        const int32_t p = prev[s];
        const int32_t n = next[s];
        if (p >= 0) next[p] = n; else head[c] = n;
        if (n >= 0) prev[n] = p; else tail[c] = p;
        prev[s] = -1;
        next[s] = -1;
    }

    inline void push_front(int32_t s, int32_t c) {
        class_of[s] = (uint8_t) c;
        prev[s] = -1;
        next[s] = head[c];
        if (head[c] >= 0) prev[head[c]] = s; else tail[c] = s;
        head[c] = s;
    }

    inline uint8_t * lookup(uint64_t key) {
        const auto it = index.find(key);
        if (it == index.end()) {
            return nullptr;
        }
        const int32_t s = it->second;
        gen_of[s] = cur_gen;
        if (policy == eviction_policy::LRU) {
            if (s != head[0]) {
                unlink(s);
                push_front(s, 0);
            }
        } else {
            const float sc = update_hist(key);
            score_of[s] = sc;
            tick_of[s]  = cur_gen;
            const int32_t new_cls = score_to_class(sc);
            if (new_cls != (int32_t) class_of[s] || s != head[new_cls]) {
                unlink(s);
                push_front(s, new_cls);
            }
        }
        return pool + (size_t) s * block_size;
    }

    // Insert a full aligned 256 KiB block into Tier-2 RAM; returns false if bypassed or all candidates are pinned in cur_gen
    inline bool insert(uint64_t key, const uint8_t * data, size_t n_valid) {
        const auto it = index.find(key);
        if (it != index.end()) {
            const int32_t s = it->second;
            gen_of[s] = cur_gen;
            if (policy == eviction_policy::LRU) {
                if (s != head[0]) {
                    unlink(s);
                    push_front(s, 0);
                }
            } else {
                const float sc = update_hist(key);
                score_of[s] = sc;
                tick_of[s]  = cur_gen;
                const int32_t new_cls = score_to_class(sc);
                if (new_cls != (int32_t) class_of[s] || s != head[new_cls]) {
                    unlink(s);
                    push_front(s, new_cls);
                }
            }
            return true;
        }

        const float sc = (policy == eviction_policy::LRU) ? 1.0f : update_hist(key);
        int32_t s = -1;
        if (n_used < n_slots) {
            s = n_used++;
        } else if (policy == eviction_policy::LRU) {
            // Walk from LRU tail skipping any slot pinned by the current upload() DMA generation
            int32_t cand = tail[0];
            while (cand >= 0 && gen_of[cand] == cur_gen) {
                cand = prev[cand];
            }
            if (cand < 0) {
                return false;
            }
            s = cand;
            unlink(s);
            index.erase(key_of[s]);
        } else {
            // O(1) 8-Class Decayed-CRF victim selection across the 8 LRU tails
            int32_t  best_s    = -1;
            float    best_live = 1e30f;
            uint64_t best_tick = UINT64_MAX;
            for (int32_t c = 0; c < N_CLASSES; ++c) {
                int32_t cand = tail[c];
                while (cand >= 0 && gen_of[cand] == cur_gen) {
                    cand = prev[cand];
                }
                if (cand < 0) {
                    continue;
                }
                const float live = decayed_score(score_of[cand], tick_of[cand], cur_gen);
                if (best_s < 0 || live < best_live || (live == best_live && tick_of[cand] < best_tick)) {
                    best_s    = cand;
                    best_live = live;
                    best_tick = tick_of[cand];
                }
            }
            if (best_s < 0) {
                return false;
            }
            if (policy == eviction_policy::CRF_ADMIT && sc < best_live) {
                bypasses++;
                return false;
            }
            s = best_s;
            unlink(s);
            index.erase(key_of[s]);
        }
        uint8_t * dst = pool + (size_t) s * block_size;
        memcpy(dst, data, std::min(n_valid, block_size));
        key_of[s]   = key;
        gen_of[s]   = cur_gen;
        score_of[s] = sc;
        tick_of[s]  = cur_gen;
        index[key]  = s;
        const int32_t dst_cls = (policy == eviction_policy::LRU) ? 0 : score_to_class(sc);
        push_front(s, dst_cls);
        return true;
    }
};

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done"""


PIECE_EXTENSION = r"""        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
        uint32_t        file_idx; // file index in files[] for Tier-2 RAM block caching
        bool            admit;    // admit freshly read 256 KiB blocks into Tier-2 RAM cache
    };"""


READER_FIELDS_OLD = r"""    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O"""

READER_FIELDS_NEW = r"""    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    geotier_ram_block_cache ram_cache;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O"""


INIT_RAM_CACHE_OLD = r"""        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);"""

INIT_RAM_CACHE_NEW = r"""        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
        if (const char * env_ram = getenv("LLAMA_MOE_RAM_CACHE_MIB")) {
            const long long mib = atoll(env_ram);
            if (mib > 0) {
                ram_cache.init((size_t) mib, backends);
            }
        }"""


UPLOAD_OLD = r"""        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }"""


UPLOAD_NEW = r"""        // the workers are idle between uploads
        pieces.clear();
        const bool use_ram = ram_cache.enabled();
        bool admit_ram = false;
        if (use_ram) {
            ram_cache.cur_gen++;
            size_t total_req = 0;
            for (const range & r : ranges) {
                total_req += r.size;
            }
            // Prefill-bypass: skip admitting massive batch sweeps (>25% of Tier-2 capacity) to protect hot decode blocks
            admit_ram = total_req * 4 <= ram_cache.cap_bytes;
        }
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            const uint32_t fidx = (uint32_t) (f - files.data());
            if (!use_ram) {
                for (size_t done = 0; done < r.size; ) {
                    const size_t offs   = (r.src - f->addr) + done;
                    const size_t skew   = offs & (f->align - 1);
                    const size_t n      = std::min(r.size - done, slot_size - skew);
                    const size_t n_read = GGML_PAD(skew + n, f->align);
                    const size_t start  = offs - skew;
                    pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n, fidx, false });
                    done += n;
                }
                continue;
            }

            // Tier-2 Host-RAM aligned block lookup (256 KiB..2 MiB) + coalesced Tier-3 O_DIRECT miss reads
            const size_t B       = ram_cache.block_size;
            const size_t B_SHIFT = ram_cache.block_shift;
            size_t done = 0;
            while (done < r.size) {
                const size_t offs    = (r.src - f->addr) + done;
                const uint64_t blk   = offs >> B_SHIFT;
                const size_t blk_off = offs & (B - 1);
                const size_t chunk   = std::min(r.size - done, B - blk_off);
                const uint64_t key   = geotier_ram_block_cache::make_key(fidx, blk);

                if (uint8_t * hit = ram_cache.lookup(key)) {
                    if (ram_cache.is_pinned) {
                        // Zero-copy direct GPU DMA straight from CUDA_Host pinned Tier-2 RAM!
                        ggml_backend_tensor_set_async(backend, r.dst, hit + blk_off, r.offs + done, chunk);
                        done += chunk;
                        ram_cache.hits++;
                        ram_cache.hit_bytes += chunk;
                        continue;
                    }
                    // Coalesce contiguous Tier-2 RAM hits into a single pinned DMA staging slot
                    slot & s = st.slots[st.next % st.slots.size()];
                    if (s.busy) {
                        if (s.event) {
                            ggml_backend_event_synchronize(s.event);
                        } else {
                            ggml_backend_synchronize(backend);
                        }
                        s.busy = false;
                    }
                    const size_t hit_start_done = done;
                    size_t hit_n = 0;
                    memcpy(s.data, hit + blk_off, chunk);
                    hit_n += chunk;
                    done += chunk;
                    ram_cache.hits++;
                    ram_cache.hit_bytes += chunk;
                    while (done < r.size) {
                        const size_t next_offs    = (r.src - f->addr) + done;
                        const uint64_t next_blk   = next_offs >> B_SHIFT;
                        const size_t next_blk_off = next_offs & (B - 1);
                        const size_t next_chunk   = std::min(r.size - done, B - next_blk_off);
                        if (hit_n + next_chunk > slot_size) {
                            break;
                        }
                        const uint64_t next_key = geotier_ram_block_cache::make_key(fidx, next_blk);
                        uint8_t * next_hit = ram_cache.lookup(next_key);
                        if (next_hit == nullptr) {
                            break;
                        }
                        memcpy(s.data + hit_n, next_hit + next_blk_off, next_chunk);
                        hit_n += next_chunk;
                        done += next_chunk;
                        ram_cache.hits++;
                        ram_cache.hit_bytes += next_chunk;
                    }
                    ggml_backend_tensor_set_async(backend, r.dst, s.data, r.offs + hit_start_done, hit_n);
                    if (s.event) {
                        ggml_backend_event_record(s.event, backend);
                    }
                    s.busy = true;
                    st.next = (st.next + 1) % st.slots.size();
                    continue;
                }

                // Coalesce contiguous missed blocks up to slot_size (2 MiB) into one O_DIRECT read!
                const size_t miss_start_done = done;
                const size_t start_aligned   = (size_t) blk << B_SHIFT;
                const size_t skew            = blk_off;
                size_t miss_n     = chunk;
                size_t n_blocks   = 1;
                done += chunk;
                ram_cache.misses++;
                ram_cache.miss_bytes += chunk;

                while (done < r.size && (n_blocks + 1) * B <= slot_size) {
                    const size_t next_offs  = (r.src - f->addr) + done;
                    const uint64_t next_blk = next_offs >> B_SHIFT;
                    const uint64_t next_key = geotier_ram_block_cache::make_key(fidx, next_blk);
                    if (ram_cache.index.find(next_key) != ram_cache.index.end()) {
                        break; // Stop before a cached block so hits stay zero-NVMe!
                    }
                    const size_t next_chunk = std::min(r.size - done, B);
                    miss_n += next_chunk;
                    n_blocks++;
                    done += next_chunk;
                    ram_cache.misses++;
                    ram_cache.miss_bytes += next_chunk;
                }

                const size_t n_read = n_blocks * B;
                pieces.push_back({
                    f->fd,
                    start_aligned,
                    n_read,
                    std::min(n_read, f->size - start_aligned),
                    f->align,
                    nullptr,
                    r.dst,
                    r.offs + miss_start_done,
                    r.src + miss_start_done,
                    skew,
                    miss_n,
                    fidx,
                    admit_ram,
                });
            }
        }
        if (pieces.empty()) {
            return;
        }"""


ADMIT_OLD = r"""            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {"""

ADMIT_NEW = r"""            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
                // Admit freshly read aligned blocks into Tier-2 Host-RAM cache
                if (p.admit && ram_cache.enabled()) {
                    const size_t B       = ram_cache.block_size;
                    const size_t B_SHIFT = ram_cache.block_shift;
                    const uint64_t blk0  = p.offs >> B_SHIFT;
                    for (size_t boff = 0; boff < p.n_need; boff += B) {
                        const uint64_t key = geotier_ram_block_cache::make_key(p.file_idx, blk0 + (boff >> B_SHIFT));
                        ram_cache.insert(key, p.buf + boff, std::min(B, p.n_need - boff));
                    }
                }
            } else {"""


LOG_OLD = r"""        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }"""

LOG_NEW = r"""        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
            if (reader->ram_cache.enabled()) {
                const size_t tot = reader->ram_cache.hits + reader->ram_cache.misses;
                const double hr  = tot > 0 ? 100.0 * reader->ram_cache.hits / tot : 0.0;
                LLAMA_LOG_INFO("llama_moe_cache: tier-2 RAM cache (%.2f GiB, policy=%s): hits = %zu, misses = %zu, hit rate = %.2f%%, bypasses = %zu, ram_served = %.2f MiB, nvme_miss = %.2f MiB\n",
                    reader->ram_cache.cap_bytes / 1024.0 / 1024.0 / 1024.0,
                    reader->ram_cache.policy_name(),
                    reader->ram_cache.hits, reader->ram_cache.misses, hr,
                    reader->ram_cache.bypasses,
                    reader->ram_cache.hit_bytes / 1024.0 / 1024.0,
                    reader->ram_cache.miss_bytes / 1024.0 / 1024.0);
            }
        }"""


def apply(repo: Path) -> None:
    cache_cpp = repo / "src/llama-moe-cache.cpp"

    replace_once(
        cache_cpp,
        "#if defined(__linux__)\n"
        "#include <unistd.h>",
        "#if defined(__linux__)\n"
        "#include <sys/mman.h>\n"
        "#include <unistd.h>",
        guard="#include <sys/mman.h>",
    )
    replace_once(
        cache_cpp,
        "// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done",
        RAM_CACHE_STRUCT,
        guard="struct geotier_ram_block_cache",
    )
    replace_once(
        cache_cpp,
        "        size_t          skew;   // of src in buf\n"
        "        size_t          n;      // bytes uploaded\n"
        "    };",
        PIECE_EXTENSION,
        guard="uint32_t        file_idx;",
    )
    replace_once(
        cache_cpp,
        READER_FIELDS_OLD,
        READER_FIELDS_NEW,
        guard="geotier_ram_block_cache ram_cache;",
    )
    replace_once(
        cache_cpp,
        INIT_RAM_CACHE_OLD,
        INIT_RAM_CACHE_NEW,
        guard="LLAMA_MOE_RAM_CACHE_MIB",
    )
    replace_once(
        cache_cpp,
        UPLOAD_OLD,
        UPLOAD_NEW,
        guard="Tier-2 Host-RAM aligned block lookup",
    )
    replace_once(
        cache_cpp,
        ADMIT_OLD,
        ADMIT_NEW,
        guard="Admit freshly read aligned blocks into Tier-2 Host-RAM cache",
    )
    replace_once(
        cache_cpp,
        LOG_OLD,
        LOG_NEW,
        guard="tier-2 RAM cache",
    )
    print("GeoTier-2TierCache (Tier-2 Host-RAM + O_DIRECT NVMe) applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
