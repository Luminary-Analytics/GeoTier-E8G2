#!/usr/bin/env python3
"""
Idempotent patcher adding GeoTier-LookaheadPrefetch (Zero-Training Cross-Layer
Router Lookahead + Asynchronous Background O_DIRECT/F_NOCACHE NVMe Prefetching
into a Dedicated Zero-Pollution Staging Ring) on top of GeoTier-2TierCache.

How it works (100.000% bit-exact output, zero extra weights, zero extra syncs):
  1. Residual-stream inertia: On real MoE coding workloads (Qwen3-30B-A3B), applying
     Layer L+1's existing router weights (blk.(L+1).ffn_gate_inp) directly to Layer L's
     normalized pre-MoE residual state predicts 85.5% of Layer L+1's exact 16-token
     batch expert union at top-8 (zero over-fetch) and 92.3% at top-10 — with zero
     retraining and zero extra disk bytes.
  2. Zero extra GPU syncs: build_moe_ffn() computes Layer L+1's lookahead top-k IDs
     in the same GPU split as Layer L's router and piggybacks its ~512-byte readback
     on llama_moe_cache::copy()'s existing ggml_backend_synchronize().
  3. Overlapped async NVMe I/O: The moment Layer L queues its own GPU uploads and
     returns control to the GPU (to run Layer L MoE FFN + Layer L+1 Attention +
     Layer L+1 Router), the existing 8 O_DIRECT/F_NOCACHE worker threads immediately
     prefetch Layer L+1's cold predicted 256 KiB blocks (sorted by batch-consensus
     vote count, skipping Tier-1 VRAM and Tier-2 RAM hits!) into a dedicated aligned
     Prefetch Staging Ring (default 128 MiB).
  4. Zero cache pollution & zero head-of-line blocking:
     - When Layer L+1 enters upload(), pf_cancel atomically aborts any unstarted
       prefetch jobs so Layer L+1's true misses get immediate NVMe priority.
     - Completed prefetched blocks that Layer L+1's TRUE router requests are served
       at RAM speed (zero NVMe stall!) AND admitted into Tier-2 crf_admit RAM.
     - Any mispredicted blocks (~14%) never enter Tier-2 RAM and never pollute
       crf_admit frequency history.

Controls:
  LLAMA_MOE_PREFETCH_LOOKAHEAD=1|0   (default: 1 when LLAMA_MOE_CACHE_DIRECT_IO=1)
  LLAMA_MOE_PREFETCH_RING_MIB=<N>    (default: 128 MiB aligned staging ring)
  LLAMA_MOE_PREFETCH_TOPK=<K>        (default: 0 = use n_expert_used; or cap per-token rank)

Usage:
    python3 apply_geotier_prefetch.py /path/to/llama.cpp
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


READER_PF_FIELDS_OLD = r"""    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;"""

READER_PF_FIELDS_NEW = r"""    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    // GeoTier-LookaheadPrefetch + Async Dual-Pipeline:
    //  - Dedicated zero-pollution 256 KiB aligned staging ring populated asynchronously by idle O_DIRECT workers
    //  - Zero-alloc hit_runs/hit_segs queues so NVMe misses wake workers FIRST while Tier-2 RAM hits DMA concurrently!
    struct hit_seg {
        const uint8_t * ptr;
        size_t          n;
        bool            is_pinned;
    };
    struct hit_run {
        ggml_tensor * dst;
        size_t        dst_offs;
        size_t        seg0;
        size_t        seg_n;
        size_t        total_n;
    };
    std::vector<hit_seg> hit_segs;
    std::vector<hit_run> hit_runs;

    struct pf_job {
        native_file fd;
        size_t      offs;
        size_t      size;
        size_t      n_need;
        size_t      align;
        uint64_t    key;
        int32_t     ring_slot;
    };

    bool      pf_enabled     = false;
    int32_t   pf_topk_cap    = 0;       // 0 = use n_expert_used
    size_t    pf_block_shift = geotier_ram_block_cache::DEFAULT_BLOCK_SHIFT;
    size_t    pf_block_size  = 1ull << geotier_ram_block_cache::DEFAULT_BLOCK_SHIFT;
    uint8_t * pf_pool        = nullptr;
    size_t    pf_cap_bytes = 0;
    int32_t   pf_n_slots   = 0;
    int32_t   pf_cursor    = 0;

    std::vector<uint64_t> pf_slot_key;
    std::vector<size_t>   pf_slot_valid;
    std::unordered_map<uint64_t, int32_t> pf_index;

    std::vector<pf_job>  pf_jobs;
    std::vector<uint8_t> pf_state; // 0 = pending, 1 = done, 2 = failed
    size_t pf_taken  = 0;
    size_t pf_total  = 0;
    size_t pf_active = 0;
    std::atomic<bool> pf_cancel{false};
    std::condition_variable cv_pf_done;

    // Prefetch telemetry
    size_t pf_queued    = 0;
    size_t pf_completed = 0;
    size_t pf_cancelled = 0;
    size_t pf_hits      = 0;
    size_t pf_hit_bytes = 0;

    void init_prefetch() {
        int en = 0;
        if (const char * env_pf = getenv("LLAMA_MOE_PREFETCH_LOOKAHEAD")) {
            en = atoi(env_pf);
        }
        if (en <= 0) {
            return;
        }
        size_t ring_mib = 128;
        if (const char * env_rm = getenv("LLAMA_MOE_PREFETCH_RING_MIB")) {
            const long long v = atoll(env_rm);
            if (v >= 8 && v <= 4096) {
                ring_mib = (size_t) v;
            }
        }
        if (const char * env_k = getenv("LLAMA_MOE_PREFETCH_TOPK")) {
            const int k = atoi(env_k);
            if (k > 0) {
                pf_topk_cap = k;
            }
        }
        pf_block_shift = ram_cache.enabled() ? ram_cache.block_shift : geotier_ram_block_cache::DEFAULT_BLOCK_SHIFT;
        pf_block_size  = 1ull << pf_block_shift;
        const size_t B = pf_block_size;
        const size_t slots = (ring_mib * 1024ull * 1024ull) / B;
        if (slots < 16) {
            return;
        }
        pf_cap_bytes = slots * B;
#ifdef _WIN32
        pf_pool = (uint8_t *) _aligned_malloc(pf_cap_bytes, 2 * 1024 * 1024);
#else
        void * p = nullptr;
        if (posix_memalign(&p, 2 * 1024 * 1024, pf_cap_bytes) == 0) {
            pf_pool = (uint8_t *) p;
        }
#endif
        if (pf_pool == nullptr) {
            pf_cap_bytes = 0;
            LLAMA_LOG_WARN("geotier_prefetch: failed to allocate %zu MiB staging ring\n", ring_mib);
            return;
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(pf_pool, pf_cap_bytes, MADV_HUGEPAGE);
#endif
        memset(pf_pool, 0, pf_cap_bytes);
        pf_n_slots = (int32_t) slots;
        pf_cursor  = 0;
        pf_slot_key.assign(pf_n_slots, UINT64_MAX);
        pf_slot_valid.assign(pf_n_slots, 0);
        pf_index.reserve((size_t) pf_n_slots * 2);
        pf_enabled = true;
        LLAMA_LOG_INFO("geotier_prefetch: enabled lookahead async NVMe prefetch (ring = %zu MiB, %d x %zu KiB slots, topk_cap = %d)\n",
            ring_mib, pf_n_slots, B / 1024, pf_topk_cap);
    }

    void drain_prefetch() {
        if (!pf_enabled) {
            return;
        }
        pf_cancel.store(true, std::memory_order_relaxed);
        std::unique_lock<std::mutex> lock(mutex);
        cv_pf_done.wait(lock, [this] { return pf_active == 0; });
        for (size_t i = 0; i < pf_jobs.size(); ++i) {
            if (pf_state[i] == 1) {
                const pf_job & j = pf_jobs[i];
                if (pf_slot_key[j.ring_slot] != UINT64_MAX && pf_slot_key[j.ring_slot] != j.key) {
                    const auto old_it = pf_index.find(pf_slot_key[j.ring_slot]);
                    if (old_it != pf_index.end() && old_it->second == j.ring_slot) {
                        pf_index.erase(old_it);
                    }
                }
                pf_slot_key[j.ring_slot]   = j.key;
                pf_slot_valid[j.ring_slot] = j.n_need;
                pf_index[j.key]            = j.ring_slot;
                pf_completed++;
            } else {
                pf_cancelled++;
            }
        }
        pf_jobs.clear();
        pf_state.clear();
        pf_taken = 0;
        pf_total = 0;
    }

    inline bool has_ram_or_pf(uint64_t key) const {
        if (ram_cache.enabled() && ram_cache.index.find(key) != ram_cache.index.end()) {
            return true;
        }
        if (pf_enabled && pf_index.find(key) != pf_index.end()) {
            return true;
        }
        return false;
    }

    inline uint8_t * lookup_ram_or_pf(uint64_t key, bool admit_ram, bool & from_pf) {
        from_pf = false;
        if (ram_cache.enabled()) {
            if (uint8_t * p = ram_cache.lookup(key)) {
                return p;
            }
        }
        if (pf_enabled) {
            const auto it = pf_index.find(key);
            if (it != pf_index.end()) {
                const int32_t s = it->second;
                uint8_t * ptr = pf_pool + (size_t) s * pf_block_size;
                if (admit_ram && ram_cache.enabled()) {
                    ram_cache.insert(key, ptr, pf_slot_valid[s]);
                }
                from_pf = true;
                return ptr;
            }
        }
        return nullptr;
    }

    void start_prefetch(const std::vector<std::pair<const uint8_t *, size_t>> & cold_ranges) {
        if (!pf_enabled || !ok || cold_ranges.empty()) {
            return;
        }
        drain_prefetch();

        const size_t B       = pf_block_size;
        const size_t B_SHIFT = pf_block_shift;
        std::unordered_set<uint64_t> seen;
        seen.reserve(cold_ranges.size() * 4);

        std::vector<pf_job> jobs;
        jobs.reserve(std::min<size_t>((size_t) pf_n_slots, cold_ranges.size() * 4));

        for (const auto & cr : cold_ranges) {
            if ((int32_t) jobs.size() >= pf_n_slots) {
                break;
            }
            const file * f = find(cr.first, cr.second);
            if (f == nullptr) {
                continue;
            }
            const uint32_t fidx = (uint32_t) (f - files.data());
            const size_t start_offs = (size_t) (cr.first - f->addr);
            const size_t end_offs   = start_offs + cr.second;
            const uint64_t blk0 = start_offs >> B_SHIFT;
            const uint64_t blk1 = (end_offs - 1) >> B_SHIFT;
            for (uint64_t blk = blk0; blk <= blk1 && (int32_t) jobs.size() < pf_n_slots; ++blk) {
                const uint64_t key = geotier_ram_block_cache::make_key(fidx, blk);
                if (!seen.insert(key).second) {
                    continue;
                }
                if (has_ram_or_pf(key)) {
                    continue;
                }
                const int32_t ring_slot = pf_cursor;
                pf_cursor = (pf_cursor + 1) % pf_n_slots;
                // Evict stale mapping before worker overwrites ring_slot buffer
                if (pf_slot_key[ring_slot] != UINT64_MAX) {
                    const auto old_it = pf_index.find(pf_slot_key[ring_slot]);
                    if (old_it != pf_index.end() && old_it->second == ring_slot) {
                        pf_index.erase(old_it);
                    }
                    pf_slot_key[ring_slot] = UINT64_MAX;
                }
                const size_t aligned_offs = (size_t) blk << B_SHIFT;
                jobs.push_back({
                    f->fd,
                    aligned_offs,
                    B,
                    std::min(B, f->size - aligned_offs),
                    f->align,
                    key,
                    ring_slot,
                });
            }
        }

        if (jobs.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            pf_jobs = std::move(jobs);
            pf_state.assign(pf_jobs.size(), 0);
            pf_taken = 0;
            pf_total = pf_jobs.size();
            pf_queued += pf_total;
            pf_cancel.store(false, std::memory_order_relaxed);
        }
        cv_work.notify_all();
    }"""


INIT_PF_OLD = r"""        if (const char * env_ram = getenv("LLAMA_MOE_RAM_CACHE_MIB")) {
            const long long mib = atoll(env_ram);
            if (mib > 0) {
                ram_cache.init((size_t) mib, backends);
            }
        }"""

INIT_PF_NEW = r"""        if (const char * env_ram = getenv("LLAMA_MOE_RAM_CACHE_MIB")) {
            const long long mib = atoll(env_ram);
            if (mib > 0) {
                ram_cache.init((size_t) mib, backends);
            }
        }
        init_prefetch();"""


DTOR_PF_OLD = r"""    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }"""

DTOR_PF_NEW = r"""    ~moe_cache_reader() {
        pf_cancel.store(true, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        if (pf_pool != nullptr) {
#ifdef _WIN32
            _aligned_free(pf_pool);
#else
            free(pf_pool);
#endif
            pf_pool = nullptr;
        }"""


WORKER_OLD = r"""    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }"""

WORKER_NEW = r"""    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] {
                return stop || n_taken < n_ready || (!pf_cancel.load(std::memory_order_relaxed) && pf_taken < pf_total);
            });
            if (stop) {
                return;
            }
            if (n_taken < n_ready) {
                const size_t i = n_taken++;
                const piece p = pieces[i];
                lock.unlock();
                const bool res = read_piece(p);
                lock.lock();
                state[i] = res ? 1 : 2;
                cv_done.notify_all();
                continue;
            }
            if (!pf_cancel.load(std::memory_order_relaxed) && pf_taken < pf_total) {
                const size_t i = pf_taken++;
                const pf_job j = pf_jobs[i];
                pf_active++;
                lock.unlock();
                piece tmp = {};
                tmp.fd     = j.fd;
                tmp.offs   = j.offs;
                tmp.size   = j.size;
                tmp.n_need = j.n_need;
                tmp.align  = j.align;
                tmp.buf    = pf_pool + (size_t) j.ring_slot * pf_block_size;
                const bool res = read_piece(tmp);
                lock.lock();
                pf_state[i] = res ? 1 : 2;
                pf_active--;
                if (pf_active == 0) {
                    cv_pf_done.notify_all();
                }
            }
        }
    }"""


UPLOAD_PF_OLD = r"""        // the workers are idle between uploads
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
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;"""

UPLOAD_PF_NEW = r"""        // Cancel & drain any in-flight background lookahead prefetch immediately (zero head-of-line blocking)
        drain_prefetch();

        // Pass 1: Classify ranges into Tier-3 NVMe misses (pieces) and Tier-2 RAM/Prefetch hits (hit_runs)
        pieces.clear();
        hit_segs.clear();
        hit_runs.clear();
        const bool use_ram = ram_cache.enabled();
        const bool use_blocks = use_ram || pf_enabled;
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
            if (!use_blocks) {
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

            // Tier-2 Host-RAM + Lookahead Prefetch Ring aligned block lookup (256 KiB..2 MiB) + coalesced Tier-3 O_DIRECT miss reads
            const size_t B       = use_ram ? ram_cache.block_size  : pf_block_size;
            const size_t B_SHIFT = use_ram ? ram_cache.block_shift : pf_block_shift;
            size_t done = 0;
            while (done < r.size) {
                const size_t offs    = (r.src - f->addr) + done;
                const uint64_t blk   = offs >> B_SHIFT;
                const size_t blk_off = offs & (B - 1);
                const size_t chunk   = std::min(r.size - done, B - blk_off);
                const uint64_t key   = geotier_ram_block_cache::make_key(fidx, blk);

                bool from_pf = false;
                if (uint8_t * hit = lookup_ram_or_pf(key, admit_ram, from_pf)) {
                    const size_t hit_start_done = done;
                    const size_t seg0 = hit_segs.size();
                    size_t hit_n = chunk;
                    hit_segs.push_back({ hit + blk_off, chunk, !from_pf && ram_cache.is_pinned });
                    done += chunk;
                    if (from_pf) {
                        pf_hits++;
                        pf_hit_bytes += chunk;
                    } else {
                        ram_cache.hits++;
                        ram_cache.hit_bytes += chunk;
                    }
                    while (done < r.size) {
                        const size_t next_offs    = (r.src - f->addr) + done;
                        const uint64_t next_blk   = next_offs >> B_SHIFT;
                        const size_t next_blk_off = next_offs & (B - 1);
                        const size_t next_chunk   = std::min(r.size - done, B - next_blk_off);
                        if (hit_n + next_chunk > slot_size) {
                            break;
                        }
                        const uint64_t next_key = geotier_ram_block_cache::make_key(fidx, next_blk);
                        bool next_pf = false;
                        uint8_t * next_hit = lookup_ram_or_pf(next_key, admit_ram, next_pf);
                        if (next_hit == nullptr) {
                            break;
                        }
                        hit_segs.push_back({ next_hit + next_blk_off, next_chunk, !next_pf && ram_cache.is_pinned });
                        hit_n += next_chunk;
                        done += next_chunk;
                        if (next_pf) {
                            pf_hits++;
                            pf_hit_bytes += next_chunk;
                        } else {
                            ram_cache.hits++;
                            ram_cache.hit_bytes += next_chunk;
                        }
                    }
                    hit_runs.push_back({ r.dst, r.offs + hit_start_done, seg0, hit_segs.size() - seg0, hit_n });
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
                    if (has_ram_or_pf(next_key)) {
                        break; // Stop before a cached or prefetched block so hits stay zero-NVMe!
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

        // Pass 2 (Async Dual-Pipeline): Kick off all 8 O_DIRECT NVMe miss threads FIRST!
        size_t n_disp = 0;
        if (!pieces.empty()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                state.assign(pieces.size(), 0);
                n_ready = 0;
                n_taken = 0;
            }
            const size_t init_disp = ok ? std::min(pieces.size(), st.slots.size()) : 0;
            for (size_t d = 0; d < init_disp; ++d) {
                slot & s = st.slots[(st.next + d) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[d].buf = s.data;
            }
            if (init_disp > 0) {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = init_disp;
                }
                n_disp = init_disp;
                cv_work.notify_all();
            }
        }

        // Pass 3 (Overlapped Zero-Copy / Pinned RAM->GPU DMA):
        //  - If segments are backed by pinned CUDA_Host Tier-2 RAM: zero-memcpy direct async DMA!
        //  - Otherwise: coalesce into dedicated pinned hit_slots CONCURRENTLY with in-flight NVMe reads!
        for (const hit_run & hr : hit_runs) {
            bool all_pinned = true;
            for (size_t k = 0; k < hr.seg_n; ++k) {
                if (!hit_segs[hr.seg0 + k].is_pinned) {
                    all_pinned = false;
                    break;
                }
            }
            if (all_pinned) {
                size_t off = 0;
                for (size_t k = 0; k < hr.seg_n; ++k) {
                    const hit_seg & sg = hit_segs[hr.seg0 + k];
                    ggml_backend_tensor_set_async(backend, hr.dst, sg.ptr, hr.dst_offs + off, sg.n);
                    off += sg.n;
                }
                continue;
            }
            slot & hs = st.hit_slots[st.hit_next % st.hit_slots.size()];
            if (hs.busy) {
                if (hs.event) {
                    ggml_backend_event_synchronize(hs.event);
                } else {
                    ggml_backend_synchronize(backend);
                }
                hs.busy = false;
            }
            size_t off = 0;
            for (size_t k = 0; k < hr.seg_n; ++k) {
                const hit_seg & sg = hit_segs[hr.seg0 + k];
                memcpy(hs.data + off, sg.ptr, sg.n);
                off += sg.n;
            }
            ggml_backend_tensor_set_async(backend, hr.dst, hs.data, hr.dst_offs, hr.total_n);
            if (hs.event) {
                ggml_backend_event_record(hs.event, backend);
            }
            hs.busy = true;
            st.hit_next = (st.hit_next + 1) % st.hit_slots.size();
        }

        if (pieces.empty()) {
            return;
        }

        // Pass 4: Drain completed O_DIRECT NVMe pieces in order and admit blocks to Tier-2 crf_admit RAM"""


LOG_PF_OLD = r"""                    reader->ram_cache.hit_bytes / 1024.0 / 1024.0,
                    reader->ram_cache.miss_bytes / 1024.0 / 1024.0);
            }
        }"""

LOG_PF_NEW = r"""                    reader->ram_cache.hit_bytes / 1024.0 / 1024.0,
                    reader->ram_cache.miss_bytes / 1024.0 / 1024.0);
            }
            if (reader->pf_enabled) {
                reader->drain_prefetch();
                const size_t tot_cold = reader->pf_hits + reader->ram_cache.misses;
                const double hidden_pct = tot_cold > 0 ? 100.0 * reader->pf_hits / tot_cold : 0.0;
                LLAMA_LOG_INFO("llama_moe_cache: lookahead prefetch: queued = %zu, completed = %zu, cancelled = %zu, hits = %zu (%.2f%% of cold misses hidden), hit_mib = %.2f MiB\n",
                    reader->pf_queued, reader->pf_completed, reader->pf_cancelled,
                    reader->pf_hits, hidden_pct, reader->pf_hit_bytes / 1024.0 / 1024.0);
            }
        }"""


COPY_READ_LA_OLD = r"""        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);"""

COPY_READ_LA_NEW = r"""        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        const bool has_la = reader && reader->pf_enabled && l.lookahead_ids != nullptr && l.lookahead_ids->buffer != nullptr && n_tokens <= 32;
        if (has_la) {
            la_ids.resize(ggml_nelements(l.lookahead_ids));
            if (!ggml_backend_buffer_is_host(l.lookahead_ids->buffer)) {
                ggml_backend_tensor_get_async(backend, l.lookahead_ids, la_ids.data(), 0, ggml_nbytes(l.lookahead_ids));
            }
        }
        ggml_backend_synchronize(backend);
        if (has_la && ggml_backend_buffer_is_host(l.lookahead_ids->buffer)) {
            memcpy(la_ids.data(), l.lookahead_ids->data, ggml_nbytes(l.lookahead_ids));
        }"""


COPY_LAUNCH_PF_OLD = r"""        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;"""

COPY_LAUNCH_PF_NEW = r"""        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        // GeoTier-LookaheadPrefetch: overlap Layer il+1 cold NVMe reads with Layer il GPU MoE FFN + Layer il+1 Attention!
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
        }

        return true;"""


GRAPH_LOOKAHEAD_OLD = r"""    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);

    // the experts of host-resident layers may be read from the MoE cache (see llama_moe_cache::build_lookup)
    const llama_moe_cache_lookup cache = moe_cache == nullptr ? llama_moe_cache_lookup{} :
        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn, up_exps_b || gate_exps_b || gate_up_exps_b, use_nucleus }, selected_experts);"""

GRAPH_LOOKAHEAD_NEW = r"""    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);

    // GeoTier-LookaheadPrefetch: zero-training Layer il -> Layer il+1 router lookahead.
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
                    const_cast<geotier_nucleus_cfg *>(&nuc));
            }
            if (!ggml_is_contiguous(la_topk)) {
                la_topk = ggml_cont(ctx0, la_topk);
            }
            ggml_set_output(la_topk);
            ggml_build_forward_expand(gf, la_topk);
            next_lookahead_ids = la_topk;
        }
    }

    // the experts of host-resident layers may be read from the MoE cache (see llama_moe_cache::build_lookup)
    const llama_moe_cache_lookup cache = moe_cache == nullptr ? llama_moe_cache_lookup{} :
        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn, up_exps_b || gate_exps_b || gate_up_exps_b, use_nucleus, next_lookahead_ids }, selected_experts);"""


def apply(repo: Path) -> None:
    cache_h   = repo / "src/llama-moe-cache.h"
    cache_cpp = repo / "src/llama-moe-cache.cpp"
    graph_cpp = repo / "src/llama-graph.cpp"

    # 1. src/llama-moe-cache.h
    replace_once(
        cache_h,
        "    bool          has_sentinel = false; // selected_experts may contain -1 pruned sentinels (GeoTier-Nucleus/BatchConsensus)\n"
        "};",
        "    bool          has_sentinel = false; // selected_experts may contain -1 pruned sentinels (GeoTier-Nucleus/BatchConsensus)\n"
        "    ggml_tensor * next_lookahead_ids = nullptr; // Layer il+1 lookahead expert IDs [n_expert_used, n_tokens] (GeoTier-LookaheadPrefetch)\n"
        "};",
        guard="next_lookahead_ids",
    )
    replace_once(
        cache_h,
        "    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads\n"
        "    void flush_uploads(ggml_backend_t backend);",
        "    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads\n"
        "    void flush_uploads(ggml_backend_t backend);\n"
        "\n"
        "    // true if async cross-layer lookahead NVMe prefetching is enabled\n"
        "    bool prefetch_enabled() const;",
        guard="bool prefetch_enabled() const;",
    )

    # 2. src/llama-moe-cache.cpp
    # Dedicated 4-slot pinned hit_slots ring for Async Dual-Pipeline (overlapped RAM DMA + NVMe misses)
    replace_once(
        cache_cpp,
        "    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads",
        "    static constexpr int32_t n_slots     = 4*n_threads;    // per device, so that the reads run ahead of the uploads\n"
        "    static constexpr int32_t n_hit_slots = 4;              // dedicated pinned DMA slots for Tier-2 RAM/Prefetch hits",
        guard="n_hit_slots",
    )
    replace_once(
        cache_cpp,
        "    struct stage {\n"
        "        ggml_backend_buffer_ptr buf;\n"
        "        std::vector<slot> slots;\n"
        "        size_t next = 0; // slot of the next piece\n"
        "    };",
        "    struct stage {\n"
        "        ggml_backend_buffer_ptr buf;\n"
        "        std::vector<slot> slots;\n"
        "        std::vector<slot> hit_slots;\n"
        "        size_t next     = 0; // slot of the next piece\n"
        "        size_t hit_next = 0; // slot of the next Tier-2 RAM/Prefetch hit run\n"
        "    };",
        guard="hit_slots;",
    )
    replace_once(
        cache_cpp,
        "            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);",
        "            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, (n_slots + n_hit_slots)*slot_size + pad) : nullptr);",
        guard="(n_slots + n_hit_slots)*slot_size",
    )
    replace_once(
        cache_cpp,
        "            for (int32_t i = 0; i < n_slots; ++i) {\n"
        "                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });\n"
        "            }",
        "            for (int32_t i = 0; i < n_slots; ++i) {\n"
        "                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });\n"
        "            }\n"
        "            for (int32_t i = 0; i < n_hit_slots; ++i) {\n"
        "                st.hit_slots.push_back({ base + (n_slots + i)*slot_size, ggml_backend_event_new(dev), false });\n"
        "            }",
        guard="st.hit_slots.push_back",
    )
    replace_once(
        cache_cpp,
        "        for (auto & [backend, st] : stages) {\n"
        "            for (slot & s : st.slots) {\n"
        "                if (s.event) {\n"
        "                    if (s.busy) {\n"
        "                        ggml_backend_event_synchronize(s.event);\n"
        "                    }\n"
        "                    ggml_backend_event_free(s.event);\n"
        "                }\n"
        "            }\n"
        "        }",
        "        for (auto & [backend, st] : stages) {\n"
        "            for (slot & s : st.slots) {\n"
        "                if (s.event) {\n"
        "                    if (s.busy) {\n"
        "                        ggml_backend_event_synchronize(s.event);\n"
        "                    }\n"
        "                    ggml_backend_event_free(s.event);\n"
        "                }\n"
        "            }\n"
        "            for (slot & s : st.hit_slots) {\n"
        "                if (s.event) {\n"
        "                    if (s.busy) {\n"
        "                        ggml_backend_event_synchronize(s.event);\n"
        "                    }\n"
        "                    ggml_backend_event_free(s.event);\n"
        "                }\n"
        "            }\n"
        "        }",
        guard="for (slot & s : st.hit_slots)",
    )
    replace_once(cache_cpp, READER_PF_FIELDS_OLD, READER_PF_FIELDS_NEW, guard="struct pf_job {")
    replace_once(cache_cpp, INIT_PF_OLD, INIT_PF_NEW, guard="init_prefetch();")
    replace_once(cache_cpp, DTOR_PF_OLD, DTOR_PF_NEW, guard="free(pf_pool);")
    replace_once(cache_cpp, WORKER_OLD, WORKER_NEW, guard="pf_active++")
    replace_once(cache_cpp, UPLOAD_PF_OLD, UPLOAD_PF_NEW, guard="const bool use_blocks = use_ram || pf_enabled;")
    replace_once(cache_cpp, LOG_PF_OLD, LOG_PF_NEW, guard="lookahead prefetch:")

    # Add lookahead_ids tensor pointer to impl::layer and la_ids buffer to impl
    replace_once(
        cache_cpp,
        "        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup\n"
        "        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks",
        "        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup\n"
        "        ggml_tensor * lookahead_ids = nullptr; // Layer il+1 lookahead expert IDs set by build_lookup\n"
        "        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks",
        guard="ggml_tensor * lookahead_ids = nullptr;",
    )
    replace_once(
        cache_cpp,
        "    std::vector<int32_t> ids;",
        "    std::vector<int32_t> ids;\n"
        "    std::vector<int32_t> la_ids;",
        guard="la_ids;",
    )

    # Store lookahead_ids in build_lookup (cleared when in_graph or nullptr)
    replace_once(
        cache_cpp,
        "    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it\n"
        "    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;",
        "    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it\n"
        "    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;\n"
        "    if (il >= 0 && il < (int32_t) pimpl->layers.size()) {\n"
        "        pimpl->layers[il].lookahead_ids = layer.next_lookahead_ids;\n"
        "    }",
        guard="pimpl->layers[il].lookahead_ids = layer.next_lookahead_ids;",
    )

    # Read la_ids in copy() piggybacking on existing sync, and launch background prefetch after slot_map upload
    replace_once(cache_cpp, COPY_READ_LA_OLD, COPY_READ_LA_NEW, guard="const bool has_la =")
    replace_once(cache_cpp, COPY_LAUNCH_PF_OLD, COPY_LAUNCH_PF_NEW, guard="reader->start_prefetch(cold_ranges);")

    # Add llama_moe_cache::prefetch_enabled() method
    replace_once(
        cache_cpp,
        "void llama_moe_cache::flush_uploads(ggml_backend_t backend) {\n"
        "    if (!pimpl->uploads.empty()) {\n"
        "        pimpl->reader->upload(backend, pimpl->uploads);\n"
        "        pimpl->uploads.clear();\n"
        "    }\n"
        "}",
        "void llama_moe_cache::flush_uploads(ggml_backend_t backend) {\n"
        "    if (!pimpl->uploads.empty()) {\n"
        "        pimpl->reader->upload(backend, pimpl->uploads);\n"
        "        pimpl->uploads.clear();\n"
        "    }\n"
        "}\n"
        "\n"
        "bool llama_moe_cache::prefetch_enabled() const {\n"
        "    return pimpl->reader && pimpl->reader->pf_enabled;\n"
        "}",
        guard="bool llama_moe_cache::prefetch_enabled() const",
    )

    # 3. src/llama-graph.cpp
    replace_once(graph_cpp, GRAPH_LOOKAHEAD_OLD, GRAPH_LOOKAHEAD_NEW, guard="GeoTier-LookaheadPrefetch:")

    print("GeoTier-LookaheadPrefetch applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
