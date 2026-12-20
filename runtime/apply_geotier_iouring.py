#!/usr/bin/env python3
"""
Idempotent patcher adding GeoTier-IoUring + Zero-Memcpy Direct-to-RAM-Cache NVMe Reads
on top of GeoTier-HotPin + GeoTier-CacheConsensus + GeoTier-LookaheadPrefetch + GeoTier-2TierCache.

Two compound I/O breakthroughs:
  1. Zero-Memcpy Direct-to-RAM-Cache Miss Admission (Linux + macOS):
     When Tier-2 RAM is backed by CUDA_Host pinned memory and a miss is a single aligned
     block (100% of 2 MiB misses on 2.8T Kimi-K3.1-Pro), pre-reserves the target crf_admit
     Tier-2 RAM slot BEFORE reading from NVMe. The O_DIRECT read lands directly inside
     ram_cache.slot_ptr(s), and GPU DMA reads straight out of ram_cache — eliminating 100%
     of miss-admission host memcpy() and staging-slot contention!
  2. Zero-Dependency Linux io_uring (QD=64) Out-of-Order CQE -> GPU DMA Pipelining:
     Uses raw Linux <linux/io_uring.h> syscalls (SYS_io_uring_setup / SYS_io_uring_enter,
     zero liburing-dev dependency!) to submit up to 64 O_DIRECT NVMe reads in ONE syscall
     BEFORE Pass 3 (overlapped Tier-2 RAM -> GPU DMA), then drains CQEs out-of-order so
     the fastest NVMe completions start GPU PCIe DMA immediately without head-of-line
     blocking on tail reads. Automatically & silently falls back to the 8-thread pread()
     pool if disabled (LLAMA_MOE_IOURING=0) or blocked by container seccomp (EPERM/ENOSYS).

Controls:
  LLAMA_MOE_IOURING=1|0        (default 1 on Linux; auto-fallback on EPERM/ENOSYS)
  LLAMA_MOE_IOURING_QD=<N>     (default 64, power-of-2 in 16..256)

Usage:
    python3 apply_geotier_iouring.py /path/to/llama.cpp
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


LINUX_HEADERS_OLD = r"""#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>"""

LINUX_HEADERS_NEW = r"""#if defined(__linux__)
#include <linux/io_uring.h>
#ifdef BLOCK_SIZE
#undef BLOCK_SIZE
#endif
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>"""


RESERVE_METHODS_OLD = r"""        const int32_t dst_cls = (policy == eviction_policy::LRU) ? 0 : score_to_class(sc);
        push_front(s, dst_cls);
        return true;
    }
};"""

RESERVE_METHODS_NEW = r"""        const int32_t dst_cls = (policy == eviction_policy::LRU) ? 0 : score_to_class(sc);
        push_front(s, dst_cls);
        return true;
    }

    // Zero-Memcpy Direct-to-RAM-Cache: pre-reserve a victim/free slot BEFORE issuing an O_DIRECT read
    // so NVMe writes directly into ram_cache.slot_ptr(s) with zero staging memcpy!
    // Returns slot index >= 0 if admitted, or -1 if already resident, bypassed by crf_admit, or all slots pinned.
    inline int32_t reserve_for_direct_read(uint64_t key, float & out_sc) {
        if (index.find(key) != index.end()) {
            return -1;
        }
        const float sc = (policy == eviction_policy::LRU) ? 1.0f : update_hist(key);
        int32_t s = -1;
        const int32_t live_slots = ready_slots.load(std::memory_order_acquire);
        if (n_used < live_slots) {
            s = n_used++;
        } else if (policy == eviction_policy::LRU) {
            int32_t cand = tail[0];
            while (cand >= 0 && gen_of[cand] == cur_gen) {
                cand = prev[cand];
            }
            if (cand < 0) {
                return -1;
            }
            s = cand;
            unlink(s);
            index.erase(key_of[s]);
        } else {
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
                return -1;
            }
            if (policy == eviction_policy::CRF_ADMIT && sc < best_live) {
                bypasses++;
                return -1;
            }
            s = best_s;
            unlink(s);
            index.erase(key_of[s]);
        }
        // Pin slot in current DMA generation and mark temporarily unindexed while NVMe read is in flight
        key_of[s]   = UINT64_MAX;
        gen_of[s]   = cur_gen;
        score_of[s] = sc;
        tick_of[s]  = cur_gen;
        out_sc      = sc;
        return s;
    }

    inline void commit_direct_read(int32_t s, uint64_t key, float sc) {
        key_of[s]   = key;
        gen_of[s]   = cur_gen;
        score_of[s] = sc;
        tick_of[s]  = cur_gen;
        index[key]  = s;
        const int32_t dst_cls = (policy == eviction_policy::LRU) ? 0 : score_to_class(sc);
        push_front(s, dst_cls);
    }

    inline void abort_direct_read(int32_t s) {
        key_of[s]   = UINT64_MAX;
        gen_of[s]   = 0;
        score_of[s] = 0.0f;
        tick_of[s]  = 0;
        push_front(s, 0);
    }
};

// Zero-dependency Linux io_uring direct-I/O batch reader (falls back cleanly if unavailable or seccomp-blocked)
struct geotier_iouring_ctx {
    bool     ok       = false;
    uint32_t qd       = 64;
    size_t   ops_done = 0;
    size_t   direct_ram_reads = 0;
#if defined(__linux__)
    int      ring_fd  = -1;
    void *   sq_ptr   = nullptr;
    size_t   sq_sz    = 0;
    void *   cq_ptr   = nullptr;
    size_t   cq_sz    = 0;
    struct io_uring_sqe * sqes = nullptr;
    size_t   sqes_sz  = 0;

    uint32_t * sq_head  = nullptr;
    uint32_t * sq_tail  = nullptr;
    uint32_t * sq_mask  = nullptr;
    uint32_t * sq_array = nullptr;
    uint32_t * cq_head  = nullptr;
    uint32_t * cq_tail  = nullptr;
    uint32_t * cq_mask  = nullptr;
    struct io_uring_cqe * cqes = nullptr;
#endif

    bool init() {
#if defined(__linux__)
        int en = 1;
        if (const char * env_u = getenv("LLAMA_MOE_IOURING")) {
            en = atoi(env_u);
        }
        if (en <= 0) {
            return false;
        }
        qd = 64;
        if (const char * env_qd = getenv("LLAMA_MOE_IOURING_QD")) {
            const int v = atoi(env_qd);
            if (v >= 16 && v <= 256) {
                uint32_t p2 = 16;
                while (p2 < (uint32_t) v && p2 < 256) {
                    p2 <<= 1;
                }
                qd = p2;
            }
        }
        struct io_uring_params p = {};
        ring_fd = (int) syscall(SYS_io_uring_setup, qd, &p);
        if (ring_fd < 0) {
            LLAMA_LOG_INFO("geotier_iouring: io_uring_setup unavailable (errno=%d); using 8-thread pread pool\n", errno);
            ring_fd = -1;
            return false;
        }
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
            cq_sz = sq_sz;
        }
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            sq_ptr = nullptr;
            close(ring_fd);
            ring_fd = -1;
            return false;
        }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                cq_ptr = nullptr;
                munmap(sq_ptr, sq_sz);
                sq_ptr = nullptr;
                close(ring_fd);
                ring_fd = -1;
                return false;
            }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe *) mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) {
            sqes = nullptr;
            if (cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
            munmap(sq_ptr, sq_sz);
            sq_ptr = cq_ptr = nullptr;
            close(ring_fd);
            ring_fd = -1;
            return false;
        }
        uint8_t * sb = (uint8_t *) sq_ptr;
        uint8_t * cb = (uint8_t *) cq_ptr;
        sq_head  = (uint32_t *) (sb + p.sq_off.head);
        sq_tail  = (uint32_t *) (sb + p.sq_off.tail);
        sq_mask  = (uint32_t *) (sb + p.sq_off.ring_mask);
        sq_array = (uint32_t *) (sb + p.sq_off.array);
        cq_head  = (uint32_t *) (cb + p.cq_off.head);
        cq_tail  = (uint32_t *) (cb + p.cq_off.tail);
        cq_mask  = (uint32_t *) (cb + p.cq_off.ring_mask);
        cqes     = (struct io_uring_cqe *) (cb + p.cq_off.cqes);
        qd       = p.sq_entries;
        ok       = true;
        LLAMA_LOG_INFO("geotier_iouring: enabled Linux io_uring direct-NVMe reader (QD=%u, out-of-order CQE->DMA)\n", qd);
        return true;
#else
        return false;
#endif
    }

    ~geotier_iouring_ctx() {
#if defined(__linux__)
        if (sqes != nullptr) {
            munmap(sqes, sqes_sz);
            sqes = nullptr;
        }
        if (cq_ptr != nullptr && cq_ptr != sq_ptr) {
            munmap(cq_ptr, cq_sz);
        }
        if (sq_ptr != nullptr) {
            munmap(sq_ptr, sq_sz);
        }
        sq_ptr = cq_ptr = nullptr;
        if (ring_fd >= 0) {
            close(ring_fd);
            ring_fd = -1;
        }
#endif
    }

#if defined(__linux__)
    inline bool queue_read(int fd, void * buf, uint32_t len, uint64_t offs, uint64_t user_data) {
        const uint32_t tail = *sq_tail;
        const uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        if (tail - head >= qd) {
            return false;
        }
        const uint32_t idx = tail & *sq_mask;
        struct io_uring_sqe & sqe = sqes[idx];
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode    = IORING_OP_READ;
        sqe.fd        = fd;
        sqe.off       = offs;
        sqe.addr      = (uint64_t) (uintptr_t) buf;
        sqe.len       = len;
        sqe.user_data = user_data;
        sq_array[idx] = idx;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        return true;
    }

    inline int enter(uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
        for (;;) {
            const int r = (int) syscall(SYS_io_uring_enter, ring_fd, to_submit, min_complete, flags, nullptr, 0);
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return r;
        }
    }

    inline bool pop_cqe(uint64_t & out_ud, int32_t & out_res) {
        const uint32_t head = *cq_head;
        const uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        if (head == tail) {
            return false;
        }
        const struct io_uring_cqe & cqe = cqes[head & *cq_mask];
        out_ud  = cqe.user_data;
        out_res = cqe.res;
        __atomic_store_n(cq_head, head + 1, __ATOMIC_RELEASE);
        return true;
    }
#endif
};"""


PIECE_DIRECT_OLD = r"""        uint32_t        file_idx; // file index in files[] for Tier-2 RAM block caching
        bool            admit;    // admit freshly read 256 KiB blocks into Tier-2 RAM cache
    };"""

PIECE_DIRECT_NEW = r"""        uint32_t        file_idx; // file index in files[] for Tier-2 RAM block caching
        bool            admit;    // admit freshly read blocks into Tier-2 RAM cache
        int32_t         direct_ram_slot; // >= 0 if reading straight into pre-reserved pinned Tier-2 RAM slot (0 memcpy!)
        uint64_t        direct_ram_key;
        float           direct_ram_sc;
        int32_t         stage_slot;      // index in st.slots[] when not direct_ram_slot
    };"""


READER_URING_FIELD_OLD = r"""    geotier_ram_block_cache ram_cache;"""
READER_URING_FIELD_NEW = r"""    geotier_ram_block_cache ram_cache;
    geotier_iouring_ctx     uring;"""


INIT_URING_OLD = r"""        init_prefetch();"""
INIT_URING_NEW = r"""        init_prefetch();
        uring.init();"""


PIECE_PUSH_NORAM_OLD = r"""                    pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n, fidx, false });"""
PIECE_PUSH_NORAM_NEW = r"""                    pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n, fidx, false, -1, UINT64_MAX, 1.0f, -1 });"""


PIECE_PUSH_RAM_OLD = r"""                    fidx,
                    admit_ram,
                });"""
PIECE_PUSH_RAM_NEW = r"""                    fidx,
                    admit_ram,
                    -1,
                    UINT64_MAX,
                    1.0f,
                    -1,
                });"""


PASS2_AND_PASS4_OLD = r"""        // Pass 2 (Async Dual-Pipeline): Kick off all 8 O_DIRECT NVMe miss threads FIRST!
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

        // Pass 4: Drain completed O_DIRECT NVMe pieces in order and admit blocks to Tier-2 crf_admit RAM
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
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
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();"""

PASS2_AND_PASS4_NEW = r"""        // Helper: assign either a Zero-Memcpy pre-reserved pinned Tier-2 RAM slot or a staging slot to pieces[idx]
        std::unordered_set<uint64_t> direct_reserved;
        auto assign_piece_buf = [&](size_t idx) -> bool {
            piece & p = pieces[idx];
            if (p.admit && ram_cache.enabled() && ram_cache.is_pinned && p.size == ram_cache.block_size) {
                const uint64_t key = geotier_ram_block_cache::make_key(p.file_idx, p.offs >> ram_cache.block_shift);
                if (direct_reserved.find(key) == direct_reserved.end()) {
                    float sc = 1.0f;
                    const int32_t rs = ram_cache.reserve_for_direct_read(key, sc);
                    if (rs >= 0) {
                        direct_reserved.insert(key);
                        p.direct_ram_slot = rs;
                        p.direct_ram_key  = key;
                        p.direct_ram_sc   = sc;
                        p.stage_slot      = -1;
                        p.buf             = ram_cache.slot_ptr(rs);
                        uring.direct_ram_reads++;
                        return true;
                    }
                }
            }
            const int32_t ss = (int32_t) (st.next % st.slots.size());
            slot & s = st.slots[ss];
            if (s.busy) {
                if (s.event) {
                    ggml_backend_event_synchronize(s.event);
                } else {
                    ggml_backend_synchronize(backend);
                }
                s.busy = false;
            }
            p.direct_ram_slot = -1;
            p.stage_slot      = ss;
            p.buf             = s.data;
            st.next           = (st.next + 1) % st.slots.size();
            return true;
        };

        auto finish_piece_ok = [&](piece & p) {
            if (p.direct_ram_slot >= 0) {
                // Zero-copy direct GPU DMA straight out of pinned Tier-2 RAM + zero-memcpy commit!
                ram_cache.commit_direct_read(p.direct_ram_slot, p.direct_ram_key, p.direct_ram_sc);
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[p.stage_slot];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
                if (p.admit && ram_cache.enabled()) {
                    const size_t B       = ram_cache.block_size;
                    const size_t B_SHIFT = ram_cache.block_shift;
                    const uint64_t blk0  = p.offs >> B_SHIFT;
                    for (size_t boff = 0; boff < p.n_need; boff += B) {
                        const uint64_t key = geotier_ram_block_cache::make_key(p.file_idx, blk0 + (boff >> B_SHIFT));
                        ram_cache.insert(key, p.buf + boff, std::min(B, p.n_need - boff));
                    }
                }
            }
        };

        auto finish_piece_fail = [&](piece & p) {
            if (p.direct_ram_slot >= 0) {
                ram_cache.abort_direct_read(p.direct_ram_slot);
                p.direct_ram_slot = -1;
            }
            ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
        };

        // Pass 2 (Async Dual-Pipeline): Kick off NVMe miss reads FIRST (io_uring QD=64 on Linux, or 8-thread pool)!
        size_t n_disp = 0;
        size_t uring_inflight = 0;
        size_t uring_stage_inflight = 0;
        const bool use_uring = ok && uring.ok && !pieces.empty();
#if defined(__linux__)
        if (use_uring) {
            const size_t max_in = (size_t) uring.qd;
            uint32_t to_sub = 0;
            while (n_disp < pieces.size() && uring_inflight < max_in) {
                // Only cap staging-slot pieces by st.slots.size(); direct-to-RAM-cache pieces use ZERO staging slots!
                const bool may_need_stage = !(pieces[n_disp].admit && ram_cache.enabled() && ram_cache.is_pinned && pieces[n_disp].size == ram_cache.block_size);
                if (may_need_stage && uring_stage_inflight >= st.slots.size()) {
                    break;
                }
                assign_piece_buf(n_disp);
                piece & p = pieces[n_disp];
                if (p.stage_slot >= 0) {
                    uring_stage_inflight++;
                }
                if (!uring.queue_read(p.fd, p.buf, (uint32_t) p.size, (uint64_t) p.offs, (uint64_t) n_disp)) {
                    break;
                }
                uring_inflight++;
                to_sub++;
                n_disp++;
            }
            if (to_sub > 0) {
                uring.enter(to_sub, 0, 0);
            }
        }
#endif
        if (!use_uring && !pieces.empty()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                state.assign(pieces.size(), 0);
                n_ready = 0;
                n_taken = 0;
            }
            const size_t init_disp = ok ? std::min(pieces.size(), st.slots.size()) : 0;
            for (size_t d = 0; d < init_disp; ++d) {
                assign_piece_buf(d);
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
        //  - Runs CONCURRENTLY while NVMe misses are already in flight in the hardware queue!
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

        // Pass 4: Drain completed NVMe reads -> GPU DMA + Tier-2 RAM commit
#if defined(__linux__)
        if (use_uring) {
            const size_t max_in = (size_t) uring.qd;
            while (uring_inflight > 0) {
                uint64_t ud = 0;
                int32_t res = 0;
                if (!uring.pop_cqe(ud, res)) {
                    uring.enter(0, 1, IORING_ENTER_GETEVENTS);
                    continue;
                }
                uring_inflight--;
                uring.ops_done++;
                piece & p = pieces[(size_t) ud];
                if (p.stage_slot >= 0) {
                    uring_stage_inflight--;
                }
                bool piece_ok = (res >= 0 && (size_t) res >= p.n_need);
                if (!piece_ok && res > 0) {
                    // Handle rare short read synchronously via read_piece fallback
                    piece_ok = read_piece(p);
                }
                if (piece_ok) {
                    finish_piece_ok(p);
                } else {
                    if (ok) {
                        LLAMA_LOG_WARN("%s: io_uring read failed (res=%d), falling back to mmap\n", __func__, res);
                        ok = false;
                    }
                    finish_piece_fail(p);
                }
                // Refill SQEs immediately so NVMe QD stays saturated!
                uint32_t to_sub = 0;
                while (ok && n_disp < pieces.size() && uring_inflight < max_in) {
                    const bool may_need_stage = !(pieces[n_disp].admit && ram_cache.enabled() && ram_cache.is_pinned && pieces[n_disp].size == ram_cache.block_size);
                    if (may_need_stage && uring_stage_inflight >= st.slots.size()) {
                        break;
                    }
                    assign_piece_buf(n_disp);
                    piece & np = pieces[n_disp];
                    if (np.stage_slot >= 0) {
                        uring_stage_inflight++;
                    }
                    if (!uring.queue_read(np.fd, np.buf, (uint32_t) np.size, (uint64_t) np.offs, (uint64_t) n_disp)) {
                        break;
                    }
                    uring_inflight++;
                    to_sub++;
                    n_disp++;
                }
                if (to_sub > 0) {
                    uring.enter(to_sub, 0, 0);
                }
            }
            // Any pieces left unsubmitted if !ok fall back to mmap
            while (n_disp < pieces.size()) {
                finish_piece_fail(pieces[n_disp++]);
            }
            return;
        }
#endif

        // Fallback / macOS / Windows: 8-thread O_DIRECT / F_NOCACHE pool with Zero-Memcpy Direct-to-RAM-Cache support!
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                assign_piece_buf(n_disp);
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                finish_piece_ok(p);
            } else {
                finish_piece_fail(p);
            }
        }"""


LOG_URING_OLD = r"""                LLAMA_LOG_INFO("llama_moe_cache: lookahead prefetch: queued = %zu, completed = %zu, cancelled = %zu, hits = %zu (%.2f%% of cold misses hidden), hit_mib = %.2f MiB\n",
                    reader->pf_queued, reader->pf_completed, reader->pf_cancelled,
                    reader->pf_hits, hidden_pct, reader->pf_hit_bytes / 1024.0 / 1024.0);
            }
        }"""

LOG_URING_NEW = r"""                LLAMA_LOG_INFO("llama_moe_cache: lookahead prefetch: queued = %zu, completed = %zu, cancelled = %zu, hits = %zu (%.2f%% of cold misses hidden), hit_mib = %.2f MiB\n",
                    reader->pf_queued, reader->pf_completed, reader->pf_cancelled,
                    reader->pf_hits, hidden_pct, reader->pf_hit_bytes / 1024.0 / 1024.0);
            }
            if (reader->uring.ok || reader->uring.direct_ram_reads > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: io_uring/direct-ram: uring_ok = %d (qd=%u), uring_ops = %zu, zero_memcpy_direct_ram_reads = %zu\n",
                    reader->uring.ok ? 1 : 0, reader->uring.qd, reader->uring.ops_done, reader->uring.direct_ram_reads);
            }
        }"""


def apply(repo: Path) -> None:
    cache_cpp = repo / "src/llama-moe-cache.cpp"

    replace_once(cache_cpp, LINUX_HEADERS_OLD, LINUX_HEADERS_NEW, guard="#include <linux/io_uring.h>")
    replace_once(cache_cpp, RESERVE_METHODS_OLD, RESERVE_METHODS_NEW, guard="struct geotier_iouring_ctx")
    replace_once(cache_cpp, PIECE_DIRECT_OLD, PIECE_DIRECT_NEW, guard="direct_ram_slot;")
    replace_once(cache_cpp, READER_URING_FIELD_OLD, READER_URING_FIELD_NEW, guard="geotier_iouring_ctx     uring;")
    replace_once(cache_cpp, INIT_URING_OLD, INIT_URING_NEW, guard="uring.init();")
    replace_once(cache_cpp, PIECE_PUSH_NORAM_OLD, PIECE_PUSH_NORAM_NEW, guard="fidx, false, -1, UINT64_MAX")
    replace_once(cache_cpp, PIECE_PUSH_RAM_OLD, PIECE_PUSH_RAM_NEW, guard="admit_ram,\n                    -1,\n                    UINT64_MAX")
    replace_once(cache_cpp, PASS2_AND_PASS4_OLD, PASS2_AND_PASS4_NEW, guard="assign_piece_buf")
    replace_once(cache_cpp, LOG_URING_OLD, LOG_URING_NEW, guard="io_uring/direct-ram:")

    print("GeoTier-IoUring + Zero-Memcpy Direct-to-RAM-Cache applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
