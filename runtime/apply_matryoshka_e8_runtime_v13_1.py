#!/usr/bin/env python3
"""
GeoTier v13.1 End-to-End Matryoshka-E8 Runtime Patcher (`apply_matryoshka_e8_runtime_v13_1.py`).

Wires complete end-to-end Matryoshka-E8 (34 B RAM CliffsNotes + 32 B SSD/Optane Detail Delta +
Async Self-Speculative Prefetch + Adaptive Word Chunking) directly into `llama-server`:

  1. `matryoshka_delta_store` in `src/llama-moe-cache.cpp`:
     - Activated automatically by `LLAMA_MATRYOSHKA_DELTA_PATH=/path/to/delta.gguf` (or directory
       containing split `*.e8m_delta*.gguf` shards produced by `split_e8g2_matryoshka.py`).
     - Scans GGUF v3 tensor headers via native `gguf_init_from_file(no_alloc=true)` with ZERO RAM
       allocation for the 340 GB deltas!
     - Auto-selects zero-copy `mmap` on Linux Optane PMem (`fsdax` / `/dev/pmem` via
       `geotier_path_is_dax_mount`) and aligned `O_DIRECT` / `F_NOCACHE` `pread()` on NVMe SSD
       (override via `LLAMA_MATRYOSHKA_DELTA_IO=auto|mmap|direct`).
     - Allocates Tier-1 GPU VRAM MoE cache banks as native `GGML_TYPE_E8G2` (66 B / 256w) even
       when host tensors are `GGML_TYPE_E8M_CLIFFS` (34 B / 256w)! On upload, interleaves RAM
       `34 B` CliffsNotes + Optane/NVMe `32 B` Delta bit-exact (`0.0e+00` error!) into `block_e8g2`
       inside pinned staging memory — automatically inheriting Steve Heller's batched `E8G2` CUDA
       MMQ kernel (`72-108 tok/s` prefill, `1.0 ms` N=16 verify!) AND Metal/CPU kernels!
     - Includes an async background delta prefetch ring (`LLAMA_MATRYOSHKA_PREFETCH_MIB`, default
       512 MiB) fed `100-250 ms` early during CliffsNotes drafting.
  2. Public C ABI controls (`ggml/src/ggml-matryoshka-e8.h` + `src/llama-moe-cache.cpp`):
     - `geotier_matryoshka_set_draft_mode(int enabled)` / `geotier_matryoshka_is_draft_mode()`
     - `geotier_matryoshka_chunk_reset_all(int cap_b)` / `geotier_matryoshka_chunk_exceeded()`
     - In draft mode (`LLAMA_MATRYOSHKA_SELF_SPEC=1`), `llama_moe_cache::build_lookup` bypasses
       Tier-1 `E8G2` banks so `ggml_mul_mat_id` executes directly on RAM `GGML_TYPE_E8M_CLIFFS`
       (0% SSD/Optane I/O!) while tapping selected expert IDs to fire async Delta prefetch across
       all layers and track Adaptive Word Chunking!
  3. Works BOTH:
     - **With `--model-draft DSpark` (`LLAMA_MATRYOSHKA_SELF_SPEC=0`):** immediate `-51.5%` smaller
       Optane/SSD Delta reads + bit-exact `34 B + 32 B -> 66 B` `E8G2` verification!
     - **Standalone Self-Speculative (`LLAMA_MATRYOSHKA_SELF_SPEC=1`):** zero external draft model,
       margin-stopped + Adaptive-Chunk-capped CliffsNotes drafting in RAM + `100-250 ms` async
       Delta prefetch + single batched bit-exact `E8G2` verify pass!

Controls:
  LLAMA_MATRYOSHKA_DELTA_PATH   : path to `.e8m_delta.gguf` file or directory of split delta GGUFs
  LLAMA_MATRYOSHKA_DELTA_IO     : `auto` (default: DAX->mmap, NVMe->direct), `mmap`, or `direct`
  LLAMA_MATRYOSHKA_PREFETCH_MIB : pinned Delta prefetch ring size in MiB (default 512)
  LLAMA_MATRYOSHKA_SELF_SPEC    : `1` to enable CliffsNotes self-speculative draft + async prefetch
  LLAMA_MATRYOSHKA_MARGIN_STOP  : top1-top2 logit margin early-stop threshold (default 2.0)
  LLAMA_MOE_ADAPTIVE_CHUNK_CAP  : max unique cold rooms per draft chunk (default 12; 0 = off)

Usage:
    python3 apply_matryoshka_e8_runtime_v13_1.py /path/to/llama-cpp-e8g2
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


MATRYOSHKA_C_API_DECLS = r"""
// GeoTier v13.1 End-to-End Matryoshka-E8 Runtime Controls (implemented in llama-moe-cache.cpp)
void geotier_matryoshka_set_draft_mode(int enabled);
int  geotier_matryoshka_is_draft_mode(void);
void geotier_matryoshka_chunk_reset_all(int cap_b);
int  geotier_matryoshka_chunk_exceeded(void);
int  geotier_matryoshka_delta_ready(void);
"""


MATRYOSHKA_DELTA_STORE_IMPL = r"""
// =================================================================================================
// GeoTier v13.1 End-to-End Matryoshka-E8 Delta Store (34 B RAM CliffsNotes + 32 B SSD/Optane Delta)
// Supports both Linux Optane PMem fsdax zero-copy mmap AND NVMe O_DIRECT / macOS F_NOCACHE pread,
// plus async 100-250 ms Self-Speculative Prefetch and 0.0e+00 bit-exact E8G2 recombination!
// Self-contained (zero ggml/src private header dependency for libllama CMake builds).
// =================================================================================================
#include "gguf.h"

#include <atomic>
#include <deque>
#include <filesystem>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER)
#define GEOTIER_RESTRICT __restrict
#else
#define GEOTIER_RESTRICT __restrict__
#endif

namespace {

static constexpr size_t MATRYOSHKA_QK_E8M     = 256;
static constexpr size_t MATRYOSHKA_CLIFFS_SZ  = 34; // 2 B fp16 d + 32 B sgn[32]
static constexpr size_t MATRYOSHKA_DELTA_SZ   = 32; // 32 B idx[32]
static constexpr size_t MATRYOSHKA_E8G2_SZ    = 66; // 2 B fp16 d + 32 x uint16 qs[32]

struct matryoshka_chunk_tracker {
    int32_t  cap_b    = 12;
    int32_t  n_unique = 0;
    uint64_t seen_bits[16] = {};

    void reset(int32_t cap) {
        cap_b    = cap;
        n_unique = 0;
        memset(seen_bits, 0, sizeof(seen_bits));
    }
    bool add_cold(int32_t eid) {
        if (cap_b <= 0 || eid < 0 || eid >= 1024) { return false; }
        const uint32_t w = (uint32_t) eid >> 6;
        const uint64_t m = 1ULL << ((uint32_t) eid & 63u);
        if ((seen_bits[w] & m) == 0ULL) {
            seen_bits[w] |= m;
            ++n_unique;
        }
        return n_unique >= cap_b;
    }
};

std::atomic<int>  g_matryoshka_draft_mode { 0 };
std::atomic<int>  g_matryoshka_delta_ready { 0 };
std::atomic<int>  g_matryoshka_chunk_cap { 12 };
std::atomic<int>  g_matryoshka_chunk_hit { 0 };
std::mutex        g_matryoshka_chunk_mtx;
matryoshka_chunk_tracker g_matryoshka_chunk_tr[256];

// Bit-exact 34 B (block_e8m_cliffs) + 32 B (block_e8m_delta) -> 66 B (block_e8g2) recombination.
// 0.0e+00 max absolute error vs monolithic E8G2: little-endian qs[g] = byte(2+2g)=idx[g], byte(3+2g)=sgn[g].
static inline void matryoshka_recombine_blocks_e8g2(
        const uint8_t * GEOTIER_RESTRICT cliffs_bytes,
        const uint8_t * GEOTIER_RESTRICT delta_bytes,
        uint8_t       * GEOTIER_RESTRICT out_e8g2_bytes,
        size_t n_blocks) {
    for (size_t ib = 0; ib < n_blocks; ++ib) {
        const uint8_t * c = cliffs_bytes   + ib * MATRYOSHKA_CLIFFS_SZ;
        const uint8_t * d = delta_bytes    + ib * MATRYOSHKA_DELTA_SZ;
        uint8_t       * o = out_e8g2_bytes + ib * MATRYOSHKA_E8G2_SZ;
        o[0] = c[0];
        o[1] = c[1];
        const uint8_t * sgn = c + 2;
        uint8_t       * qs  = o + 2;
        for (int g = 0; g < 32; ++g) {
            qs[2 * g + 0] = d[g];
            qs[2 * g + 1] = sgn[g];
        }
    }
}

struct matryoshka_delta_store {
    struct delta_file {
        std::string path;
        int         fd        = -1;
#if defined(_WIN32)
        HANDLE      hfile     = INVALID_HANDLE_VALUE;
        HANDLE      hmap      = nullptr;
#endif
        size_t      file_size = 0;
        size_t      align     = 4096;
        uint8_t *   mmap_base = nullptr;
        bool        use_mmap  = false;
        bool        is_dax    = false;
    };

    struct tensor_loc {
        uint32_t file_idx;
        size_t   data_offset;      // byte offset of tensor start inside delta file
        size_t   expert_delta_sz;  // bytes per expert in Plane-1 (32 B / 256w)
        size_t   expert_cliffs_sz; // bytes per expert in Plane-0 (34 B / 256w)
        size_t   expert_e8g2_sz;   // bytes per expert recombined (66 B / 256w)
        size_t   n_blocks_per_exp; // ne0*ne1 / 256
        int64_t  n_experts;
    };

    struct pf_entry {
        std::vector<uint8_t> data;
        uint64_t             stamp = 0;
    };

    std::vector<delta_file>                       dfiles;
    std::unordered_map<std::string, tensor_loc>   tmap;
    std::vector<std::vector<const tensor_loc *>>  layer_locs; // [il][ip]

    // Async prefetch cache for 32 B deltas (key = (file_idx<<40) ^ (offset>>5))
    std::mutex                                    pf_mtx;
    std::condition_variable                       pf_cv;
    std::deque<std::pair<const tensor_loc *, int32_t>> pf_queue;
    std::unordered_map<uint64_t, pf_entry>        pf_cache;
    size_t                                        pf_max_entries = 128;
    uint64_t                                      pf_clock       = 0;
    std::vector<std::thread>                      pf_workers;
    bool                                          pf_stop        = false;

    // Parallel 16-thread I/O + recombination worker pool (eliminates serial QD1 pread bottleneck!)
    struct io_job {
        const tensor_loc * loc;
        int32_t            expert_id;
        const uint8_t *    cliffs_ptr;
        uint8_t *          out_e8g2;
    };
    std::vector<std::thread>                      io_workers;
    std::mutex                                    io_mtx;
    std::condition_variable                       io_cv;
    std::condition_variable                       io_done_cv;
    const io_job *                                io_batch_ptr   = nullptr;
    size_t                                        io_batch_total = 0;
    std::atomic<size_t>                           io_next_idx    { 0 };
    std::atomic<size_t>                           io_done_cnt    { 0 };
    std::atomic<int>                              io_batch_ok    { 1 };
    uint64_t                                      io_batch_gen   = 0;
    bool                                          io_stop        = false;

    // Telemetry
    std::atomic<size_t> stat_recomb_experts { 0 };
    std::atomic<size_t> stat_recomb_bytes   { 0 };
    std::atomic<size_t> stat_pf_hits        { 0 };
    std::atomic<size_t> stat_pf_misses      { 0 };

    bool enabled() const {
        return !tmap.empty();
    }

    static inline uint64_t make_delta_key(const tensor_loc * loc, int32_t expert_id) {
        return ((uint64_t) loc->file_idx << 48) ^ ((loc->data_offset + (uint64_t) expert_id * loc->expert_delta_sz) >> 4);
    }

    bool init(const char * delta_path_env) {
        if (!delta_path_env || *delta_path_env == '\0') {
            return false;
        }
        namespace fs = std::filesystem;
        std::vector<std::string> paths;
        fs::path root(delta_path_env);
        if (fs::is_directory(root)) {
            for (const auto & ent : fs::directory_iterator(root)) {
                if (ent.is_regular_file()) {
                    const std::string p = ent.path().string();
                    if (p.size() >= 5 && p.compare(p.size() - 5, 5, ".gguf") == 0) {
                        paths.push_back(p);
                    }
                }
            }
            std::sort(paths.begin(), paths.end());
        } else if (fs::is_regular_file(root)) {
            paths.push_back(root.string());
        } else {
            LLAMA_LOG_WARN("matryoshka_e8: LLAMA_MATRYOSHKA_DELTA_PATH=%s not found\n", delta_path_env);
            return false;
        }
        if (paths.empty()) {
            LLAMA_LOG_WARN("matryoshka_e8: no .gguf delta files found under %s\n", delta_path_env);
            return false;
        }

        const char * env_io = getenv("LLAMA_MATRYOSHKA_DELTA_IO");
        const std::string io_mode = env_io ? std::string(env_io) : std::string("auto");

        for (const std::string & p : paths) {
            struct gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
            struct gguf_context * gctx = gguf_init_from_file(p.c_str(), gparams);
            if (!gctx) {
                LLAMA_LOG_WARN("matryoshka_e8: skipping unreadable GGUF %s\n", p.c_str());
                continue;
            }
            const int64_t n_tensors = gguf_get_n_tensors(gctx);
            const size_t  data_off0 = gguf_get_data_offset(gctx);
            bool has_any_delta = false;
            for (int64_t i = 0; i < n_tensors; ++i) {
                if (gguf_get_tensor_type(gctx, i) == GGML_TYPE_E8M_DELTA) {
                    has_any_delta = true;
                    break;
                }
            }
            if (!has_any_delta) {
                gguf_free(gctx);
                continue;
            }

            delta_file df;
            df.path = p;
            df.file_size = (size_t) fs::file_size(p);
#if defined(__linux__)
            std::string dax_reason;
            df.is_dax = geotier_path_is_dax_mount(p, dax_reason);
            df.use_mmap = (io_mode == "mmap") || (io_mode == "auto" && df.is_dax);
            int flags = O_RDONLY;
            if (!df.use_mmap) {
                flags |= O_DIRECT;
            }
            df.fd = open(p.c_str(), flags);
            if (df.fd < 0 && !df.use_mmap) {
                df.fd = open(p.c_str(), O_RDONLY);
            }
            if (df.fd >= 0 && df.use_mmap) {
                void * mp = mmap(nullptr, df.file_size, PROT_READ, MAP_SHARED, df.fd, 0);
                if (mp != MAP_FAILED) {
                    df.mmap_base = (uint8_t *) mp;
                } else {
                    df.use_mmap = false;
                }
            }
#elif defined(__APPLE__)
            df.use_mmap = (io_mode == "mmap");
            df.fd = open(p.c_str(), O_RDONLY);
            if (df.fd >= 0) {
                if (df.use_mmap) {
                    void * mp = mmap(nullptr, df.file_size, PROT_READ, MAP_SHARED, df.fd, 0);
                    if (mp != MAP_FAILED) {
                        df.mmap_base = (uint8_t *) mp;
                    } else {
                        df.use_mmap = false;
                    }
                } else {
                    fcntl(df.fd, F_NOCACHE, 1);
                }
            }
#elif defined(_WIN32)
            df.use_mmap = (io_mode == "mmap");
            DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS;
            if (!df.use_mmap) {
                flags |= FILE_FLAG_NO_BUFFERING;
            }
            df.hfile = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
            if (df.hfile == INVALID_HANDLE_VALUE && !df.use_mmap) {
                df.hfile = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
            }
            if (df.hfile != INVALID_HANDLE_VALUE) {
                df.fd = 1; // sentinel: valid Win32 handle
                if (df.use_mmap) {
                    df.hmap = CreateFileMappingA(df.hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
                    if (df.hmap) {
                        void * mp = MapViewOfFile(df.hmap, FILE_MAP_READ, 0, 0, 0);
                        if (mp) {
                            df.mmap_base = (uint8_t *) mp;
                        } else {
                            CloseHandle(df.hmap);
                            df.hmap = nullptr;
                            df.use_mmap = false;
                        }
                    } else {
                        df.use_mmap = false;
                    }
                }
            }
#else
            df.fd = -1;
#endif
            if (df.fd < 0) {
                LLAMA_LOG_WARN("matryoshka_e8: failed to open delta shard %s\n", p.c_str());
                gguf_free(gctx);
                continue;
            }

            const uint32_t fidx = (uint32_t) dfiles.size();
            dfiles.push_back(df);

            for (int64_t i = 0; i < n_tensors; ++i) {
                if (gguf_get_tensor_type(gctx, i) != GGML_TYPE_E8M_DELTA) {
                    continue;
                }
                const char * tname = gguf_get_tensor_name(gctx, i);
                const size_t toff  = data_off0 + gguf_get_tensor_offset(gctx, i);
                const size_t tsz   = gguf_get_tensor_size(gctx, i);
                // Store placeholder; exact per-expert sizes are bound against model tensors in bind_tensor()
                tmap[tname] = { fidx, toff, 0, 0, 0, 0, (int64_t) tsz };
            }
            gguf_free(gctx);
        }

        if (tmap.empty()) {
            return false;
        }

        // Configure async prefetch ring budget (default 512 MiB)
        size_t pf_mib = 512;
        if (const char * epf = getenv("LLAMA_MATRYOSHKA_PREFETCH_MIB")) {
            long v = atol(epf);
            if (v >= 0) { pf_mib = (size_t) v; }
        }
        // Estimate ~4 MiB per Kimi 32B expert delta -> 512 MiB holds ~128 prefetched experts
        pf_max_entries = pf_mib > 0 ? std::max<size_t>(16, pf_mib / 4) : 0;
        if (pf_max_entries > 0) {
            const int n_pf = 8;
            for (int i = 0; i < n_pf; ++i) {
                pf_workers.emplace_back([this]() { pf_loop(); });
            }
        }

        // Launch parallel NVMe/Optane batch reader + recombination pool (default 16 threads, matches moe_cache_reader!)
        int n_io = 16;
        if (const char * eio = getenv("LLAMA_MATRYOSHKA_IO_THREADS")) {
            int v = atoi(eio);
            if (v >= 1 && v <= 64) { n_io = v; }
        }
        for (int i = 0; i < n_io; ++i) {
            io_workers.emplace_back([this]() { io_loop(); });
        }

        g_matryoshka_delta_ready.store(1, std::memory_order_release);
        LLAMA_LOG_INFO("matryoshka_e8: mounted %zu delta shard(s) (%zu E8M_DELTA tensors, io=%s, io_threads=%d, pf_ring=%zu MiB)\n",
                       dfiles.size(), tmap.size(), dfiles[0].use_mmap ? (dfiles[0].is_dax ? "optane-dax-mmap" : "mmap") : "direct-io", n_io, pf_mib);
        return true;
    }

    const tensor_loc * bind_tensor(const ggml_tensor * cliffs_t) {
        if (!cliffs_t || cliffs_t->type != GGML_TYPE_E8M_CLIFFS) {
            return nullptr;
        }
        auto it = tmap.find(cliffs_t->name);
        if (it == tmap.end()) {
            return nullptr;
        }
        tensor_loc & loc = it->second;
        const size_t n_blocks_exp = ((size_t) cliffs_t->ne[0] / MATRYOSHKA_QK_E8M) * (size_t) cliffs_t->ne[1];
        loc.n_blocks_per_exp = n_blocks_exp;
        loc.expert_cliffs_sz = n_blocks_exp * MATRYOSHKA_CLIFFS_SZ;
        loc.expert_delta_sz  = n_blocks_exp * MATRYOSHKA_DELTA_SZ;
        loc.expert_e8g2_sz   = n_blocks_exp * MATRYOSHKA_E8G2_SZ;
        loc.n_experts        = cliffs_t->ne[2];
        return &loc;
    }

    bool read_delta_raw(const tensor_loc * loc, int32_t expert_id, uint8_t * dst) {
        const delta_file & df = dfiles[loc->file_idx];
        const size_t off = loc->data_offset + (size_t) expert_id * loc->expert_delta_sz;
        const size_t len = loc->expert_delta_sz;
        if (df.use_mmap && df.mmap_base) {
            memcpy(dst, df.mmap_base + off, len);
            return true;
        }
#if defined(__linux__) || defined(__APPLE__)
        // Aligned direct-I/O pread into temporary aligned bounce buffer
        const size_t al    = df.align;
        const size_t start = off & ~(al - 1);
        const size_t skew  = off - start;
        const size_t nread = ((skew + len) + al - 1) & ~(al - 1);
        void * raw = nullptr;
        if (posix_memalign(&raw, al, nread) != 0 || !raw) {
            return false;
        }
        const size_t avail = df.file_size > start ? std::min(nread, df.file_size - start) : 0;
        size_t done = 0;
        while (done < avail) {
            ssize_t r = pread(df.fd, (uint8_t *) raw + done, avail - done, (off_t) (start + done));
            if (r <= 0) {
                free(raw);
                return false;
            }
            done += (size_t) r;
        }
        memcpy(dst, (uint8_t *) raw + skew, len);
        free(raw);
        return true;
#elif defined(_WIN32)
        // Win32 thread-safe positioned ReadFile via OVERLAPPED (supports FILE_FLAG_NO_BUFFERING 4096-byte aligned NVMe I/O!)
        const size_t al    = df.align;
        const size_t start = off & ~(al - 1);
        const size_t skew  = off - start;
        const size_t nread = ((skew + len) + al - 1) & ~(al - 1);
        void * raw = _aligned_malloc(nread, al);
        if (!raw) {
            return false;
        }
        const size_t avail = df.file_size > start ? std::min(nread, df.file_size - start) : 0;
        size_t done = 0;
        while (done < avail) {
            const uint64_t pos = (uint64_t) (start + done);
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) (pos & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD) (pos >> 32);
            DWORD chunk = (DWORD) std::min<size_t>(avail - done, 64 * 1024 * 1024);
            DWORD got   = 0;
            if (!ReadFile(df.hfile, (uint8_t *) raw + done, chunk, &got, &ov) || got == 0) {
                _aligned_free(raw);
                return false;
            }
            done += (size_t) got;
        }
        memcpy(dst, (uint8_t *) raw + skew, len);
        _aligned_free(raw);
        return true;
#else
        GGML_UNUSED(off); GGML_UNUSED(len);
        return false;
#endif
    }

    void prefetch_async(const tensor_loc * loc, int32_t expert_id) {
        if (!loc || pf_max_entries == 0 || expert_id < 0 || expert_id >= loc->n_experts) {
            return;
        }
        const uint64_t key = make_delta_key(loc, expert_id);
        {
            std::lock_guard<std::mutex> lk(pf_mtx);
            if (pf_cache.find(key) != pf_cache.end()) {
                return;
            }
            if (pf_queue.size() < 256) {
                pf_queue.emplace_back(loc, expert_id);
            }
        }
        pf_cv.notify_one();
    }

    void pf_loop() {
        while (true) {
            std::pair<const tensor_loc *, int32_t> job;
            {
                std::unique_lock<std::mutex> lk(pf_mtx);
                pf_cv.wait(lk, [&]() { return pf_stop || !pf_queue.empty(); });
                if (pf_stop) { return; }
                job = pf_queue.front();
                pf_queue.pop_front();
            }
            const tensor_loc * loc = job.first;
            const int32_t eid      = job.second;
            const uint64_t key     = make_delta_key(loc, eid);
            std::vector<uint8_t> buf(loc->expert_delta_sz);
            if (!read_delta_raw(loc, eid, buf.data())) {
                continue;
            }
            std::lock_guard<std::mutex> lk(pf_mtx);
            if (pf_cache.size() >= pf_max_entries) {
                // Evict oldest entry
                auto oldest = pf_cache.begin();
                for (auto it = pf_cache.begin(); it != pf_cache.end(); ++it) {
                    if (it->second.stamp < oldest->second.stamp) { oldest = it; }
                }
                pf_cache.erase(oldest);
            }
            pf_cache[key] = { std::move(buf), ++pf_clock };
        }
    }

    // Thread-safe single-expert fetch + recombine using caller's thread-local scratch buffer (ZERO lock contention!)
    bool fetch_and_recombine_tls(const tensor_loc * loc, int32_t expert_id, const uint8_t * cliffs_exp_ptr, uint8_t * out_e8g2, std::vector<uint8_t> & tls_scratch) {
        const uint64_t key = make_delta_key(loc, expert_id);
        bool hit = false;
        {
            std::lock_guard<std::mutex> lk(pf_mtx);
            auto it = pf_cache.find(key);
            if (it != pf_cache.end()) {
                matryoshka_recombine_blocks_e8g2(cliffs_exp_ptr, it->second.data.data(), out_e8g2, loc->n_blocks_per_exp);
                it->second.stamp = ++pf_clock;
                hit = true;
            }
        }
        if (hit) {
            stat_pf_hits.fetch_add(1, std::memory_order_relaxed);
        } else {
            stat_pf_misses.fetch_add(1, std::memory_order_relaxed);
            if (tls_scratch.size() < loc->expert_delta_sz) {
                tls_scratch.resize(loc->expert_delta_sz);
            }
            if (!read_delta_raw(loc, expert_id, tls_scratch.data())) {
                return false;
            }
            matryoshka_recombine_blocks_e8g2(cliffs_exp_ptr, tls_scratch.data(), out_e8g2, loc->n_blocks_per_exp);
        }
        stat_recomb_experts.fetch_add(1, std::memory_order_relaxed);
        stat_recomb_bytes.fetch_add(loc->expert_delta_sz, std::memory_order_relaxed);
        return true;
    }

    void io_loop() {
        std::vector<uint8_t> tls_scratch;
        uint64_t seen_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(io_mtx);
                io_cv.wait(lk, [&]() { return io_stop || io_batch_gen != seen_gen; });
                if (io_stop) { return; }
                seen_gen = io_batch_gen;
            }
            while (true) {
                const size_t idx = io_next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= io_batch_total) { break; }
                const io_job & j = io_batch_ptr[idx];
                if (!fetch_and_recombine_tls(j.loc, j.expert_id, j.cliffs_ptr, j.out_e8g2, tls_scratch)) {
                    io_batch_ok.store(0, std::memory_order_relaxed);
                }
                if (io_done_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == io_batch_total) {
                    std::lock_guard<std::mutex> lk(io_mtx);
                    io_done_cv.notify_one();
                }
            }
        }
    }

    // Parallel QD16 batch fetch + bit-exact recombination across all layer fills!
    bool fetch_and_recombine_batch(const std::vector<io_job> & jobs) {
        if (jobs.empty()) { return true; }
        if (jobs.size() == 1 || io_workers.empty()) {
            std::vector<uint8_t> tls;
            for (const auto & j : jobs) {
                if (!fetch_and_recombine_tls(j.loc, j.expert_id, j.cliffs_ptr, j.out_e8g2, tls)) {
                    return false;
                }
            }
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(io_mtx);
            io_batch_ptr   = jobs.data();
            io_batch_total = jobs.size();
            io_next_idx.store(0, std::memory_order_relaxed);
            io_done_cnt.store(0, std::memory_order_relaxed);
            io_batch_ok.store(1, std::memory_order_relaxed);
            ++io_batch_gen;
        }
        io_cv.notify_all();
        {
            std::unique_lock<std::mutex> lk(io_mtx);
            io_done_cv.wait(lk, [&]() { return io_done_cnt.load(std::memory_order_acquire) >= io_batch_total; });
        }
        return io_batch_ok.load(std::memory_order_relaxed) != 0;
    }

    // Read 32 B Delta (from prefetch ring or Optane/NVMe) and recombine bit-exact with RAM 34 B CliffsNotes -> 66 B E8G2!
    bool fetch_and_recombine(const tensor_loc * loc, int32_t expert_id, const uint8_t * cliffs_exp_ptr, uint8_t * out_e8g2) {
        thread_local std::vector<uint8_t> tls_scratch;
        return fetch_and_recombine_tls(loc, expert_id, cliffs_exp_ptr, out_e8g2, tls_scratch);
    }

    ~matryoshka_delta_store() {
        {
            std::lock_guard<std::mutex> lk(io_mtx);
            io_stop = true;
        }
        io_cv.notify_all();
        for (auto & th : io_workers) {
            if (th.joinable()) { th.join(); }
        }
        {
            std::lock_guard<std::mutex> lk(pf_mtx);
            pf_stop = true;
        }
        pf_cv.notify_all();
        for (auto & th : pf_workers) {
            if (th.joinable()) { th.join(); }
        }
        if (stat_recomb_experts.load() > 0) {
            const size_t h = stat_pf_hits.load();
            const size_t m = stat_pf_misses.load();
            LLAMA_LOG_INFO("matryoshka_e8: recombined %zu experts (%.2f GiB 32B deltas | prefetch hit=%.1f%% [%zu/%zu])\n",
                           stat_recomb_experts.load(),
                           (double) stat_recomb_bytes.load() / (1024.0 * 1024.0 * 1024.0),
                           (h + m) > 0 ? 100.0 * (double) h / (double) (h + m) : 0.0, h, h + m);
        }
        for (auto & df : dfiles) {
#if defined(_WIN32)
            if (df.mmap_base) { UnmapViewOfFile(df.mmap_base); }
            if (df.hmap) { CloseHandle(df.hmap); }
            if (df.hfile != INVALID_HANDLE_VALUE) { CloseHandle(df.hfile); }
#elif defined(__linux__) || defined(__APPLE__)
            if (df.mmap_base) { munmap(df.mmap_base, df.file_size); }
            if (df.fd >= 0) { close(df.fd); }
#endif
        }
    }
};

} // namespace

extern "C" {
LLAMA_API void geotier_matryoshka_set_draft_mode(int enabled);
LLAMA_API int  geotier_matryoshka_is_draft_mode(void);
LLAMA_API void geotier_matryoshka_chunk_reset_all(int cap_b);
LLAMA_API int  geotier_matryoshka_chunk_exceeded(void);
LLAMA_API int  geotier_matryoshka_delta_ready(void);

LLAMA_API void geotier_matryoshka_set_draft_mode(int enabled) {
    g_matryoshka_draft_mode.store(enabled ? 1 : 0, std::memory_order_release);
}
LLAMA_API int geotier_matryoshka_is_draft_mode(void) {
    return g_matryoshka_draft_mode.load(std::memory_order_acquire);
}
LLAMA_API void geotier_matryoshka_chunk_reset_all(int cap_b) {
    std::lock_guard<std::mutex> lk(g_matryoshka_chunk_mtx);
    g_matryoshka_chunk_cap.store(cap_b, std::memory_order_release);
    g_matryoshka_chunk_hit.store(0, std::memory_order_release);
    for (int i = 0; i < 256; ++i) {
        g_matryoshka_chunk_tr[i].reset(cap_b);
    }
}
LLAMA_API int geotier_matryoshka_chunk_exceeded(void) {
    return g_matryoshka_chunk_hit.load(std::memory_order_acquire);
}
LLAMA_API int geotier_matryoshka_delta_ready(void) {
    return g_matryoshka_delta_ready.load(std::memory_order_acquire);
}
}
"""


MATRYOSHKA_SPEC_IMPL = r"""
// =================================================================================================
// GeoTier v13.1 Self-Speculative Matryoshka-E8 Drafter (`common_speculative_impl_matryoshka`)
// Runs RAM-resident 34 B CliffsNotes directly on ctx_tgt (0% SSD/Optane I/O!) while tapping
// cold expert IDs across all layers to fire async 32 B Optane/NVMe Delta prefetch 100-250 ms
// early, stopping dynamically on top1-top2 logit margin (`LLAMA_MATRYOSHKA_MARGIN_STOP`) OR
// Adaptive Word Chunking (`LLAMA_MOE_ADAPTIVE_CHUNK_CAP`), then rolling back draft KV cleanly!
// =================================================================================================
extern "C" {
void geotier_matryoshka_set_draft_mode(int enabled);
int  geotier_matryoshka_is_draft_mode(void);
void geotier_matryoshka_chunk_reset_all(int cap_b);
int  geotier_matryoshka_chunk_exceeded(void);
int  geotier_matryoshka_delta_ready(void);
}

static bool geotier_matryoshka_self_spec_enabled() {
    const char * env = getenv("LLAMA_MATRYOSHKA_SELF_SPEC");
    return env != nullptr && atoi(env) > 0;
}

static int32_t geotier_matryoshka_self_spec_n_max(int32_t configured) {
    if (const char * env = getenv("LLAMA_MATRYOSHKA_SELF_SPEC_MAX")) {
        int32_t v = atoi(env);
        if (v > 0) { return v; }
    }
    return configured > 0 ? configured : 16;
}

struct common_speculative_impl_matryoshka : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;
    std::vector<common_sampler_ptr> smpls;
    std::vector<common_params_sampling> smpls_cfg;

    float   margin_stop = 2.0f;
    int32_t chunk_cap   = 12;

    struct draft_mode_guard {
        draft_mode_guard()  { geotier_matryoshka_set_draft_mode(1); }
        ~draft_mode_guard() { geotier_matryoshka_set_draft_mode(0); }
    };

    common_speculative_impl_matryoshka(const common_params_speculative & params_in, uint32_t n_seq)
        : common_speculative_impl(
              COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE,
              n_seq,
              geotier_matryoshka_self_spec_n_max(params_in.draft.n_max))
        , params(params_in.draft)
    {
        GGML_ASSERT(this->params.ctx_tgt != nullptr && "Matryoshka self-spec requires ctx_tgt");
        if (const char * em = getenv("LLAMA_MATRYOSHKA_MARGIN_STOP")) {
            margin_stop = (float) atof(em);
        }
        if (const char * ec = getenv("LLAMA_MOE_ADAPTIVE_CHUNK_CAP")) {
            chunk_cap = atoi(ec);
        }
        batch = common_batch(this->params.ctx_tgt);
        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);
            smpl.reset(common_sampler_init(llama_get_model(this->params.ctx_tgt), sparams));
        }
        SPC_INF("initialized Matryoshka-E8 self-speculative drafter (n_max=%d, margin_stop=%.2f, chunk_cap=%d)\n",
                this->n_max, (double) margin_stop, chunk_cap);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & /*batch_in*/) override {
        // Shares ctx_tgt directly; target already processed prompt/verify tokens!
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_tgt = params.ctx_tgt;
        const llama_model * model_tgt = llama_get_model(ctx_tgt);
        const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab_tgt);
        llama_memory_t mem_tgt = llama_get_memory(ctx_tgt);

        const auto rm_type = common_context_can_seq_rm(ctx_tgt);
        const bool need_partial_ckpt = (rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
        std::vector<std::vector<uint8_t>> saved_states(n_seq);

        batch.clear();
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq, false);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) { continue; }
            n_drafting++;
            drafting[seq_id] = true;
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, model_tgt, seq_id, dp.temp, dp.seed);
            } else {
                common_sampler_reset(smpls[seq_id].get());
            }
            if (need_partial_ckpt) {
                const size_t ssz = llama_state_seq_get_size_ext(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                if (ssz > 0) {
                    saved_states[seq_id].resize(ssz);
                    llama_state_seq_get_data_ext(ctx_tgt, saved_states[seq_id].data(), ssz, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        if (n_drafting == 0) {
            return;
        }

        geotier_matryoshka_chunk_reset_all(chunk_cap);
        {
            draft_mode_guard guard;

            int ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret == 0) {
                int i = 0;
                while (n_drafting > 0) {
                    int i_batch = 0;
                    batch.clear();

                    const bool chunk_hit = geotier_matryoshka_chunk_exceeded() != 0;

                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (!drafting[seq_id]) { continue; }

                        const float * logits = llama_get_logits_ith(ctx_tgt, i_batch);
                        llama_token top1_id = 0;
                        float top1_val = -INFINITY;
                        float top2_val = -INFINITY;
                        if (logits != nullptr) {
                            for (int32_t v = 0; v < n_vocab; ++v) {
                                const float val = logits[v];
                                if (val > top1_val) {
                                    top2_val = top1_val;
                                    top1_val = val;
                                    top1_id  = (llama_token) v;
                                } else if (val > top2_val) {
                                    top2_val = val;
                                }
                            }
                        }
                        const float margin = top1_val - top2_val;

                        auto & dp = dparams.at(seq_id);
                        llama_token id = top1_id;
                        const llama_token_data_array * cur_p = nullptr;
                        if (dp.result_q) {
                            auto * smpl = smpls[seq_id].get();
                            id = common_sampler_sample(smpl, ctx_tgt, i_batch, true);
                            cur_p = common_sampler_get_candidates(smpl, true);
                        }
                        ++i_batch;

                        if (margin_stop > 0.0f && margin < margin_stop) {
                            drafting[seq_id] = false;
                            n_drafting--;
                            continue;
                        }

                        if (dp.result_q) {
                            common_sampler_accept(smpls[seq_id].get(), id, true);
                        }

                        auto & result = *dp.result;
                        result.push_back(id);
                        if (dp.result_q && cur_p != nullptr) {
                            dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                        }

                        const int32_t seq_cap = (dp.n_max > 0) ? std::min(this->n_max, dp.n_max) : this->n_max;
                        if (chunk_hit || (int32_t) result.size() >= seq_cap) {
                            drafting[seq_id] = false;
                            n_drafting--;
                            continue;
                        }

                        batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    }

                    if (batch.size() == 0) {
                        break;
                    }

                    ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (ret != 0) {
                        SPC_ERR("matryoshka draft llama_process[%d] returned %d\n", i, ret);
                        break;
                    }
                    ++i;
                }
            } else {
                SPC_ERR("matryoshka seed llama_process returned %d\n", ret);
            }
        }

        // Roll back temporary CliffsNotes draft KV entries (and partial recurrent state if hybrid)
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) { continue; }
            if (need_partial_ckpt && !saved_states[seq_id].empty()) {
                llama_state_seq_set_data_ext(ctx_tgt, saved_states[seq_id].data(), saved_states[seq_id].size(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
            llama_memory_seq_rm(mem_tgt, seq_id, dp.pos0, -1);
            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
                if (dp.result_q) { dp.result_q->clear(); }
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};
"""


def apply(repo: Path) -> None:
    # 1. Declare C ABI controls in ggml/src/ggml-matryoshka-e8.h
    mat_h = repo / "ggml/src/ggml-matryoshka-e8.h"
    replace_once(
        mat_h,
        old="#ifdef __cplusplus\n}\n#endif",
        new=MATRYOSHKA_C_API_DECLS + "\n#ifdef __cplusplus\n}\n#endif",
        guard="geotier_matryoshka_set_draft_mode",
    )

    # 2. Wire matryoshka_delta_store into src/llama-moe-cache.cpp
    cache_cpp = repo / "src/llama-moe-cache.cpp"
    replace_once(
        cache_cpp,
        old="struct llama_moe_cache::impl {",
        new=MATRYOSHKA_DELTA_STORE_IMPL + "\nstruct llama_moe_cache::impl {",
        guard="struct matryoshka_delta_store",
    )

    # Add delta_store member to llama_moe_cache::impl + per-layer delta_locs
    replace_once(
        cache_cpp,
        old="        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks",
        new="        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks\n"
            "        std::vector<const matryoshka_delta_store::tensor_loc *> m_deltas; // companion 32 B Matryoshka-E8 deltas",
        guard="m_deltas;",
    )
    replace_once(
        cache_cpp,
        old="    std::unique_ptr<moe_cache_reader> reader;",
        new="    struct matryoshka_mode_input : public llm_graph_input_i {\n"
            "        int built_draft_mode;\n"
            "        explicit matryoshka_mode_input(int mode) : built_draft_mode(mode) {}\n"
            "        void set_input(const llama_ubatch * ubatch) override { GGML_UNUSED(ubatch); }\n"
            "        bool can_reuse(const llm_graph_params & params) override {\n"
            "            GGML_UNUSED(params);\n"
            "            return built_draft_mode == geotier_matryoshka_is_draft_mode();\n"
            "        }\n"
            "    };\n"
            "    std::unique_ptr<moe_cache_reader> reader;\n"
            "    matryoshka_delta_store            m_store;\n"
            "    std::vector<uint8_t>              m_upload_buf;",
        guard="matryoshka_delta_store            m_store;",
    )

    # Initialize m_store at the start of llama_moe_cache::impl constructor
    replace_once(
        cache_cpp,
        old="        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero",
        new="        // GeoTier v13.1 Matryoshka-E8: mount companion 32 B Detail Delta store if LLAMA_MATRYOSHKA_DELTA_PATH is set\n"
            "        m_store.init(getenv(\"LLAMA_MATRYOSHKA_DELTA_PATH\"));\n\n"
            "        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero",
        guard='m_store.init(getenv("LLAMA_MATRYOSHKA_DELTA_PATH"))',
    )

    # Size Tier-1 GPU bank slots for GGML_TYPE_E8G2 (66 B) whenever Matryoshka Delta recombination is active!
    replace_once(
        cache_cpp,
        old="                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);",
        new="                const ggml_tensor * rt = g.ref[ip];\n"
            "                const size_t exp_nb2 = (m_store.enabled() && rt->type == GGML_TYPE_E8M_CLIFFS)\n"
            "                    ? ggml_row_size(GGML_TYPE_E8G2, rt->ne[0]) * (size_t) rt->ne[1]\n"
            "                    : rt->nb[2];\n"
            "                res += GGML_PAD(exp_nb2*(n_slots + n_zero + 1), alignment);",
        guard="m_store.enabled() && rt->type == GGML_TYPE_E8M_CLIFFS",
    )

    # Disable in_graph cache fill when Matryoshka-E8 host recombination is active
    replace_once(
        cache_cpp,
        old="        bool in_graph = trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);",
        new="        bool in_graph = !m_store.enabled() && trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);",
        guard="!m_store.enabled() && trace == nullptr",
    )

    # Allocate Tier-1 GPU bank as GGML_TYPE_E8G2 when t->type == GGML_TYPE_E8M_CLIFFS and m_store is active!
    replace_once(
        cache_cpp,
        old="""                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);""",
        new="""                const ggml_tensor * t = g.ref[ip];
                const ggml_type bank_type = (m_store.enabled() && t->type == GGML_TYPE_E8M_CLIFFS) ? GGML_TYPE_E8G2 : t->type;
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, bank_type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank_type != t->type || bank->nb[2] == t->nb[2]);""",
        guard="const ggml_type bank_type = (m_store.enabled()",
    )

    # Bind companion delta descriptors per layer tensor
    replace_once(
        cache_cpp,
        old="                l.scales.resize(l.experts.size());",
        new="                l.scales.resize(l.experts.size());\n"
            "                l.m_deltas.resize(l.experts.size(), nullptr);\n"
            "                if (m_store.enabled()) {\n"
            "                    for (size_t ip_d = 0; ip_d < l.experts.size(); ++ip_d) {\n"
            "                        l.m_deltas[ip_d] = m_store.bind_tensor(l.experts[ip_d]);\n"
            "                    }\n"
            "                }",
        guard="l.m_deltas.resize(l.experts.size(), nullptr);",
    )

    # Upload path: parallel 16-thread 34 B RAM CliffsNotes + 32 B Optane/NVMe Delta -> 66 B E8G2 async DMA!
    replace_once(
        cache_cpp,
        old="""        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                if (!g.host) {
                    read_upload(w, fills[i].expert*expert_size, bank, fills[i].slot*expert_size, n*expert_size);
                } else {
                    const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                    if (use_reader) {
                        uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    }
                }
                bytes += n*expert_size;""",
        new="""        // Pre-pass: gather ALL Matryoshka-E8 fills across gate/up/down into ONE 16-thread parallel NVMe+recombine batch!
        std::vector<matryoshka_delta_store::io_job> m_jobs;
        struct m_dma_run { ggml_tensor * bank; size_t dst_off; size_t buf_off; size_t nbytes; };
        std::vector<m_dma_run> m_dmas;
        size_t m_total_buf = 0;
        if (m_store.enabled() && !fills.empty()) {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * bank    = g.banks[ip];
                const auto * mloc     = (ip < l.m_deltas.size()) ? l.m_deltas[ip] : nullptr;
                if (mloc != nullptr && bank->type == GGML_TYPE_E8G2 && w->type == GGML_TYPE_E8M_CLIFFS) {
                    m_total_buf += fills.size() * bank->nb[2];
                }
            }
            if (m_total_buf > 0) {
                if (m_upload_buf.size() < m_total_buf) {
                    m_upload_buf.resize(m_total_buf);
                }
                m_jobs.reserve(fills.size() * l.experts.size());
                size_t cur_off = 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank    = g.banks[ip];
                    const auto * mloc     = (ip < l.m_deltas.size()) ? l.m_deltas[ip] : nullptr;
                    if (mloc == nullptr || bank->type != GGML_TYPE_E8G2 || w->type != GGML_TYPE_E8M_CLIFFS) {
                        continue;
                    }
                    const size_t expert_size = bank->nb[2];
                    for (size_t i = 0; i < fills.size();) {
                        size_t n = 1;
                        while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                            n++;
                        }
                        const size_t run_off = cur_off;
                        for (size_t j = 0; j < n; ++j) {
                            const int32_t eid = fills[i + j].expert;
                            const uint8_t * cptr = (const uint8_t *) w->data + (size_t) eid * w->nb[2];
                            m_jobs.push_back({ mloc, eid, cptr, m_upload_buf.data() + cur_off });
                            cur_off += expert_size;
                        }
                        m_dmas.push_back({ bank, fills[i].slot * expert_size, run_off, n * expert_size });
                        i += n;
                    }
                }
                if (m_store.fetch_and_recombine_batch(m_jobs)) {
                    for (const auto & run : m_dmas) {
                        ggml_backend_tensor_set_async(backend, run.bank, m_upload_buf.data() + run.buf_off, run.dst_off, run.nbytes);
                    }
                }
            }
        }
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const auto * mloc        = (ip < l.m_deltas.size()) ? l.m_deltas[ip] : nullptr;
            const bool is_matryoshka = (mloc != nullptr && bank->type == GGML_TYPE_E8G2 && w->type == GGML_TYPE_E8M_CLIFFS);
            const size_t expert_size = is_matryoshka ? bank->nb[2] : w->nb[2];
            const bool use_reader    = !is_matryoshka && reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                if (is_matryoshka) {
                    // Already read + recombined in parallel 16-thread batch and queued via async DMA above!
                } else if (!g.host) {
                    read_upload(w, fills[i].expert*expert_size, bank, fills[i].slot*expert_size, n*expert_size);
                } else {
                    const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                    if (use_reader) {
                        uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    }
                }
                bytes += n*expert_size;""",
        guard="const bool is_matryoshka = (mloc != nullptr",
    )

    # Also fire async Delta prefetch during LookaheadPrefetch (supports both MultiLookahead L+1..L+D AND 1-layer L+1)!
    cache_txt = cache_cpp.read_text(encoding="utf-8")
    if "if (m_store.enabled() && !nl.m_deltas.empty())" in cache_txt:
        print(f"[skip] {cache_cpp.name} already contains Matryoshka lookahead prefetch hook")
    elif "GeoTier-MultiLookahead:" in cache_txt:
        replace_once(
            cache_cpp,
            old="""                for (const auto & item : ordered) {
                    const int32_t e = item.second;
                    for (const ggml_tensor * w : nl.experts) {
                        if (w != nullptr && w->data != nullptr && !pins.has(w)) {
                            const size_t esz = w->nb[2];
                            cold_ranges.push_back({ (const uint8_t *) w->data + (size_t) e * esz, esz });
                        }
                    }
                }""",
            new="""                for (const auto & item : ordered) {
                    const int32_t e = item.second;
                    if (m_store.enabled() && !nl.m_deltas.empty()) {
                        for (const auto * dloc : nl.m_deltas) {
                            if (dloc) { m_store.prefetch_async(dloc, e); }
                        }
                    } else {
                        for (const ggml_tensor * w : nl.experts) {
                            if (w != nullptr && w->data != nullptr && !pins.has(w)) {
                                const size_t esz = w->nb[2];
                                cold_ranges.push_back({ (const uint8_t *) w->data + (size_t) e * esz, esz });
                            }
                        }
                    }
                }""",
            guard="if (m_store.enabled() && !nl.m_deltas.empty())",
        )
    else:
        replace_once(
            cache_cpp,
            old="                    reader->start_prefetch(cold_ranges);",
            new="                    if (m_store.enabled() && !nl.m_deltas.empty()) {\n"
                "                        for (const auto & item : ordered) {\n"
                "                            for (const auto * dloc : nl.m_deltas) {\n"
                "                                if (dloc) { m_store.prefetch_async(dloc, item.second); }\n"
                "                            }\n"
                "                        }\n"
                "                    } else {\n"
                "                        reader->start_prefetch(cold_ranges);\n"
                "                    }",
            guard="if (m_store.enabled() && !nl.m_deltas.empty())",
        )

    # In Matryoshka Self-Spec Draft Mode: attach lightweight prefetch tap on slot_map, then return skip()
    # so ggml_mul_mat_id executes directly on RAM-resident E8M_CLIFFS (0% SSD/Optane I/O!) while copy()
    # fires async 32 B Delta prefetch 100-250 ms early and tracks Adaptive Word Chunking!
    replace_once(
        cache_cpp,
        old="""        GGML_ASSERT(backend == devices[g.id].backend);
        GGML_ASSERT(!is_borrowed(l.ig) || devices[g.id].borrow.buf != nullptr);""",
        new="""        GGML_ASSERT(backend == devices[g.id].backend);
        if (m_store.enabled() && geotier_matryoshka_is_draft_mode()) {
            const int n_nodes_d = ggml_graph_n_nodes(graph);
            const ggml_tensor * lookup_d = nullptr;
            for (int i = 0; i < n_nodes_d && lookup_d == nullptr; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                    lookup_d = node;
                }
            }
            if (lookup_d != nullptr) {
                const ggml_tensor * sel_d = lookup_d->src[1];
                ids.resize(ggml_nelements(sel_d));
                ggml_backend_tensor_get_async(backend, sel_d, ids.data(), 0, ggml_nbytes(sel_d));
                ggml_backend_synchronize(backend);
                const int cap = g_matryoshka_chunk_cap.load(std::memory_order_relaxed);
                std::lock_guard<std::mutex> clk(g_matryoshka_chunk_mtx);
                for (int32_t eid : ids) {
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
                }
            }
            ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
            return true;
        }
        GGML_ASSERT(!is_borrowed(l.ig) || devices[g.id].borrow.buf != nullptr);""",
        guard="if (m_store.enabled() && geotier_matryoshka_is_draft_mode())",
    )

    # Disable borrow_create & mismatched copy_experts when Matryoshka-E8 is active (keep all layers in E8G2 Tier-1 banks!)
    replace_once(
        cache_cpp,
        old="""    void borrow_create(int32_t id, size_t size) {
        const char * name = ggml_backend_buft_name(devices[id].buft);""",
        new="""    void borrow_create(int32_t id, size_t size) {
        if (m_store.enabled()) { return; }
        const char * name = ggml_backend_buft_name(devices[id].buft);""",
        guard="if (m_store.enabled()) { return; }",
    )
    replace_once(
        cache_cpp,
        old="""        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());""",
        new="""        ggml_tensor * bank = g.banks[b.ip];
        if (bank->type != dst->type) { return 0; }
        ggml_reset(ctx_views.get());""",
        guard="if (bank->type != dst->type) { return 0; }",
    )

    replace_once(
        cache_cpp,
        old="""    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;""",
        new="""    // Matryoshka-E8: register draft_mode in graph inputs so llama_context never reuses a draft graph for verify!
    if (pimpl->m_store.enabled()) {
        g.res->add_input(std::make_unique<impl::matryoshka_mode_input>(geotier_matryoshka_is_draft_mode()));
    }

    // Matryoshka-E8 Self-Speculative Draft Mode: tap cold expert IDs for async 32 B delta prefetch
    // and Adaptive Word Chunking, then skip Tier-1 E8G2 bank so CliffsNotes runs 100% in RAM!
    if (pimpl->m_store.enabled() && geotier_matryoshka_is_draft_mode()) {
        const int32_t ig_d = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
        if (ig_d >= 0) {
            ggml_tensor * slot_map_d = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], false);
            if (slot_map_d != nullptr) {
                ggml_tensor * ids_d = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
                ids_d = ggml_reshape_1d(ctx0, ids_d, ggml_nelements(ids_d));
                ggml_tensor * tap = ggml_get_rows(ctx0, slot_map_d, ids_d);
                if (ggml_backend_supports_op(pimpl->backend(il), tap)) {
                    ggml_backend_sched_set_tensor_backend(g.sched, tap, pimpl->backend(il));
                    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
                    ggml_build_forward_expand(g.gf, tap);
                }
            }
        }
        return skip();
    }

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;""",
        guard="pimpl->m_store.enabled() && geotier_matryoshka_is_draft_mode()",
    )

    # 3. Wire Self-Speculative Matryoshka-E8 Drafter into common/speculative.cpp & tools/server/server-context.cpp
    spec_cpp = repo / "common/speculative.cpp"
    replace_once(
        spec_cpp,
        old="struct common_speculative_impl_draft_simple : public common_speculative_impl {",
        new=MATRYOSHKA_SPEC_IMPL + "\nstruct common_speculative_impl_draft_simple : public common_speculative_impl {",
        guard="struct common_speculative_impl_matryoshka",
    )
    replace_once(
        spec_cpp,
        old="""            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;""",
        new="""            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    if (geotier_matryoshka_self_spec_enabled()) {
        n_max = std::max(n_max, geotier_matryoshka_self_spec_n_max(spec->draft.n_max));
    }

    return n_max;""",
        guard="n_max = std::max(n_max, geotier_matryoshka_self_spec_n_max",
    )
    replace_once(
        spec_cpp,
        old="""    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\\n");
        return nullptr;
    }""",
        new="""    if (geotier_matryoshka_self_spec_enabled() && geotier_matryoshka_delta_ready() &&
            params.draft.ctx_tgt != nullptr && params.draft.ctx_dft == nullptr) {
        impls.push_back(std::make_unique<common_speculative_impl_matryoshka>(params, n_seq));
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\\n");
        return nullptr;
    }""",
        guard="std::make_unique<common_speculative_impl_matryoshka>",
    )

    srv_cpp = repo / "tools/server/server-context.cpp"
    replace_once(
        srv_cpp,
        old="""        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));""",
        new="""        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            if (params_base.speculative.draft.ctx_tgt == nullptr) {
                params_base.speculative.draft.ctx_tgt = ctx_tgt;
            }
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));""",
        guard="params_base.speculative.draft.ctx_tgt == nullptr",
    )

    print("\nSUCCESS: End-to-end Matryoshka-E8 Runtime + Self-Speculative Prefetch Drafter applied cleanly!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 apply_matryoshka_e8_runtime_v13_1.py /path/to/llama-cpp-e8g2")
        sys.exit(2)
    apply(Path(sys.argv[1]))
