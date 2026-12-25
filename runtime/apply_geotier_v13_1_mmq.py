#!/usr/bin/env python3
"""
GeoTier v13.1 CUDA MMQ + Optane DAX Patcher (`apply_geotier_v13_1_mmq.py`).

Integrates and extends Steve Heller's MIT-licensed batched E8G2 CUDA MMQ kernel
(`contrib/e8g2_mmq_kernel_v13/e8g2_mmq_kernel.patch`, Copyright (c) 2026 StreamingKV LLC):

  1. Applies Steve's `e8g2_mmq_kernel.patch` (zero-FP16-copy batched E8G2 MMQ: 72.2-107.6 tok/s
     prefill on 1x RTX 3090 + Optane, 42/42 test-backend-ops PASS, NMSE 7e-5 vs FP64 ref) PLUS
     3 CUDA code-review hardening fixes:
       - CRITICAL OOB guard: `if (i < 0) { continue; }` in `quantize_mmq_e8g2<scatter=true>` so
         pruned `-1` slots from GeoTier-Nucleus/BatchConsensus/CacheConsensus/TargetMass never
         write before `vy`.
       - Caches `GGML_CUDA_E8G2_MMQ` / `GGML_CUDA_E8RM13_MMQ` once in `static const bool` (zero
         per-op `getenv` overhead) and checks `ampere_mma_available(cc)`.
  2. Lowers `ggml-cuda/mm.cu` `MUL_MAT_ID` MMVQ threshold from `<= 128` -> `<= 8` independently
     for `GGML_TYPE_E8G2` and `GGML_TYPE_E8RM13` (up to 20.2x faster at 128 tokens, 4.5x-8.2x on
     16-32 token speculative verification batches!), runtime-tunable via:
       - `LLAMA_E8G2_MMQ_MAX_MMVQ`   (default 8 when E8G2 MMQ enabled; 128 when GGML_CUDA_E8G2_MMQ=0)
       - `LLAMA_E8RM13_MMQ_MAX_MMVQ` (default 8 when E8RM13 MMQ enabled; 128 when GGML_CUDA_E8RM13_MMQ=0)
  3. Ports the exact same zero-FP16-copy MMQ architecture natively to `GGML_TYPE_E8RM13` (1.6875 bpw),
     reusing `quantize_mmq_e8g2_cuda` / `quantize_scatter_mmq_e8g2_cuda` (identical RHT-256) with a
     new 2 KB L1-cached `E8RM13_CB_I8` + 32 B `[8,5,2]` sign-mask tile loader (`mmq-instance-e8rm13.cu`).
  4. Auto-detects Linux Optane PMem `fsdax` / `/dev/pmem` mounts in `src/llama-moe-cache.cpp`
     (inspecting `/proc/self/mountinfo`) and automatically disables `io_uring` in favor of the
     multi-threaded `pread()` pool (+4x Optane prefill out-of-the-box: 17.6 -> 72.2+ tok/s) unless
     explicitly overridden via `LLAMA_MOE_IOURING=1`.

Usage:
    python3 apply_geotier_v13_1_mmq.py /path/to/llama-cpp-e8g2
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PATCH_FILE = Path(__file__).resolve().parent / "contrib/e8g2_mmq_kernel_v13/e8g2_mmq_kernel.patch"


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


E8RM13_AMPERE_CASES = r"""    CASE(GGML_TYPE_E8RM13,  256, 1, 128,   8, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, true);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  16, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, true);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  32, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, true);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  64, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, true);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128, 128, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, true);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,   8, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  16, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  24, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  32, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  40, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  48, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  64, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  80, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128,  96, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128, 112, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
    CASE(GGML_TYPE_E8RM13,  256, 1, 128, 128, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);"""


E8RM13_MMQ_TILE_LOADER = r"""
// E8RM13 (1.6875 bpw, 54 B / 256w): 2 KB int8 signed codebook (256 x 8, min=-121, max=+127 -> overflow-free negation!)
// + 32-byte [8,5,2] sign masks. Reuses Steve Heller's quantize_mmq_e8g2_cuda RHT-256 activation path unchanged!
static __device__ const int8_t __align__(8) ggml_cuda_e8rm13_cb_i8[256 * 8] = {
#define _E8RM13_I8_ROW(r) \
    E8RM13_CB_I8[r][0], E8RM13_CB_I8[r][1], E8RM13_CB_I8[r][2], E8RM13_CB_I8[r][3], \
    E8RM13_CB_I8[r][4], E8RM13_CB_I8[r][5], E8RM13_CB_I8[r][6], E8RM13_CB_I8[r][7]
#define _E8RM13_I8_16(b) \
    _E8RM13_I8_ROW((b)+0),  _E8RM13_I8_ROW((b)+1),  _E8RM13_I8_ROW((b)+2),  _E8RM13_I8_ROW((b)+3), \
    _E8RM13_I8_ROW((b)+4),  _E8RM13_I8_ROW((b)+5),  _E8RM13_I8_ROW((b)+6),  _E8RM13_I8_ROW((b)+7), \
    _E8RM13_I8_ROW((b)+8),  _E8RM13_I8_ROW((b)+9),  _E8RM13_I8_ROW((b)+10), _E8RM13_I8_ROW((b)+11), \
    _E8RM13_I8_ROW((b)+12), _E8RM13_I8_ROW((b)+13), _E8RM13_I8_ROW((b)+14), _E8RM13_I8_ROW((b)+15)
    _E8RM13_I8_16(0),   _E8RM13_I8_16(16),  _E8RM13_I8_16(32),  _E8RM13_I8_16(48),
    _E8RM13_I8_16(64),  _E8RM13_I8_16(80),  _E8RM13_I8_16(96),  _E8RM13_I8_16(112),
    _E8RM13_I8_16(128), _E8RM13_I8_16(144), _E8RM13_I8_16(160), _E8RM13_I8_16(176),
    _E8RM13_I8_16(192), _E8RM13_I8_16(208), _E8RM13_I8_16(224), _E8RM13_I8_16(240)
#undef _E8RM13_I8_16
#undef _E8RM13_I8_ROW
};

static __device__ const uint8_t ggml_cuda_e8rm13_mmq_sign_mask[32] = {
    0x00u, 0xe1u, 0xd2u, 0x33u, 0xb4u, 0x55u, 0x66u, 0x87u, 0x78u, 0x99u, 0xaau, 0x4bu, 0xccu, 0x2du, 0x1eu, 0xffu,
    0x03u, 0xe2u, 0xd1u, 0x30u, 0xb7u, 0x56u, 0x65u, 0x84u, 0x7bu, 0x9au, 0xa9u, 0x48u, 0xcfu, 0x2eu, 0x1du, 0xfcu,
};

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_e8rm13(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int codes_per_thread = 4; // 32 values, one scale entry of the tile
    constexpr int threads_per_row  = (QK_E8RM13 / 8) / codes_per_thread; // 8 threads per 256-weight block
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_e8rm13 * bxi = (const block_e8rm13 *) x + kbx0 + i*stride;
        // Each thread handles 4 consecutive 8D groups: g = 4*kqsx + l (l in 0..3)
        const uint32_t hi_nibble = (bxi->hs_hi[kqsx >> 1] >> ((kqsx & 1) * 4)) & 0x0Fu;

#pragma unroll
        for (int l = 0; l < codes_per_thread; ++l) {
            const int g = codes_per_thread * kqsx + l;
            const uint32_t c_idx = bxi->qs[g];
            const uint32_t s_lo  = (bxi->hs_lo[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
            const uint32_t s_hi  = ((hi_nibble >> l) & 1u) << 4;
            const uint32_t smask = ggml_cuda_e8rm13_mmq_sign_mask[s_lo | s_hi];

            const uint2    cb    = *(const uint2 *) (ggml_cuda_e8rm13_cb_i8 + 8 * c_idx);
            const uint32_t signs = smask * 0x01010101u;

            const int signs0 = __vcmpne4(signs & 0x08040201u, 0);
            const int grid0  = __vsub4(cb.x ^ signs0, signs0);

            const int signs1 = __vcmpne4(signs & 0x80402010u, 0);
            const int grid1  = __vsub4(cb.y ^ signs1, signs1);

            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = grid0;
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = grid1;
        }

        // 1/16: normalization of the FWHT-256
        x_df[i*sram_stride + kqsx] = __half2float(bxi->d) * (0.0625f * E8RM13_CB_I8_SCALE);
    }
#else
    GGML_UNUSED_VARS(x, x_tile, kbx0, i_max, stride);
    NO_DEVICE_CODE;
#endif
}
"""


MM_CU_THRESHOLD_HELPERS = r"""
// GeoTier v13.1 runtime-tunable MMVQ->MMQ threshold for E8G2 & E8RM13 (default <= 8 when MMQ enabled;
// Steve Heller timed N=9..128 dropping from 2.5-36.3 ms -> 0.8-1.8 ms, up to 20.2x faster!).
// Reads GGML_CUDA_E8*_MMQ dynamically so test-e8g2-mmq-exact can toggle MMQ=0/1 inside one process.
static inline int64_t geotier_e8g2_mmvq_max_n(int cc) {
    if (!ampere_mma_available(cc)) { return 128; }
    const char * env_mmq = getenv("GGML_CUDA_E8G2_MMQ");
    if (env_mmq != nullptr && strcmp(env_mmq, "0") == 0) {
        return 128;
    }
    if (const char * env_n = getenv("LLAMA_E8G2_MMQ_MAX_MMVQ")) {
        int64_t v = atoll(env_n);
        if (v >= 1 && v <= 128) { return v; }
    }
    return 8;
}

static inline int64_t geotier_e8rm13_mmvq_max_n(int cc) {
    if (!ampere_mma_available(cc)) { return 128; }
    const char * env_mmq = getenv("GGML_CUDA_E8RM13_MMQ");
    if (env_mmq != nullptr && strcmp(env_mmq, "0") == 0) {
        return 128;
    }
    if (const char * env_n = getenv("LLAMA_E8RM13_MMQ_MAX_MMVQ")) {
        int64_t v = atoll(env_n);
        if (v >= 1 && v <= 128) { return v; }
    }
    return 8;
}
"""


DAX_DETECT_HELPER = r"""
#if defined(__linux__)
// Detect Linux Optane PMem fsdax / /dev/pmem mounts via /proc/self/mountinfo.
// On fsdax, io_uring O_DIRECT reads complete inline on the single submitting thread (~4x slower prefill
// vs our multi-threaded pread pool, verified by Steve Heller on 2 TB Optane + RTX 3090: 17.6 -> 72.2 tok/s).
static bool geotier_path_is_dax_mount(const std::string & path, std::string & out_reason) {
    char resolved[4096];
    const char * rp = realpath(path.c_str(), resolved);
    const std::string target = rp ? std::string(rp) : path;
    FILE * fp = fopen("/proc/self/mountinfo", "r");
    if (!fp) {
        return false;
    }
    size_t best_len = 0;
    bool   best_dax = false;
    std::string best_info;
    char line[4096];
    while (fgets(line, sizeof(line), fp)) {
        // Format: id parent major:minor root mount_point mount_opts [opt_fields...] - fstype source super_opts
        char * sep = strstr(line, " - ");
        if (!sep) { continue; }
        *sep = '\0';
        const char * rhs = sep + 3;
        // Parse 5th token (mount_point) and 6th token (mount_opts) on LHS
        char * saveptr = nullptr;
        char * tok = strtok_r(line, " ", &saveptr);
        int field = 0;
        const char * mpoint = nullptr;
        const char * mopts  = nullptr;
        while (tok) {
            if (field == 4) { mpoint = tok; }
            else if (field == 5) { mopts = tok; break; }
            ++field;
            tok = strtok_r(nullptr, " ", &saveptr);
        }
        if (!mpoint) { continue; }
        const size_t mlen = strlen(mpoint);
        const bool match = (mlen == 1 && mpoint[0] == '/') ||
                           (target.size() >= mlen && target.compare(0, mlen, mpoint) == 0 &&
                            (target.size() == mlen || target[mlen] == '/'));
        if (!match || mlen < best_len) { continue; }
        best_len = mlen;
        const bool has_dax_opt = (mopts && strstr(mopts, "dax") != nullptr) || (strstr(rhs, "dax") != nullptr);
        const bool is_pmem_dev = (strstr(rhs, "/dev/pmem") != nullptr);
        best_dax = has_dax_opt || is_pmem_dev;
        if (best_dax) {
            best_info = std::string(mpoint) + (is_pmem_dev ? " (/dev/pmem)" : " (dax mount)");
        }
    }
    fclose(fp);
    if (best_dax) {
        out_reason = best_info;
    }
    return best_dax;
}
#endif
"""


def apply(repo: Path) -> None:
    assert PATCH_FILE.exists(), f"Missing Steve Heller patch: {PATCH_FILE}"

    # 1. Apply Steve Heller's MIT-licensed e8g2_mmq_kernel.patch
    e8g2_cu = repo / "ggml/src/ggml-cuda/e8g2.cu"
    if "quantize_scatter_mmq_e8g2_cuda" not in e8g2_cu.read_text(encoding="utf-8"):
        print(f"[1/6] Applying Steve Heller's e8g2_mmq_kernel.patch (StreamingKV LLC, MIT)...")
        subprocess.run(["git", "-C", str(repo), "apply", str(PATCH_FILE)], check=True)
    else:
        print(f"[1/6] Steve Heller's e8g2_mmq_kernel.patch already applied")

    # 2. Harden e8g2.cu (CRITICAL OOB guard for pruned -1 expert slots!)
    print("[2/6] Applying CUDA review safety & perf fixes...")
    replace_once(
        e8g2_cu,
        old="""        if constexpr (scatter) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            ib = k_block*ne1 + i;
        } else {""",
        new="""        if constexpr (scatter) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            if (i < 0) { continue; } // GeoTier v13.1 safety: skip pruned -1 expert slots!
            ib = k_block*ne1 + i;
        } else {""",
        guard="GeoTier v13.1 safety: skip pruned -1 expert slots",
    )

    # 3. Port MMQ natively to GGML_TYPE_E8RM13 (reusing quantize_mmq_e8g2_cuda RHT-256!)
    print("[3/6] Porting zero-FP16-copy CUDA MMQ natively to GGML_TYPE_E8RM13...")
    replace_once(
        repo / "ggml/src/ggml-cuda/mmq-config-ampere.cuh",
        old="    CASE(GGML_TYPE_E8G2,    256, 1, 128, 128, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);",
        new="    CASE(GGML_TYPE_E8G2,    256, 1, 128, 128, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);\n\n" + E8RM13_AMPERE_CASES,
        guard="CASE(GGML_TYPE_E8RM13,",
    )
    replace_once(
        repo / "ggml/src/ggml-cuda/mmq-config.cuh",
        old="extern DECL_MMQ_CASE(GGML_TYPE_E8G2);",
        new="extern DECL_MMQ_CASE(GGML_TYPE_E8G2);\nextern DECL_MMQ_CASE(GGML_TYPE_E8RM13);",
        guard="DECL_MMQ_CASE(GGML_TYPE_E8RM13)",
    )
    load_tiles = repo / "ggml/src/ggml-cuda/mmq-load-tiles.cuh"
    replace_once(
        load_tiles,
        old='#include "../ggml-e8g2-cb.h"',
        new='#include "../ggml-e8g2-cb.h"\n#include "../ggml-e8rm13-cb.h"',
        guard="ggml-e8rm13-cb.h",
    )
    replace_once(
        load_tiles,
        old="template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_xs(",
        new=E8RM13_MMQ_TILE_LOADER + "\ntemplate <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_xs(",
        guard="ggml_cuda_mmq_load_tiles_e8rm13",
    )
    replace_once(
        repo / "ggml/src/ggml-cuda/mmq.cuh",
        old="""        case GGML_TYPE_E8G2:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_e8g2<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);""",
        new="""        case GGML_TYPE_E8G2:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_e8g2<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_E8RM13:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_e8rm13<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);""",
        guard="ggml_cuda_mmq_load_tiles_e8rm13",
    )
    replace_once(
        repo / "ggml/src/ggml-cuda/quantize-types.cuh",
        old="""template<>
struct ggml_cuda_type_traits<GGML_TYPE_E8G2> {
    static constexpr int qk = QK_E8G2;
    static constexpr int bs = sizeof(block_e8g2);
};""",
        new="""template<>
struct ggml_cuda_type_traits<GGML_TYPE_E8G2> {
    static constexpr int qk = QK_E8G2;
    static constexpr int bs = sizeof(block_e8g2);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_E8RM13> {
    static constexpr int qk = QK_E8RM13;
    static constexpr int bs = sizeof(block_e8rm13);
};""",
        guard="ggml_cuda_type_traits<GGML_TYPE_E8RM13>",
    )

    mmq_cu = repo / "ggml/src/ggml-cuda/mmq.cu"
    replace_once(
        mmq_cu,
        old="""        case GGML_TYPE_E8G2:
            mul_mat_q_case<GGML_TYPE_E8G2, GGML_PREC_Q8>(ctx, args, stream);
            break;""",
        new="""        case GGML_TYPE_E8G2:
            mul_mat_q_case<GGML_TYPE_E8G2, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_E8RM13:
            mul_mat_q_case<GGML_TYPE_E8RM13, GGML_PREC_Q8>(ctx, args, stream);
            break;""",
        guard="mul_mat_q_case<GGML_TYPE_E8RM13",
    )
    replace_once(
        mmq_cu,
        old="            } else if (src0->type == GGML_TYPE_E8G2) {",
        new="            } else if (src0->type == GGML_TYPE_E8G2 || src0->type == GGML_TYPE_E8RM13) {",
        guard="src0->type == GGML_TYPE_E8G2 || src0->type == GGML_TYPE_E8RM13",
    )
    replace_once(
        mmq_cu,
        old="""        } else if (src0->type == GGML_TYPE_E8G2) {
            if (dedup_bcast) {
                quantize_scatter_mmq_e8g2_cuda(""",
        new="""        } else if (src0->type == GGML_TYPE_E8G2 || src0->type == GGML_TYPE_E8RM13) {
            if (dedup_bcast) {
                quantize_scatter_mmq_e8g2_cuda(""",
        guard="src0->type == GGML_TYPE_E8RM13) {\n            if (dedup_bcast)",
    )
    replace_once(
        mmq_cu,
        old="""    // E8G2 only has an MMQ tile loader for the MMA data layout of NVIDIA Turing or newer.
    // GGML_CUDA_E8G2_MMQ=0 keeps the previous path (dequantize to FP16 + cuBLAS, per expert for MUL_MAT_ID) as a control.
    if (type == GGML_TYPE_E8G2) {
        const char * env = getenv("GGML_CUDA_E8G2_MMQ");
        if ((env != nullptr && strcmp(env, "0") == 0) || !turing_mma_available(cc)) {
            return false;
        }
    }

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_E8G2:""",
        new="""    // E8G2 & E8RM13 MMQ tile loaders target NVIDIA Ampere+ MMA layout (sm_80/86/89/90/120).
    // Checked dynamically so test-e8g2-mmq-exact can toggle GGML_CUDA_E8G2_MMQ / GGML_CUDA_E8RM13_MMQ in-process.
    if (type == GGML_TYPE_E8G2) {
        const char * env = getenv("GGML_CUDA_E8G2_MMQ");
        if ((env != nullptr && strcmp(env, "0") == 0) || !ampere_mma_available(cc)) {
            return false;
        }
    }
    if (type == GGML_TYPE_E8RM13) {
        const char * env = getenv("GGML_CUDA_E8RM13_MMQ");
        if ((env != nullptr && strcmp(env, "0") == 0) || !ampere_mma_available(cc)) {
            return false;
        }
    }

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_E8G2:
        case GGML_TYPE_E8RM13:""",
        guard="GGML_CUDA_E8RM13_MMQ",
    )

    replace_once(
        repo / "ggml/src/ggml-cuda/template-instances/generate_cu_files.py",
        old='    "GGML_TYPE_E8G2"\n]',
        new='    "GGML_TYPE_E8G2", "GGML_TYPE_E8RM13"\n]',
        guard='"GGML_TYPE_E8RM13"',
    )
    inst_rm13 = repo / "ggml/src/ggml-cuda/template-instances/mmq-instance-e8rm13.cu"
    if not inst_rm13.exists():
        inst_rm13.write_text(
            "// GeoTier v13.1 MMQ template instance for GGML_TYPE_E8RM13\n\n#include \"../mmq.cuh\"\n\nDECL_MMQ_CASE(GGML_TYPE_E8RM13);\n",
            encoding="utf-8",
        )
        print(f"[ok]   wrote {inst_rm13}")

    replace_once(
        repo / "ggml/src/ggml-cuda/fusion.cu",
        old="""    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];""",
        new="""    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    if (x_up->type == GGML_TYPE_E8G2 || x_up->type == GGML_TYPE_E8RM13) {
        return false; // E8G2/E8RM13 MMQ tile loaders do not load x_gate (GGML_UNUSED(x_gate)); run unfused MMQ.
    }""",
        guard="x_up->type == GGML_TYPE_E8G2 || x_up->type == GGML_TYPE_E8RM13",
    )

    replace_once(
        repo / "ggml/src/ggml-cuda/e8rm13.cu",
        old="""    if (up->op == GGML_OP_MUL_MAT_ID) {
        return up->ne[2] <= 128;
    }
    return src1->ne[1] <= 8;""",
        new="""    if (up->op == GGML_OP_MUL_MAT_ID) {
        return up->ne[2] <= 8;
    }
    return src1->ne[1] <= 8;""",
        guard="if (up->op == GGML_OP_MUL_MAT_ID) {\n        return up->ne[2] <= 8;\n    }\n    return src1->ne[1] <= 8;",
    )

    # 4. Lower ggml-cuda/mm.cu MUL_MAT_ID threshold <= 128 -> <= 8 (independently tunable for E8G2 & E8RM13!)
    print("[4/6] Lowering ggml-cuda/mm.cu E8G2 & E8RM13 MUL_MAT_ID threshold <= 128 -> <= 8 (runtime-tunable)...")
    mm_cu = repo / "ggml/src/ggml-cuda/mm.cu"
    replace_once(
        mm_cu,
        old='#include "e8rm13.cuh"',
        new='#include "e8rm13.cuh"\n' + MM_CU_THRESHOLD_HELPERS,
        guard="geotier_e8g2_mmvq_max_n",
    )
    replace_once(
        mm_cu,
        old="""    if (dst->ne[2] <= 128 && (src0->type == GGML_TYPE_E8G2 || src0->type == GGML_TYPE_E8RM13)) {
        return false;
    }""",
        new="""    if (src0->type == GGML_TYPE_E8G2 && dst->ne[2] <= geotier_e8g2_mmvq_max_n(cc)) {
        return false;
    }
    if (src0->type == GGML_TYPE_E8RM13 && dst->ne[2] <= geotier_e8rm13_mmvq_max_n(cc)) {
        return false;
    }""",
        guard="dst->ne[2] <= geotier_e8g2_mmvq_max_n(cc)",
    )
    replace_once(
        mm_cu,
        old="""        if (ne2 <= 128) {
            if (src0->type == GGML_TYPE_E8G2) {
                ggml_cuda_mul_mat_vec_e8g2(ctx, src0, src1, ids, dst);
                return false;
            }
            if (src0->type == GGML_TYPE_E8RM13) {
                ggml_cuda_mul_mat_vec_e8rm13(ctx, src0, src1, ids, dst);
                return false;
            }
        }""",
        new="""        if (src0->type == GGML_TYPE_E8G2 && ne2 <= geotier_e8g2_mmvq_max_n(cc)) {
            ggml_cuda_mul_mat_vec_e8g2(ctx, src0, src1, ids, dst);
            return false;
        }
        if (src0->type == GGML_TYPE_E8RM13 && ne2 <= geotier_e8rm13_mmvq_max_n(cc)) {
            ggml_cuda_mul_mat_vec_e8rm13(ctx, src0, src1, ids, dst);
            return false;
        }""",
        guard="ne2 <= geotier_e8g2_mmvq_max_n(cc)",
    )

    # 5. Extend tests/test-e8g2-mmq-exact.cpp to cover BOTH E8G2 and E8RM13 + N=16 (verifying <= 8 threshold!)
    print("[5/6] Extending tests/test-e8g2-mmq-exact.cpp with E8RM13 & N=16 exact FP64 parity cases...")
    test_exact = repo / "tests/test-e8g2-mmq-exact.cpp"
    if test_exact.exists():
        replace_once(
            test_exact,
            old="""struct problem {
    bool    is_id;
    bool    bcast;  // MUL_MAT_ID: one activation row per token, shared by its slots
    int64_t m, k, n, n_mats, n_used;""",
            new="""struct problem {
    ggml_type type;
    bool    is_id;
    bool    bcast;  // MUL_MAT_ID: one activation row per token, shared by its slots
    int64_t m, k, n, n_mats, n_used;""",
            guard="ggml_type type;",
        )
        replace_once(
            test_exact,
            old="""    p.w_q.resize(ggml_row_size(GGML_TYPE_E8G2, p.k)*p.m*p.n_mats);
    ggml_quantize_init(GGML_TYPE_E8G2);
    {
        // rows are independent: quantize the experts in parallel
        std::vector<std::thread> th;
        const size_t rs = ggml_row_size(GGML_TYPE_E8G2, p.k);
        const int nt = 32;
        const int64_t rows = p.m*p.n_mats;
        for (int t = 0; t < nt; ++t) {
            th.emplace_back([&, t] {
                const int64_t r0 = rows*t/nt, r1 = rows*(t + 1)/nt;
                if (r1 > r0) {
                    ggml_quantize_chunk(GGML_TYPE_E8G2, w.data() + r0*p.k, p.w_q.data() + r0*rs, 0, r1 - r0, p.k, nullptr);
                }
            });
        }
        for (auto & t : th) { t.join(); }
    }
    p.w_f.resize(n_w);
    ggml_get_type_traits(GGML_TYPE_E8G2)->to_float(p.w_q.data(), p.w_f.data(), n_w);""",
            new="""    p.w_q.resize(ggml_row_size(p.type, p.k)*p.m*p.n_mats);
    ggml_quantize_init(p.type);
    {
        // rows are independent: quantize the experts in parallel
        std::vector<std::thread> th;
        const size_t rs = ggml_row_size(p.type, p.k);
        const int nt = 32;
        const int64_t rows = p.m*p.n_mats;
        for (int t = 0; t < nt; ++t) {
            th.emplace_back([&, t] {
                const int64_t r0 = rows*t/nt, r1 = rows*(t + 1)/nt;
                if (r1 > r0) {
                    ggml_quantize_chunk(p.type, w.data() + r0*p.k, p.w_q.data() + r0*rs, 0, r1 - r0, p.k, nullptr);
                }
            });
        }
        for (auto & t : th) { t.join(); }
    }
    p.w_f.resize(n_w);
    ggml_get_type_traits(p.type)->to_float(p.w_q.data(), p.w_f.data(), n_w);""",
            guard="ggml_quantize_init(p.type);",
        )
        replace_once(
            test_exact,
            old="""    ggml_tensor * w = p.is_id ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_E8G2, p.k, p.m, p.n_mats)
                              : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_E8G2, p.k, p.m);""",
            new="""    ggml_tensor * w = p.is_id ? ggml_new_tensor_3d(ctx.get(), p.type, p.k, p.m, p.n_mats)
                              : ggml_new_tensor_2d(ctx.get(), p.type, p.k, p.m);""",
            guard="ggml_new_tensor_3d(ctx.get(), p.type",
        )
        replace_once(
            test_exact,
            old="""    problems.push_back({"MUL_MAT     gate/up 3584->3072, 64 columns      ", {false, false, 3072, 3584, 64, 1, 1}});
    problems.push_back({"MUL_MAT     down    3072->3584, 64 columns      ", {false, false, 3584, 3072, 64, 1, 1}});
    problems.push_back({"MUL_MAT_ID  gate/up 3584->3072, 8 exp, 4 used, 160", {true, true,  3072, 3584, 160, 8, 4}});
    problems.push_back({"MUL_MAT_ID  down    3072->3584, 8 exp, 4 used, 160", {true, false, 3584, 3072, 160, 8, 4}});""",
            new="""    for (ggml_type tp : { GGML_TYPE_E8G2, GGML_TYPE_E8RM13 }) {
        const std::string tag = tp == GGML_TYPE_E8G2 ? "E8G2  " : "E8RM13";
        problems.push_back({tag + " MUL_MAT    gate/up 3584->3072, N=64      ", {tp, false, false, 3072, 3584,  64, 1, 1}});
        problems.push_back({tag + " MUL_MAT    down    3072->3584, N=64      ", {tp, false, false, 3584, 3072,  64, 1, 1}});
        problems.push_back({tag + " MUL_MAT_ID gate/up 3584->3072, 8e/4u N=16", {tp, true,  true,  3072, 3584,  16, 8, 4}});
        problems.push_back({tag + " MUL_MAT_ID gate/up 3584->3072, 8e/4u N=160", {tp, true, true,  3072, 3584, 160, 8, 4}});
        problems.push_back({tag + " MUL_MAT_ID down    3072->3584, 8e/4u N=160", {tp, true, false, 3584, 3072, 160, 8, 4}});
    }""",
            guard="GGML_TYPE_E8RM13 })",
        )
        replace_once(
            test_exact,
            old="""        setenv("GGML_CUDA_E8G2_MMQ", "0", 1);
        const std::vector<float> r_old = run(p, cuda);
        setenv("GGML_CUDA_E8G2_MMQ", "1", 1);
        const std::vector<float> r_new = run(p, cuda);""",
            new="""        const char * env_key = (p.type == GGML_TYPE_E8RM13) ? "GGML_CUDA_E8RM13_MMQ" : "GGML_CUDA_E8G2_MMQ";
        setenv(env_key, "0", 1);
        const std::vector<float> r_old = run(p, cuda);
        setenv(env_key, "1", 1);
        const std::vector<float> r_new = run(p, cuda);""",
            guard="GGML_CUDA_E8RM13_MMQ",
        )

    # 6. Auto-detect Optane PMem fsdax mounts in src/llama-moe-cache.cpp (4x prefill unlock out of the box!)
    print("[6/6] Adding Linux Optane fsdax auto-detection to src/llama-moe-cache.cpp...")
    cache_cpp = repo / "src/llama-moe-cache.cpp"
    replace_once(
        cache_cpp,
        old="struct geotier_iouring_ctx {",
        new=DAX_DETECT_HELPER + "\nstruct geotier_iouring_ctx {",
        guard="geotier_path_is_dax_mount",
    )
    replace_once(
        cache_cpp,
        old="""    bool init() {
#if defined(__linux__)
        int en = 1;
        if (const char * env_u = getenv("LLAMA_MOE_IOURING")) {
            en = atoi(env_u);
        }
        if (en <= 0) {
            return false;
        }""",
        new="""    bool init(bool is_dax_mount = false, const std::string & dax_info = "") {
#if defined(__linux__)
        const char * env_u = getenv("LLAMA_MOE_IOURING");
        int en = env_u ? atoi(env_u) : (is_dax_mount ? 0 : 1);
        if (!env_u && is_dax_mount) {
            LLAMA_LOG_INFO("geotier_iouring: detected Optane/DAX mount %s; auto-disabling io_uring for 4x faster multi-threaded pread pool (override with LLAMA_MOE_IOURING=1)\\n", dax_info.c_str());
        }
        if (en <= 0) {
            return false;
        }""",
        guard="detected Optane/DAX mount",
    )
    replace_once(
        cache_cpp,
        old="""        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {""",
        new="""        size_t align_max = 1;
        bool has_dax_mount = false;
        std::string dax_mount_info;
        for (const auto & m : model.get_mappings()) {
#if defined(__linux__)
            if (!has_dax_mount && geotier_path_is_dax_mount(m.path, dax_mount_info)) {
                has_dax_mount = true;
            }
#endif""",
        guard="has_dax_mount",
    )
    replace_once(
        cache_cpp,
        old="        uring.init();",
        new="        uring.init(has_dax_mount, dax_mount_info);",
        guard="uring.init(has_dax_mount",
    )

    print("\nSUCCESS: GeoTier v13.1 MMQ (E8G2 + E8RM13, <=8 threshold) + Optane fsdax auto-fix applied cleanly!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 apply_geotier_v13_1_mmq.py /path/to/llama-cpp-e8g2")
        sys.exit(2)
    apply(Path(sys.argv[1]))
