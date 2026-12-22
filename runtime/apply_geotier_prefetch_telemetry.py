#!/usr/bin/env python3
"""
Idempotent patcher adding:
  1. Exact batched unique-expert & byte-read telemetry in ggml-cpu.c (LLAMA_MOE_NUCLEUS_STATS=1),
     separating overall calls vs decode/speculative-verify batches (n_tokens <= 16) so we can
     measure exact cross-token expert deduplication under DSpark speculative decoding.
  2. GeoTier Batched Expert Prefetch in ggml-cpu.c (LLAMA_MOE_PREFETCH=1):
     Before iterating over active experts in mul_mat_id, issues page-aligned madvise(MADV_WILLNEED)
     for every unique active expert in the current token batch, turning serialized QD=1 mmap
     page faults into a parallel QD=U NVMe/page-cache read burst overlapped with SIMD compute.
  3. Fixes conversion/qwen.py DFlash/DSpark set_vocab() proxy so DSparkDraftModel converts
     cleanly for Qwen3-MoE, Kimi-K3.1-Pro, and any non-subclass target architecture.

Usage:
    python3 apply_geotier_prefetch_telemetry.py /path/to/llama.cpp
"""
from __future__ import annotations

import sys
from pathlib import Path


NEW_HEADER = r"""#include <stdlib.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
typedef volatile long long geotier_atomic_i64;
#define GEOTIER_ATOMIC_LOAD(p)     ((int64_t) _InterlockedCompareExchange64((volatile long long *) (p), 0, 0))
#define GEOTIER_ATOMIC_ADD(p, val) ((void) _InterlockedExchangeAdd64((volatile long long *) (p), (long long) (val)))
#else
#include <stdatomic.h>
typedef _Atomic int64_t geotier_atomic_i64;
#define GEOTIER_ATOMIC_LOAD(p)     atomic_load(p)
#define GEOTIER_ATOMIC_ADD(p, val) atomic_fetch_add((p), (val))
#endif
static geotier_atomic_i64 g_geotier_mmid_calls        = 0;
static geotier_atomic_i64 g_geotier_mmid_tokens       = 0;
static geotier_atomic_i64 g_geotier_mmid_total_slots  = 0;
static geotier_atomic_i64 g_geotier_mmid_kept_slots   = 0;
static geotier_atomic_i64 g_geotier_mmid_unique_exps  = 0;
static geotier_atomic_i64 g_geotier_mmid_unique_bytes = 0;

static geotier_atomic_i64 g_geotier_dec_calls         = 0;
static geotier_atomic_i64 g_geotier_dec_tokens        = 0;
static geotier_atomic_i64 g_geotier_dec_total_slots   = 0;
static geotier_atomic_i64 g_geotier_dec_kept_slots    = 0;
static geotier_atomic_i64 g_geotier_dec_unique_exps   = 0;
static geotier_atomic_i64 g_geotier_dec_unique_bytes  = 0;

static int g_geotier_mmid_stats_init = 0;
static int g_geotier_mmid_prefetch_mode = -1;
static size_t g_geotier_page_size = 4096;

static void geotier_mmid_print_stats(void) {
    int64_t calls = GEOTIER_ATOMIC_LOAD(&g_geotier_mmid_calls);
    int64_t toks  = GEOTIER_ATOMIC_LOAD(&g_geotier_mmid_tokens);
    int64_t tot   = GEOTIER_ATOMIC_LOAD(&g_geotier_mmid_total_slots);
    int64_t kept  = GEOTIER_ATOMIC_LOAD(&g_geotier_mmid_kept_slots);
    int64_t uniq  = GEOTIER_ATOMIC_LOAD(&g_geotier_mmid_unique_exps);
    int64_t bytes = GEOTIER_ATOMIC_LOAD(&g_geotier_mmid_unique_bytes);
    if (tot > 0) {
        double pct_kept   = 100.0 * (double) kept / (double) tot;
        double pct_pruned = 100.0 - pct_kept;
        double dedup      = uniq > 0 ? (double) kept / (double) uniq : 1.0;
        double uniq_per_t = toks > 0 ? (double) uniq / (double) toks : 0.0;
        double mb_total   = (double) bytes / (1024.0 * 1024.0);
        double mb_per_tok = toks > 0 ? mb_total / (double) toks : 0.0;
        fprintf(stderr,
            "[GeoTier-Nucleus] ALL    calls=%lld tokens=%lld slots=%lld/%lld (%.2f%% active, %.2f%% pruned) | "
            "unique_exps=%lld (%.2f/tok_op, dedup=%.2fx) | bytes=%.1f MiB (%.3f MiB/tok_op)\n",
            (long long) calls, (long long) toks, (long long) kept, (long long) tot,
            pct_kept, pct_pruned, (long long) uniq, uniq_per_t, dedup, mb_total, mb_per_tok);
    }
    int64_t d_calls = GEOTIER_ATOMIC_LOAD(&g_geotier_dec_calls);
    int64_t d_toks  = GEOTIER_ATOMIC_LOAD(&g_geotier_dec_tokens);
    int64_t d_tot   = GEOTIER_ATOMIC_LOAD(&g_geotier_dec_total_slots);
    int64_t d_kept  = GEOTIER_ATOMIC_LOAD(&g_geotier_dec_kept_slots);
    int64_t d_uniq  = GEOTIER_ATOMIC_LOAD(&g_geotier_dec_unique_exps);
    int64_t d_bytes = GEOTIER_ATOMIC_LOAD(&g_geotier_dec_unique_bytes);
    if (d_tot > 0) {
        double pct_kept   = 100.0 * (double) d_kept / (double) d_tot;
        double pct_pruned = 100.0 - pct_kept;
        double dedup      = d_uniq > 0 ? (double) d_kept / (double) d_uniq : 1.0;
        double uniq_per_t = d_toks > 0 ? (double) d_uniq / (double) d_toks : 0.0;
        double avg_batch  = d_calls > 0 ? (double) d_toks / (double) d_calls : 0.0;
        double mb_total   = (double) d_bytes / (1024.0 * 1024.0);
        double mb_per_tok = d_toks > 0 ? mb_total / (double) d_toks : 0.0;
        fprintf(stderr,
            "[GeoTier-Nucleus] DECODE calls=%lld tokens=%lld (avg_batch=%.2f) slots=%lld/%lld (%.2f%% active, %.2f%% pruned) | "
            "unique_exps=%lld (%.2f/tok_op, dedup=%.2fx) | bytes=%.1f MiB (%.3f MiB/tok_op)\n",
            (long long) d_calls, (long long) d_toks, avg_batch, (long long) d_kept, (long long) d_tot,
            pct_kept, pct_pruned, (long long) d_uniq, uniq_per_t, dedup, mb_total, mb_per_tok);
    }
}
"""

OLD_HEADER = r"""#include <stdlib.h>
static _Atomic int64_t g_geotier_mmid_total_slots = 0;
static _Atomic int64_t g_geotier_mmid_kept_slots  = 0;
static int g_geotier_mmid_stats_init = 0;
static void geotier_mmid_print_stats(void) {
    int64_t tot  = atomic_load(&g_geotier_mmid_total_slots);
    int64_t kept = atomic_load(&g_geotier_mmid_kept_slots);
    if (tot > 0) {
        double pct_kept   = 100.0 * (double) kept / (double) tot;
        double pct_pruned = 100.0 - pct_kept;
        fprintf(stderr, "[GeoTier-Nucleus] mul_mat_id slots kept = %lld / %lld (%.2f%% active, %.2f%% pruned)\n",
                (long long) kept, (long long) tot, pct_kept, pct_pruned);
    }
}"""

OLD_STATS_BLOCK = r"""        if (!g_geotier_mmid_stats_init) {
            g_geotier_mmid_stats_init = getenv("LLAMA_MOE_NUCLEUS_STATS") ? 2 : 1;
            if (g_geotier_mmid_stats_init == 2) { atexit(geotier_mmid_print_stats); }
        }
        if (g_geotier_mmid_stats_init == 2) {
            int64_t kept_here = 0;
            for (int cur_a = 0; cur_a < n_as; ++cur_a) { kept_here += matrix_row_counts[cur_a]; }
            atomic_fetch_add(&g_geotier_mmid_total_slots, ids->ne[1] * n_ids);
            atomic_fetch_add(&g_geotier_mmid_kept_slots,  kept_here);
        }"""

NEW_STATS_AND_PREFETCH_BLOCK = r"""        if (!g_geotier_mmid_stats_init) {
            g_geotier_mmid_stats_init = getenv("LLAMA_MOE_NUCLEUS_STATS") ? 2 : 1;
            if (g_geotier_mmid_stats_init == 2) { atexit(geotier_mmid_print_stats); }
        }
        if (g_geotier_mmid_prefetch_mode < 0) {
            const char * epf = getenv("LLAMA_MOE_PREFETCH");
            g_geotier_mmid_prefetch_mode = epf ? atoi(epf) : 0;
#ifndef _WIN32
            long ps = sysconf(_SC_PAGESIZE);
            if (ps > 0) { g_geotier_page_size = (size_t) ps; }
#endif
        }
        if (g_geotier_mmid_stats_init == 2) {
            int64_t kept_here = 0;
            int64_t uniq_here = 0;
            for (int cur_a = 0; cur_a < n_as; ++cur_a) {
                if (matrix_row_counts[cur_a] > 0) {
                    kept_here += matrix_row_counts[cur_a];
                    uniq_here += 1;
                }
            }
            const int64_t n_toks = ids->ne[1];
            const int64_t bytes_here = uniq_here * (int64_t) nb02;
            GEOTIER_ATOMIC_ADD(&g_geotier_mmid_calls,        1);
            GEOTIER_ATOMIC_ADD(&g_geotier_mmid_tokens,       n_toks);
            GEOTIER_ATOMIC_ADD(&g_geotier_mmid_total_slots,  n_toks * n_ids);
            GEOTIER_ATOMIC_ADD(&g_geotier_mmid_kept_slots,   kept_here);
            GEOTIER_ATOMIC_ADD(&g_geotier_mmid_unique_exps,  uniq_here);
            GEOTIER_ATOMIC_ADD(&g_geotier_mmid_unique_bytes, bytes_here);
            if (n_toks <= 16) {
                GEOTIER_ATOMIC_ADD(&g_geotier_dec_calls,        1);
                GEOTIER_ATOMIC_ADD(&g_geotier_dec_tokens,       n_toks);
                GEOTIER_ATOMIC_ADD(&g_geotier_dec_total_slots,  n_toks * n_ids);
                GEOTIER_ATOMIC_ADD(&g_geotier_dec_kept_slots,   kept_here);
                GEOTIER_ATOMIC_ADD(&g_geotier_dec_unique_exps,  uniq_here);
                GEOTIER_ATOMIC_ADD(&g_geotier_dec_unique_bytes, bytes_here);
            }
        }
#ifndef _WIN32
        if (g_geotier_mmid_prefetch_mode == 1) {
            const size_t ps = g_geotier_page_size;
            for (int cur_a = 0; cur_a < n_as; ++cur_a) {
                if (matrix_row_counts[cur_a] > 0) {
                    const uintptr_t p = (uintptr_t) ((const char *) src0->data + (size_t) cur_a * nb02);
                    const uintptr_t start = p & ~(ps - 1);
                    const size_t len = (p + nb02) - start;
                    madvise((void *) start, len, MADV_WILLNEED);
                }
            }
        }
#endif"""


def apply(repo: Path) -> None:
    cpu_c = repo / "ggml/src/ggml-cpu/ggml-cpu.c"
    txt = cpu_c.read_text(encoding="utf-8")
    if "g_geotier_mmid_prefetch_mode" not in txt:
        assert OLD_HEADER in txt, "OLD_HEADER not found in ggml-cpu.c (run apply_geotier_nucleus.py first)"
        assert OLD_STATS_BLOCK in txt, "OLD_STATS_BLOCK not found in ggml-cpu.c"
        txt = txt.replace(OLD_HEADER, NEW_HEADER, 1)
        txt = txt.replace(OLD_STATS_BLOCK, NEW_STATS_AND_PREFETCH_BLOCK, 1)
        cpu_c.write_text(txt, encoding="utf-8")
        print(f"[ok]   {cpu_c} upgraded with unique-expert telemetry + batched MADV_WILLNEED prefetch")
    else:
        print(f"[skip] {cpu_c} already upgraded")

    qwen_py = repo / "conversion/qwen.py"
    if qwen_py.exists():
        qtxt = qwen_py.read_text(encoding="utf-8")
        old_q = (
            '        if target_cls is not type(self):\n'
            '            if target_arch == "NemotronHForCausalLM":\n'
            '                setattr(self, "is_moe", "num_experts_per_tok" in target_hparams)\n'
            '            target_cls.set_vocab(self)  # ty: ignore[missing-attribute]'
        )
        new_q = (
            '        if target_cls is not type(self):\n'
            '            if target_arch == "NemotronHForCausalLM":\n'
            '                setattr(self, "is_moe", "num_experts_per_tok" in target_hparams)\n'
            '            if issubclass(type(self), target_cls):\n'
            '                target_cls.set_vocab(self)  # ty: ignore[missing-attribute]\n'
            '            else:\n'
            '                proxy = object.__new__(target_cls)\n'
            '                proxy.__dict__.update(self.__dict__)\n'
            '                proxy.set_vocab()'
        )
        if "proxy = object.__new__(target_cls)" not in qtxt and old_q in qtxt:
            qwen_py.write_text(qtxt.replace(old_q, new_q, 1), encoding="utf-8")
            print(f"[ok]   {qwen_py} patched for DSpark/DFlash set_vocab proxy")
        else:
            print(f"[skip] {qwen_py} already patched")

    kimi_cpp = repo / "src/models/kimi-k31.cpp"
    if kimi_cpp.exists():
        ktxt = kimi_cpp.read_text(encoding="utf-8")
        if "res->t_layer_inp[il]" not in ktxt:
            old_k1 = (
                "        cur = use_attn_res ? res_mix(prefix_sum, layer.attn_res_score, n_tokens, il)\n"
                "                           : prefix_sum;"
            )
            new_k1 = old_k1 + "\n        res->t_layer_inp[il] = cur;"
            old_k2 = (
                "    if (use_attn_res) {\n"
                "        cur = res_mix(cur, model.output_res_score, n_tokens, -1);\n"
                "    }"
            )
            new_k2 = old_k2 + "\n    res->t_layer_inp[n_layer] = cur;"
            if old_k1 in ktxt and old_k2 in ktxt:
                ktxt = ktxt.replace(old_k1, new_k1, 1).replace(old_k2, new_k2, 1)
                kimi_cpp.write_text(ktxt, encoding="utf-8")
                print(f"[ok]   {kimi_cpp} patched with res->t_layer_inp hooks for DSpark speculative decoding")
        else:
            print(f"[skip] {kimi_cpp} already has res->t_layer_inp hooks")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
