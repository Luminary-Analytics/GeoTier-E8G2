#!/usr/bin/env python3
"""
Idempotent patcher unifying GeoTier-Nucleus / GeoTier-BatchConsensus (-1 sentinel
pruned MoE experts) natively with llama.cpp's GPU VRAM MoE Expert Cache
(llama_moe_cache: --moe-cache-mib, --moe-cache-cpu-share, O_DIRECT/F_NOCACHE
multi-threaded ring-buffer SSD streaming, and CUDA in-graph zero-split caching).

Why this matters:
  Previously, build_moe_ffn() disabled llama_moe_cache whenever GeoTier-Nucleus or
  GeoTier-BatchConsensus was active because slot_map[e] / cache_assign assumed
  0 <= e < n_expert. Unifying them gives the multiplicative compound win:
    1. GeoTier-BatchConsensus shrinks unique experts per step 2.85x-3.37x.
    2. Pruned (-1) experts NEVER enter CRF accounting, NEVER pollute VRAM slots,
       NEVER trigger O_DIRECT/F_NOCACHE SSD reads or PCIe DMA uploads, and NEVER
       burn GPU or CPU mul_mat_id compute.
    3. A fixed VRAM cache (--moe-cache-mib) therefore achieves a much higher hit
       rate while simultaneous GPU + CPU miss execution (--moe-cache-cpu-share)
       handles the remaining cold tail.

Changes:
  1. src/llama-moe-cache.h:
     - Add `bool has_sentinel = false;` to `llama_moe_cache_layer`.
  2. src/llama-graph.cpp:
     - Re-enable `moe_cache->build_lookup(...)` when `use_nucleus` is true,
       passing `use_nucleus` as `has_sentinel`.
  3. src/llama-moe-cache.cpp:
     - Allocate slot_map / slot_map_cpu / cpu_map with `n_expert + 1` rows;
       keep sentinel row `[n_expert] = -1` permanently across init and reset_layers.
     - Skip `ids[i] < 0 || ids[i] >= n_expert` in `moe_cache_lru::plan()`.
     - When `layer.has_sentinel` is true on the slot_map path, remap `-1 -> n_expert`
       via a zero-overhead 1-op CPU sanitizer (`geotier_cache_sanitize_ids_op`)
       before `ggml_get_rows(slot_map, ids)` and `ggml_get_rows(cpu_map, ids)`,
       so pruned slots resolve directly to `-1` on both GPU and CPU!
  4. ggml/src/ggml-cuda/internal-ops.cu:
     - Add 3 `if (e < 0)` sentinel guards in CUDA `cache_assign`, so RTX 5090
       in-graph GPU VRAM caching natively skips pruned experts with zero splits.

Usage:
    python3 apply_geotier_vram_cache.py /path/to/llama.cpp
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


SANITIZE_HELPER = r"""// GeoTier-VRAMCache: remap -1 pruned sentinel IDs to the dedicated sentinel row n_expert
// (where slot_map[n_expert] == -1 and cpu_map[n_expert] == -1) before ggml_get_rows.
static void geotier_cache_sanitize_ids_op(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void * userdata) {
    if (ith != 0) {
        return;
    }
    (void) nth;
    const int32_t sentinel_idx = (int32_t) (intptr_t) userdata;
    const int64_t n = ggml_nelements(a);
    const int32_t * src_p = (const int32_t *) a->data;
    int32_t       * dst_p = (int32_t *) dst->data;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = src_p[i];
        dst_p[i] = (e < 0 || e >= sentinel_idx) ? sentinel_idx : e;
    }
}

llama_moe_cache_lookup llama_moe_cache::build_lookup("""


def apply(repo: Path) -> None:
    # 1. src/llama-moe-cache.h
    cache_h = repo / "src/llama-moe-cache.h"
    replace_once(
        cache_h,
        "    bool          weight_before_ffn; // the router weights scale the expert input\n"
        "    bool          biases;            // the gate or up projection of the experts has a bias\n"
        "};",
        "    bool          weight_before_ffn; // the router weights scale the expert input\n"
        "    bool          biases;            // the gate or up projection of the experts has a bias\n"
        "    bool          has_sentinel = false; // selected_experts may contain -1 pruned sentinels (GeoTier-Nucleus/BatchConsensus)\n"
        "};",
        guard="has_sentinel",
    )

    # 2. src/llama-graph.cpp
    graph_cpp = repo / "src/llama-graph.cpp"
    replace_once(
        graph_cpp,
        "    const llama_moe_cache_lookup cache = (moe_cache == nullptr || use_nucleus) ? llama_moe_cache_lookup{} :",
        "    const llama_moe_cache_lookup cache = moe_cache == nullptr ? llama_moe_cache_lookup{} :",
        guard="const llama_moe_cache_lookup cache = moe_cache == nullptr ? llama_moe_cache_lookup{} :",
    )
    replace_once(
        graph_cpp,
        "        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn, up_exps_b || gate_exps_b || gate_up_exps_b }, selected_experts);",
        "        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn, up_exps_b || gate_exps_b || gate_up_exps_b, use_nucleus }, selected_experts);",
        guard="up_exps_b || gate_exps_b || gate_up_exps_b, use_nucleus }",
    )

    # 3. src/llama-moe-cache.cpp
    cache_cpp = repo / "src/llama-moe-cache.cpp"

    # 3a. Skip pruned sentinel IDs (>= n_expert as well as < 0) in moe_cache_lru::plan
    replace_once(
        cache_cpp,
        "        for (size_t i = 0; i < n_ids; ++i) {\n"
        "            if (ids[i] < 0) continue;\n"
        "            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);",
        "        for (size_t i = 0; i < n_ids; ++i) {\n"
        "            if (ids[i] < 0 || ids[i] >= n_expert) continue;\n"
        "            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);",
        guard="if (ids[i] < 0 || ids[i] >= n_expert) continue;",
    )

    # 3b. Allocate n_expert + 1 rows for slot_map, slot_map_cpu, cpu_map (extra row [n_expert] == -1)
    replace_once(
        cache_cpp,
        "                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);\n"
        "                ggml_format_name(l.slot_map, \"moe_cache.slot_map-%d\", il);\n"
        "                layer_of[l.slot_map] = { il, false };\n"
        "                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);\n"
        "                if (n_zero > 0) {\n"
        "                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);\n"
        "                    ggml_format_name(l.slot_map_cpu, \"moe_cache.slot_map_cpu-%d\", il);\n"
        "                    layer_of[l.slot_map_cpu] = { il, true };\n"
        "                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);\n"
        "                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);\n"
        "                    ggml_format_name(l.cpu_map, \"moe_cache.cpu_map-%d\", il);\n"
        "                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);\n"
        "                }",
        "                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2] + 1);\n"
        "                ggml_format_name(l.slot_map, \"moe_cache.slot_map-%d\", il);\n"
        "                layer_of[l.slot_map] = { il, false };\n"
        "                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);\n"
        "                if (n_zero > 0) {\n"
        "                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2] + 1);\n"
        "                    ggml_format_name(l.slot_map_cpu, \"moe_cache.slot_map_cpu-%d\", il);\n"
        "                    layer_of[l.slot_map_cpu] = { il, true };\n"
        "                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);\n"
        "                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2] + 1);\n"
        "                    ggml_format_name(l.cpu_map, \"moe_cache.cpu_map-%d\", il);\n"
        "                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);\n"
        "                }",
        guard="g.ref[0]->ne[2] + 1",
    )

    # 3c. Preserve sentinel row [n_expert] = -1 during init and reset_layers
    replace_once(
        cache_cpp,
        "                    if (layers[il].slot_map != nullptr) {\n"
        "                        int32_t * slots = (int32_t *) layers[il].slot_map->data;\n"
        "                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);\n"
        "                        g.lru.slot_map[il] = slots;\n"
        "                    }",
        "                    if (layers[il].slot_map != nullptr) {\n"
        "                        int32_t * slots = (int32_t *) layers[il].slot_map->data;\n"
        "                        std::fill(slots, slots + layers[il].slot_map->ne[1] - 1, g.lru.empty);\n"
        "                        slots[layers[il].slot_map->ne[1] - 1] = -1;\n"
        "                        g.lru.slot_map[il] = slots;\n"
        "                    }",
        guard="slots[layers[il].slot_map->ne[1] - 1] = -1;",
    )
    replace_once(
        cache_cpp,
        "            int32_t * slots = (int32_t *) l.slot_map->data;\n"
        "            std::fill(slots, slots + l.slot_map->ne[1], g.lru.empty);\n"
        "            g.lru.slot_map[il] = slots;",
        "            int32_t * slots = (int32_t *) l.slot_map->data;\n"
        "            std::fill(slots, slots + l.slot_map->ne[1] - 1, g.lru.empty);\n"
        "            slots[l.slot_map->ne[1] - 1] = -1;\n"
        "            g.lru.slot_map[il] = slots;",
        guard="slots[l.slot_map->ne[1] - 1] = -1;",
    )

    # 3d. Keep get_slot_map expert count check exact (ne[1] - 1 == n_expert)
    replace_once(
        cache_cpp,
        "        if ((n_tokens == 0 && host) || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {",
        "        if ((n_tokens == 0 && host) || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1] - 1) > groups[l.ig].n_slots) {",
        guard="l.slot_map->ne[1] - 1) > groups[l.ig].n_slots",
    )

    # 3e. Add sanitizer helper and apply on slot_map path when layer.has_sentinel is true
    replace_once(
        cache_cpp,
        "llama_moe_cache_lookup llama_moe_cache::build_lookup(",
        SANITIZE_HELPER,
        guard="geotier_cache_sanitize_ids_op",
    )
    replace_once(
        cache_cpp,
        "    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));\n"
        "\n"
        "    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback",
        "    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));\n"
        "    if (layer.has_sentinel) {\n"
        "        const int64_t n_expert = slot_map->ne[1] - 1;\n"
        "        ids = ggml_map_custom1(ctx0, ids, geotier_cache_sanitize_ids_op, 1, (void *) (intptr_t) n_expert);\n"
        "    }\n"
        "\n"
        "    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback",
        guard="if (layer.has_sentinel) {",
    )

    # 4. ggml/src/ggml-cuda/internal-ops.cu (CUDA RTX 5090 in-graph zero-split GPU cache)
    cuda_ops = repo / "ggml/src/ggml-cuda/internal-ops.cu"
    if cuda_ops.exists():
        replace_once(
            cuda_ops,
            "    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {\n"
            "        const int32_t e = ids[i];\n"
            "        s_ids[i]       = e;\n"
            "        s_slot[e]      = map[e];\n"
            "        dst[n_ids + i] = -1;\n"
            "    }",
            "    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {\n"
            "        const int32_t e = ids[i];\n"
            "        s_ids[i]       = e;\n"
            "        if (e >= 0) {\n"
            "            s_slot[e]  = map[e];\n"
            "        }\n"
            "        dst[n_ids + i] = -1;\n"
            "    }",
            guard="if (e >= 0) {\n            s_slot[e]  = map[e];",
        )
        replace_once(
            cuda_ops,
            "        for (int i = 0; i < n_ids; ++i) {\n"
            "            const int32_t e = s_ids[i];\n"
            "            if (s_first[e] == 0) {",
            "        for (int i = 0; i < n_ids; ++i) {\n"
            "            const int32_t e = s_ids[i];\n"
            "            if (e < 0) {\n"
            "                continue;\n"
            "            }\n"
            "            if (s_first[e] == 0) {",
            guard="const int32_t e = s_ids[i];\n            if (e < 0) {",
        )
        replace_once(
            cuda_ops,
            "    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {\n"
            "        const int32_t e      = s_ids[i];\n"
            "        const int32_t s      = s_slot[e];\n"
            "        const bool    host   = s >= st.n_slots;\n"
            "        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;\n"
            "        dst[i]           = s;\n"
            "        dst[2*n_ids + i] = copied || host ? -1 : s;\n"
            "        dst[3*n_ids + i] = copied ? s : -1;\n"
            "        if (carry != nullptr) {\n"
            "            dst[4*n_ids + i] = host ? e : -1;\n"
            "        }\n"
            "    }",
            "    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {\n"
            "        const int32_t e      = s_ids[i];\n"
            "        if (e < 0) {\n"
            "            dst[i]           = -1;\n"
            "            dst[2*n_ids + i] = -1;\n"
            "            dst[3*n_ids + i] = -1;\n"
            "            if (carry != nullptr) {\n"
            "                dst[4*n_ids + i] = -1;\n"
            "            }\n"
            "            continue;\n"
            "        }\n"
            "        const int32_t s      = s_slot[e];\n"
            "        const bool    host   = s >= st.n_slots;\n"
            "        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;\n"
            "        dst[i]           = s;\n"
            "        dst[2*n_ids + i] = copied || host ? -1 : s;\n"
            "        dst[3*n_ids + i] = copied ? s : -1;\n"
            "        if (carry != nullptr) {\n"
            "            dst[4*n_ids + i] = host ? e : -1;\n"
            "        }\n"
            "    }",
            guard="if (e < 0) {\n            dst[i]           = -1;",
        )

    print("GeoTier-VRAMCache + BatchConsensus unified patch applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
