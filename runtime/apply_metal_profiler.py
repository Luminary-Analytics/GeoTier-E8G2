#!/usr/bin/env python3
"""
Add an opt-in, zero-overhead-when-unset Metal hardware GPU profiler (`GEOTIER_METAL_PROFILE=1`)
to `ggml-metal-context.m` (pure Objective-C, no C++). When unset, zero extra code runs.
When set, encodes each node/fused-group in its own command buffer on the first 4 large graphs
and prints exact Apple GPU hardware timestamps (`GPUEndTime - GPUStartTime`) aggregated by op.
"""
from __future__ import annotations

import argparse
from pathlib import Path

HELPER = """
typedef struct {
    double ms;
    int count;
    char key[128];
} geotier_prof_entry;

static int geotier_prof_cmp(const void * a, const void * b) {
    const geotier_prof_entry * ea = (const geotier_prof_entry *) a;
    const geotier_prof_entry * eb = (const geotier_prof_entry *) b;
    return (eb->ms > ea->ms) ? 1 : ((eb->ms < ea->ms) ? -1 : 0);
}
"""

TARGET = """            const int n_nodes_chunk = 256;

            for (int i0 = 0; i0 < gf->n_nodes; ) {"""

REPLACEMENT = """            static int geotier_profile_init = 0;
            static int geotier_profile_on = 0;
            if (!geotier_profile_init) {
                geotier_profile_init = 1;
                geotier_profile_on = getenv("GEOTIER_METAL_PROFILE") != NULL;
            }
            if (geotier_profile_on && gf->n_nodes > 500) {
                static int prof_calls = 0;
                if (prof_calls < 4) {
                    prof_calls++;
                    geotier_prof_entry entries[512];
                    int n_entries = 0;
                    double total_ms = 0.0;
                    for (int i0 = 0; i0 < gf->n_nodes; ) {
                        int fuse_n = ggml_metal_fusion_max(gf, i0);
                        int i1 = MIN(i0 + MAX(1, fuse_n), gf->n_nodes);
                        struct ggml_tensor * node = gf->nodes[i0];
                        id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                        [cmd_buf retain];
                        ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,
                                false, false, 0);
                        int enc_n = 0;
                        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ) {
                            int r = ggml_metal_op_encode(ctx_op, idx);
                            if (r == 0) break;
                            idx += r;
                            enc_n += r;
                        }
                        ggml_metal_op_free(ctx_op);
                        [cmd_buf commit];
                        [cmd_buf waitUntilCompleted];
                        double dt = ([cmd_buf GPUEndTime] - [cmd_buf GPUStartTime]) * 1000.0;
                        [cmd_buf release];
                        if (dt < 0.0 || dt > 10000.0) dt = 0.0;
                        total_ms += dt;

                        const char * op_name = ggml_op_name(node->op);
                        const char * t0_name = node->src[0] ? ggml_type_name(node->src[0]->type) : "none";
                        int64_t s00 = node->src[0] ? node->src[0]->ne[0] : 0;
                        int64_t s01 = node->src[0] ? node->src[0]->ne[1] : 0;
                        int64_t s11 = (node->op == GGML_OP_MUL_MAT_ID && node->src[2]) ? node->src[2]->ne[1] :
                                      (node->src[1] ? node->src[1]->ne[1] : node->ne[1]);
                        char key[128];
                        if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
                            snprintf(key, sizeof(key), "%-12s %-6s %5lldx%-5lld n=%-3lld", op_name, t0_name,
                                     (long long) s00, (long long) s01, (long long) s11);
                        } else {
                            snprintf(key, sizeof(key), "%-18s %-6s", op_name, t0_name);
                        }
                        int found = 0;
                        for (int k = 0; k < n_entries; ++k) {
                            if (strcmp(entries[k].key, key) == 0) {
                                entries[k].ms += dt;
                                entries[k].count += 1;
                                found = 1;
                                break;
                            }
                        }
                        if (!found && n_entries < 512) {
                            entries[n_entries].ms = dt;
                            entries[n_entries].count = 1;
                            snprintf(entries[n_entries].key, sizeof(entries[n_entries].key), "%s", key);
                            n_entries++;
                        }
                        i0 = i0 + MAX(1, enc_n);
                    }
                    qsort(entries, (size_t) n_entries, sizeof(geotier_prof_entry), geotier_prof_cmp);
                    fprintf(stderr, "\\n=== GEOTIER_METAL_PROFILE call=%d nodes=%d sum_gpu_ms=%.2f ===\\n",
                            prof_calls, gf->n_nodes, total_ms);
                    for (int k = 0; k < n_entries && k < 30; ++k) {
                        fprintf(stderr, "  %6.2f ms (%5.1f%%) [%4d calls] %s\\n",
                                entries[k].ms, 100.0 * entries[k].ms / (total_ms > 0 ? total_ms : 1.0),
                                entries[k].count, entries[k].key);
                    }
                    ctx->cmd_buf_last = nil;
                    return GGML_STATUS_SUCCESS;
                }
            }

            const int n_nodes_chunk = 256;

            for (int i0 = 0; i0 < gf->n_nodes; ) {"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    p = args.llama_cpp_root / "ggml/src/ggml-metal/ggml-metal-context.m"
    txt = p.read_text(encoding="utf-8")
    if "geotier_prof_entry" in txt:
        print(f"[skip] {p} (already patched)")
        return
    # Also ensure GEOTIER_METAL_PROFILE forces n_cb == 0 path if n_cb > 0
    assert txt.count(TARGET) == 1, "Target not unique"
    anchor = "enum ggml_status ggml_metal_graph_compute("
    assert txt.count(anchor) == 1, "graph_compute anchor not found"
    txt = txt.replace(anchor, HELPER + "\n" + anchor, 1)
    txt = txt.replace(TARGET, REPLACEMENT, 1)
    # Force n_cb = 0 branch when GEOTIER_METAL_PROFILE is set:
    ncb_old = "if (n_cb == 0) {"
    if ncb_old in txt:
        txt = txt.replace(ncb_old, "if (n_cb == 0 || getenv(\"GEOTIER_METAL_PROFILE\") != NULL) {", 1)
    p.write_text(txt, encoding="utf-8")
    print(f"[ok]   {p}")


if __name__ == "__main__":
    main()
