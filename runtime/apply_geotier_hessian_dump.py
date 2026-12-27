#!/usr/bin/env python3
"""
GeoTier v13.5 V2 Fast FP16 Activation (`GACT`) & MoE Expert-Energy Collector (`apply_geotier_hessian_dump.py`).

Wires a zero-overhead (completely dormant when `LLAMA_GEOTIER_HESSIAN_DIR` is unset!)
C++ eval-callback collector directly into `llama_context` (`src/llama-context.h` and
`src/llama-context.cpp`) that captures TWO calibration artifacts in ONE single forward pass:

  1. Compact FP16 Unique-Input Activations (`<dir>/<tensor_name>.gact`, magic `GACT` v1):
       - Header: `magic[4]="GACT"`, `u32 ver=1`, `u32 in_dim`, `u64 n_tok`
       - Payload: `fp16 X[n_tok][in_dim]` (IEEE-754 half)
       - Deduplicates shared layer inputs to ONLY the 5-6 unique backbone anchors per layer
         (`attn_q` / `attn_q_a`, `attn_q_b`, `attn_output`, `ffn_gate_shexp`, `ffn_down_shexp`,
          `ffn_routed_up`, `ffn_gate`, `ffn_down`) — shrinking 93-layer Kimi-K3.1-Pro calibration
         from 440 GB down to ~5.9 GB (75x smaller!) with ZERO CPU O(N*D^2) outer-product stall!
       - Strips `ggml_backend_sched` split-copy wrappers (`CUDA0#blk.0.attn_q.weight#0` -> `blk.0.attn_q.weight`)
         so BOTH GPU and CPU-offloaded layers capture full prompt tokens!
       - Consumed directly by `gsq_rco_repack_kimi.py` (which computes exact RHT-256 90/10
         H_tr / H_val on GPU in ~2 ms with Ledoit-Wolf adaptive shrinkage).

  2. Per-Layer MoE Expert Output L2 Energy (`<dir>/expert_energy.json`):
       - Captures strided `ffn_moe_topk-<il>` (via row stride `nb[1]`) and final post-cache-merge
         `ffn_moe_weighted-<il>` (or `ffn_moe_down_merged-<il>` / `ffn_moe_down-<il>`) to record
         true residual-stream expert energy `sum ||w_e * y_e||^2` and counts across all MoE layers,
         working seamlessly with `--moe-cache-mib` active!
       - Feeds directly into `carve_moe_gguf.py --energy-json` for energy-weighted 256E carving.

Environment controls (all optional; completely disabled unless LLAMA_GEOTIER_HESSIAN_DIR is set):
  LLAMA_GEOTIER_HESSIAN_DIR=<path>         Output directory for .gact files + expert_energy.json
  LLAMA_GEOTIER_HESSIAN_LAYERS=<a:b>       Optional inclusive layer range (e.g., 0:92)
  LLAMA_GEOTIER_HESSIAN_MAX_TOKENS=<N>     Cap tokens collected per anchor (default 1024)
"""
from __future__ import annotations

import sys
from pathlib import Path


def replace_once(path: Path, old: str, new: str, *, guard: str) -> None:
    text = path.read_text(encoding="utf-8")
    if guard in text:
        print(f"[skip] {path} already has {guard[:48]}")
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {count} for:\n{old[:240]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


HESSIAN_COLLECTOR_CPP = r"""
// === GeoTier v13.5 V2 Fast FP16 Activation (GACT) & MoE Expert-Energy Collector ===
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <vector>

namespace {

struct geotier_hessian_collector {
    struct act_acc {
        uint32_t              in_dim = 0;
        uint64_t              n_tok  = 0;
        std::vector<uint16_t> fp16_rows; // [n_tok * in_dim] IEEE-754 half
    };

    struct exp_stat {
        std::vector<double>   energy;
        std::vector<uint64_t> counts;
    };

    std::string out_dir;
    int32_t     layer_min   = 0;
    int32_t     layer_max   = 100000;
    uint64_t    max_tokens  = 1024;
    bool        logged_diag = false;

    std::mutex                                         mtx;
    std::unordered_map<std::string, act_acc>           accs;
    std::unordered_map<int32_t, std::vector<int32_t>>  last_topk_ids;
    std::unordered_map<int32_t, exp_stat>              exp_stats;          // primary: ffn_moe_weighted ||w_e * y_e||^2
    std::unordered_map<int32_t, exp_stat>              exp_stats_fallback; // fallback: ffn_moe_down[_merged] (weight_before_ffn models)
    std::vector<uint8_t>                               raw_buf;

    geotier_hessian_collector(const char * dir_env) : out_dir(dir_env) {
        if (const char * er = getenv("LLAMA_GEOTIER_HESSIAN_LAYERS")) {
            int a = 0, b = 100000;
            if (sscanf(er, "%d:%d", &a, &b) == 2 && a <= b) {
                layer_min = a;
                layer_max = b;
            }
        }
        if (const char * em = getenv("LLAMA_GEOTIER_HESSIAN_MAX_TOKENS")) {
            long v = atol(em);
            if (v > 0) { max_tokens = (uint64_t) v; }
        }
        std::filesystem::create_directories(out_dir);
        LLAMA_LOG_INFO("geotier_gact_v2: enabled (dir=%s, layers=%d..%d, max_tokens=%llu)\n",
                       out_dir.c_str(), layer_min, layer_max, (unsigned long long) max_tokens);
    }

    // Strip ggml_backend_sched split-copy prefixes/suffixes (e.g. "CUDA0#blk.0.attn_q.weight#0" -> "blk.0.attn_q.weight")
    static bool normalize_blk_weight(const char * raw, std::string & out_name, int32_t & out_il, const char * & out_sfx_ptr, size_t & out_sfx_len) {
        if (!raw) { return false; }
        const char * p = strstr(raw, "blk.");
        if (!p) { return false; }
        char * endp = nullptr;
        long il = strtol(p + 4, &endp, 10);
        if (endp == p + 4 || *endp != '.') { return false; }
        const char * sfx = endp + 1;
        const char * hash = strchr(sfx, '#');
        const size_t total_len = hash ? (size_t) (hash - p) : strlen(p);
        out_name.assign(p, total_len);
        out_il = (int32_t) il;
        out_sfx_ptr = sfx;
        out_sfx_len = hash ? (size_t) (hash - sfx) : strlen(sfx);
        return true;
    }

    static bool parse_dash_layer(const char * name, const char * prefix, int32_t & out_il) {
        if (!name) { return false; }
        const char * p = strstr(name, prefix);
        if (!p) { return false; }
        // Accept exact match or "<BACKEND>#<prefix><il>#<copy>"
        if (p != name && *(p - 1) != '#') { return false; }
        const size_t plen = strlen(prefix);
        char * endp = nullptr;
        long il = strtol(p + plen, &endp, 10);
        if (endp == p + plen || (*endp != '\0' && *endp != '#')) { return false; }
        out_il = (int32_t) il;
        return true;
    }

    static bool sfx_eq(const char * s, size_t len, const char * lit) {
        const size_t llen = strlen(lit);
        return len == llen && memcmp(s, lit, llen) == 0;
    }

    // Only capture the 5-6 UNIQUE backbone input streams per layer (zero redundant copies!)
    bool is_unique_backbone_anchor(const char * raw_wname, std::string & norm_name, int32_t & il) const {
        const char * sfx = nullptr;
        size_t sfx_len = 0;
        if (!normalize_blk_weight(raw_wname, norm_name, il, sfx, sfx_len)) { return false; }
        if (il < layer_min || il > layer_max) { return false; }
        return sfx_eq(sfx, sfx_len, "attn_q.weight") ||
               sfx_eq(sfx, sfx_len, "attn_q_a.weight") ||
               sfx_eq(sfx, sfx_len, "attn_q_b.weight") ||
               sfx_eq(sfx, sfx_len, "attn_output.weight") ||
               sfx_eq(sfx, sfx_len, "ffn_gate_shexp.weight") ||
               sfx_eq(sfx, sfx_len, "ffn_down_shexp.weight") ||
               sfx_eq(sfx, sfx_len, "ffn_routed_up.weight") ||
               sfx_eq(sfx, sfx_len, "ffn_gate.weight") ||
               sfx_eq(sfx, sfx_len, "ffn_down.weight");
    }

    bool should_observe(const struct ggml_tensor * t) const {
        if (!t) { return false; }
        int32_t il = -1;
        std::string norm;
        if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1]) {
            if (is_unique_backbone_anchor(t->src[0]->name, norm, il)) {
                return true;
            }
        }
        if (parse_dash_layer(t->name, "ffn_moe_topk-", il) ||
            parse_dash_layer(t->name, "ffn_moe_topk_nucleus-", il)) {
            return (il >= layer_min && il <= layer_max);
        }
        if (parse_dash_layer(t->name, "ffn_moe_weighted-", il) ||
            parse_dash_layer(t->name, "ffn_moe_down_merged-", il) ||
            parse_dash_layer(t->name, "ffn_moe_down-", il)) {
            return (il >= layer_min && il <= layer_max);
        }
        return false;
    }

    void observe_node(struct ggml_tensor * t) {
        if (!t) { return; }
        std::lock_guard<std::mutex> lk(mtx);
        int32_t il = -1;
        std::string norm_name;

        // --- A. Backbone unique input activation capture (both GPU & CPU-offloaded layers!) ---
        if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] && is_unique_backbone_anchor(t->src[0]->name, norm_name, il)) {
            const struct ggml_tensor * x = t->src[1];
            const uint32_t in_dim = (uint32_t) x->ne[0];
            if (in_dim == 0 || (in_dim % 256) != 0) { return; }
            const uint64_t n_tok = (uint64_t) (x->ne[1] * x->ne[2] * x->ne[3]);
            if (!logged_diag && il == layer_min && n_tok > 1) {
                LLAMA_LOG_INFO("geotier_gact_v2 [diag] %s (raw=%s): x.type=%d ne=[%lld,%lld,%lld] nb=[%zu,%zu,%zu] n_tok=%llu\n",
                               norm_name.c_str(), t->src[0]->name, (int) x->type,
                               (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2],
                               x->nb[0], x->nb[1], x->nb[2], (unsigned long long) n_tok);
                logged_diag = true;
            }
            auto & acc = accs[norm_name];
            if (acc.n_tok >= max_tokens) { return; }
            if (acc.in_dim == 0) {
                acc.in_dim = in_dim;
                acc.fp16_rows.reserve((size_t) max_tokens * in_dim);
            }
            if (acc.in_dim != in_dim) { return; }
            if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_F16) { return; }

            const size_t nbytes = ggml_nbytes(x);
            raw_buf.resize(nbytes);
            ggml_backend_tensor_get(x, raw_buf.data(), 0, nbytes);

            const uint64_t take = std::min<uint64_t>(n_tok, max_tokens - acc.n_tok);
            const size_t old_sz = acc.fp16_rows.size();
            acc.fp16_rows.resize(old_sz + (size_t) take * in_dim);
            uint16_t * dst_base = acc.fp16_rows.data() + old_sz;

            const int64_t ne1 = x->ne[1];
            const int64_t ne2 = x->ne[2];
            const size_t elem_sz = (x->type == GGML_TYPE_F32) ? 4 : 2;
            uint64_t written = 0;
            for (int64_t i2 = 0; i2 < ne2 && written < take; ++i2) {
                for (int64_t i1 = 0; i1 < ne1 && written < take; ++i1) {
                    const size_t off = (size_t) i2 * x->nb[2] + (size_t) i1 * x->nb[1];
                    if (off + (size_t) in_dim * elem_sz > nbytes) { break; }
                    uint16_t * dst = dst_base + (size_t) written * in_dim;
                    if (x->type == GGML_TYPE_F32) {
                        const float * src = reinterpret_cast<const float *>(raw_buf.data() + off);
                        for (uint32_t j = 0; j < in_dim; ++j) {
                            dst[j] = ggml_fp32_to_fp16(src[j]);
                        }
                    } else {
                        memcpy(dst, raw_buf.data() + off, (size_t) in_dim * sizeof(uint16_t));
                    }
                    ++written;
                }
            }
            acc.n_tok += written;
            return;
        }

        // --- B. Capture top-k expert IDs per layer (handles strided GGML_OP_VIEW from argsort_top_k!) ---
        if (parse_dash_layer(t->name, "ffn_moe_topk-", il) ||
            parse_dash_layer(t->name, "ffn_moe_topk_nucleus-", il)) {
            if (t->type != GGML_TYPE_I32) { return; }
            const int64_t n_used = t->ne[0];
            const int64_t n_tok  = t->ne[1];
            if (n_used <= 0 || n_tok <= 0) { return; }
            const size_t nbytes = ggml_nbytes(t);
            raw_buf.resize(nbytes);
            ggml_backend_tensor_get(t, raw_buf.data(), 0, nbytes);
            auto & ids = last_topk_ids[il];
            ids.resize((size_t) (n_used * n_tok));
            for (int64_t tok = 0; tok < n_tok; ++tok) {
                const size_t row_off = (size_t) tok * t->nb[1];
                if (row_off + (size_t) n_used * sizeof(int32_t) > nbytes) { break; }
                memcpy(ids.data() + (size_t) tok * (size_t) n_used,
                       raw_buf.data() + row_off,
                       (size_t) n_used * sizeof(int32_t));
            }
            return;
        }

        // --- C. Capture per-expert L2 output energy ||w_e * y_e||^2 (zero double-counting!) ---
        const bool is_weighted = parse_dash_layer(t->name, "ffn_moe_weighted-", il);
        const bool is_fallback = !is_weighted && (
            parse_dash_layer(t->name, "ffn_moe_down_merged-", il) ||
            parse_dash_layer(t->name, "ffn_moe_down-", il)
        );
        if (is_weighted || is_fallback) {
            if (t->type != GGML_TYPE_F32) { return; }
            auto it = last_topk_ids.find(il);
            if (it == last_topk_ids.end() || it->second.empty()) { return; }
            const auto & ids = it->second;
            const int64_t n_embd = t->ne[0];
            const int64_t n_used = t->ne[1];
            const int64_t n_tok  = t->ne[2];
            if (n_embd <= 0 || n_used <= 0 || n_tok <= 0) { return; }
            if ((size_t) (n_used * n_tok) != ids.size()) { return; }

            const size_t nbytes = ggml_nbytes(t);
            raw_buf.resize(nbytes);
            ggml_backend_tensor_get(t, raw_buf.data(), 0, nbytes);

            auto & es = is_weighted ? exp_stats[il] : exp_stats_fallback[il];
            for (int64_t tok = 0; tok < n_tok; ++tok) {
                for (int64_t r = 0; r < n_used; ++r) {
                    const int32_t eid = ids[(size_t) (tok * n_used + r)];
                    if (eid < 0) { continue; }
                    if ((size_t) eid >= es.energy.size()) {
                        es.energy.resize((size_t) eid + 1, 0.0);
                        es.counts.resize((size_t) eid + 1, 0);
                    }
                    const size_t off = (size_t) tok * t->nb[2] + (size_t) r * t->nb[1];
                    if (off + (size_t) n_embd * sizeof(float) > nbytes) { continue; }
                    const float * vec = reinterpret_cast<const float *>(raw_buf.data() + off);
                    double e2 = 0.0;
                    for (int64_t j = 0; j < n_embd; ++j) {
                        e2 += (double) vec[j] * (double) vec[j];
                    }
                    es.energy[(size_t) eid] += e2;
                    es.counts[(size_t) eid] += 1;
                }
            }
        }
    }

    void flush() {
        std::lock_guard<std::mutex> lk(mtx);
        const auto & final_exp = !exp_stats.empty() ? exp_stats : exp_stats_fallback;
        if (accs.empty() && final_exp.empty()) { return; }
        size_t n_written = 0;
        for (auto & kv : accs) {
            const std::string & tname = kv.first;
            const auto & acc = kv.second;
            if (acc.n_tok == 0) { continue; }
            std::string safe = tname;
            for (char & c : safe) { if (c == '/') { c = '_'; } }
            const std::string fpath = out_dir + "/" + safe + ".gact";
            std::ofstream fout(fpath, std::ios::binary);
            if (!fout) { continue; }
            const char magic[4] = {'G', 'A', 'C', 'T'};
            const uint32_t ver = 1;
            fout.write(magic, 4);
            fout.write(reinterpret_cast<const char *>(&ver), 4);
            fout.write(reinterpret_cast<const char *>(&acc.in_dim), 4);
            fout.write(reinterpret_cast<const char *>(&acc.n_tok), 8);
            fout.write(reinterpret_cast<const char *>(acc.fp16_rows.data()),
                       (std::streamsize) (acc.fp16_rows.size() * sizeof(uint16_t)));
            ++n_written;
        }
        if (!final_exp.empty()) {
            const std::string jpath = out_dir + "/expert_energy.json";
            std::ofstream jf(jpath);
            if (jf) {
                jf << "{\n";
                size_t k = 0;
                for (const auto & kv : final_exp) {
                    jf << "  \"" << kv.first << "\": {\"counts\": [";
                    for (size_t e = 0; e < kv.second.counts.size(); ++e) {
                        if (e) { jf << ","; }
                        jf << kv.second.counts[e];
                    }
                    jf << "], \"energy\": [";
                    for (size_t e = 0; e < kv.second.energy.size(); ++e) {
                        if (e) { jf << ","; }
                        jf << kv.second.energy[e];
                    }
                    jf << "]}" << (++k < final_exp.size() ? ",\n" : "\n");
                }
                jf << "}\n";
            }
        }
        LLAMA_LOG_INFO("geotier_gact_v2: flushed %zu .gact FP16 activation files + %zu MoE expert-energy layers to %s\n",
                       n_written, final_exp.size(), out_dir.c_str());
    }
};

static bool geotier_hessian_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * col = static_cast<geotier_hessian_collector *>(user_data);
    if (!col) { return false; }
    if (ask) {
        return col->should_observe(t);
    }
    col->observe_node(t);
    return true;
}

} // namespace
"""


def apply(repo: Path) -> None:
    ctx_h   = repo / "src/llama-context.h"
    ctx_cpp = repo / "src/llama-context.cpp"

    replace_once(
        ctx_h,
        old="    mutable int32_t n_reused = 0; // number of times the previous graph was reused\n};",
        new="    mutable int32_t n_reused = 0; // number of times the previous graph was reused\n"
            "    void * geotier_hess_ctx = nullptr; // GeoTier v13.5 V2 FP16 GACT + expert-energy collector\n};",
        guard="geotier_hess_ctx",
    )

    replace_once(
        ctx_cpp,
        old="llama_context::llama_context(",
        new=HESSIAN_COLLECTOR_CPP + "\nllama_context::llama_context(",
        guard="struct geotier_hessian_collector",
    )

    replace_once(
        ctx_cpp,
        old="    cparams.cb_eval           = params.cb_eval;\n"
            "    cparams.cb_eval_user_data = params.cb_eval_user_data;",
        new="    cparams.cb_eval           = params.cb_eval;\n"
            "    cparams.cb_eval_user_data = params.cb_eval_user_data;\n"
            "    if (cparams.cb_eval == nullptr && !params.no_perf) {\n"
            "        if (const char * hdir = getenv(\"LLAMA_GEOTIER_HESSIAN_DIR\")) {\n"
            "            if (*hdir != '\\0') {\n"
            "                auto * hc = new geotier_hessian_collector(hdir);\n"
            "                geotier_hess_ctx          = hc;\n"
            "                cparams.cb_eval           = geotier_hessian_eval_cb;\n"
            "                cparams.cb_eval_user_data = hc;\n"
            "            }\n"
            "        }\n"
            "    }",
        guard='getenv("LLAMA_GEOTIER_HESSIAN_DIR")',
    )

    replace_once(
        ctx_cpp,
        old="    // the MoE cache reads its counters from the devices\n"
            "    moe_cache.reset();",
        new="    if (geotier_hess_ctx != nullptr) {\n"
            "        auto * hc = static_cast<geotier_hessian_collector *>(geotier_hess_ctx);\n"
            "        hc->flush();\n"
            "        delete hc;\n"
            "        geotier_hess_ctx = nullptr;\n"
            "    }\n\n"
            "    // the MoE cache reads its counters from the devices\n"
            "    moe_cache.reset();",
        guard="static_cast<geotier_hessian_collector *>(geotier_hess_ctx)",
    )

    print("SUCCESS: GeoTier v13.5 V2 FP16 GACT & MoE Expert-Energy Collector applied cleanly!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 apply_geotier_hessian_dump.py /path/to/llama-cpp-e8g2")
        sys.exit(2)
    apply(Path(sys.argv[1]))
