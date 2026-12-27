#!/usr/bin/env python3
"""
GeoTier v13.5 Calibration Hessian & MoE Expert-Energy Collector Patcher (`apply_geotier_hessian_dump.py`).

Adds a zero-overhead-when-disabled `cb_eval` hook in `src/llama-context.cpp` activated ONLY when
`LLAMA_GEOTIER_HESSIAN_DIR=/path/to/out` is set during a calibration run (`llama-completion` / `llama-server`):

  1. For every `GGML_OP_MUL_MAT` whose weight `src[0]` is an eligible backbone tensor (`blk.L.*`
     attention / KDA / DSA / `ffn_*_shexp` / `ffn_routed_*` / `ffn_gate_inp`) with `in_dim % 256 == 0`:
       - Reads `X = src[1]` (`[in_dim, n_tokens]`), applies GeoTier's exact `RHT-256` forward transform
         (`ggml_e8g2_rht_bits[32]`), splits tokens 90/10 (`tok % val_mod == 0 -> H_val`, else `H_tr`),
         and accumulates `H_tr += X_rot^T X_rot` and `H_val += X_rot^T X_rot`!
       - Flushes normalized `(H_tr / n_tr, H_val / n_val)` to `<dir>/<tensor_name>.ghes` (`GHES` binary)
         ready for `gsq_rco_repack_kimi.py` (ZERO PyTorch 2.8T BF16 load required!).
  2. For every `GGML_OP_MUL_MAT_ID` on `blk.L.ffn_down_exps.weight`:
       - Accumulates per-expert output L2 energy `sum ||y_e||^2` + selection count `n_e` per layer,
         writing `<dir>/expert_energy.json` on exit for GeoTier-RCO heterogeneous expert pruning!

Env Controls:
  LLAMA_GEOTIER_HESSIAN_DIR=/path/to/out         (enables collector; unset = ZERO overhead!)
  LLAMA_GEOTIER_HESSIAN_LAYERS=0:31              (optional inclusive layer range; default all layers)
  LLAMA_GEOTIER_HESSIAN_VAL_MOD=10               (1 in N tokens goes to held-out H_val; default 10)
  LLAMA_GEOTIER_HESSIAN_MAX_TOKENS=2048          (cap tokens accumulated per tensor; default 2048)

Usage:
    python3 apply_geotier_hessian_dump.py /path/to/llama-cpp-e8g2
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
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {c} for:\n{old[:240]}")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


HESSIAN_COLLECTOR_CPP = r"""
// =================================================================================================
// GeoTier v13.5 Calibration Hessian (`GHES`) & MoE Expert-Energy Collector
// Activated ONLY when LLAMA_GEOTIER_HESSIAN_DIR is set (zero overhead during normal inference!).
// =================================================================================================
#include <filesystem>
#include <fstream>
#include <mutex>

namespace {

static constexpr uint8_t GEOTIER_HESS_RHT_BITS[32] = {
    0x63u, 0xa1u, 0x95u, 0x39u, 0x58u, 0xdbu, 0x81u, 0xa3u,
    0x65u, 0x32u, 0x9eu, 0x4bu, 0xa5u, 0x7au, 0x39u, 0x44u,
    0x93u, 0xa2u, 0xa4u, 0xa6u, 0x78u, 0x0bu, 0x9du, 0x74u,
    0x11u, 0xb7u, 0xf6u, 0x61u, 0xeeu, 0x0bu, 0x53u, 0xccu,
};

static inline void geotier_hess_rht256_fwd(float * v) {
    for (int i = 0; i < 256; ++i) {
        if ((GEOTIER_HESS_RHT_BITS[i >> 3] >> (i & 7)) & 1u) {
            v[i] = -v[i];
        }
    }
    for (int h = 1; h < 256; h <<= 1) {
        for (int i = 0; i < 256; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const float inv16 = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) {
        v[i] *= inv16;
    }
}

struct geotier_hessian_collector {
    struct hess_acc {
        uint32_t            in_dim = 0;
        uint64_t            n_tr   = 0;
        uint64_t            n_val  = 0;
        std::vector<double> h_tr;  // [in_dim * in_dim]
        std::vector<double> h_val; // [in_dim * in_dim]
    };

    struct exp_stat {
        std::vector<double>   energy;
        std::vector<uint64_t> counts;
    };

    std::string out_dir;
    int32_t     layer_min  = 0;
    int32_t     layer_max  = 100000;
    uint64_t    val_mod    = 10;
    uint64_t    max_tokens = 2048;

    std::mutex                                  mtx;
    std::unordered_map<std::string, hess_acc>   accs;
    std::unordered_map<int32_t, exp_stat>       exp_stats;
    std::vector<float>                          host_x;
    std::vector<int32_t>                        host_ids;

    geotier_hessian_collector(const char * dir_env) : out_dir(dir_env) {
        if (const char * er = getenv("LLAMA_GEOTIER_HESSIAN_LAYERS")) {
            int a = 0, b = 100000;
            if (sscanf(er, "%d:%d", &a, &b) == 2 && a <= b) {
                layer_min = a;
                layer_max = b;
            }
        }
        if (const char * ev = getenv("LLAMA_GEOTIER_HESSIAN_VAL_MOD")) {
            int v = atoi(ev);
            if (v >= 2) { val_mod = (uint64_t) v; }
        }
        if (const char * em = getenv("LLAMA_GEOTIER_HESSIAN_MAX_TOKENS")) {
            long v = atol(em);
            if (v > 0) { max_tokens = (uint64_t) v; }
        }
        std::filesystem::create_directories(out_dir);
        LLAMA_LOG_INFO("geotier_hessian: enabled (dir=%s, layers=%d..%d, val_mod=%llu, max_tokens=%llu)\n",
                       out_dir.c_str(), layer_min, layer_max,
                       (unsigned long long) val_mod, (unsigned long long) max_tokens);
    }

    static bool parse_blk_layer(const char * name, int32_t & out_il) {
        if (strncmp(name, "blk.", 4) != 0) { return false; }
        char * endp = nullptr;
        long il = strtol(name + 4, &endp, 10);
        if (endp == name + 4 || *endp != '.') { return false; }
        out_il = (int32_t) il;
        return true;
    }

    bool is_target_backbone(const char * wname, int32_t & il) const {
        if (!parse_blk_layer(wname, il)) { return false; }
        if (il < layer_min || il > layer_max) { return false; }
        if (strstr(wname, "_exps.") != nullptr) { return false; }
        return strstr(wname, "attn_") != nullptr ||
               strstr(wname, "kda_")  != nullptr ||
               strstr(wname, "dsa_")  != nullptr ||
               strstr(wname, "ssm_")  != nullptr ||
               strstr(wname, "_shexp") != nullptr ||
               strstr(wname, "ffn_routed_") != nullptr ||
               strstr(wname, "ffn_gate_inp") != nullptr;
    }

    bool is_target_down_exps(const char * wname, int32_t & il) const {
        if (!parse_blk_layer(wname, il)) { return false; }
        if (il < layer_min || il > layer_max) { return false; }
        return strstr(wname, "ffn_down_exps") != nullptr;
    }

    bool should_observe(const struct ggml_tensor * t) const {
        if (!t || !t->src[0]) { return false; }
        int32_t il = -1;
        if (t->op == GGML_OP_MUL_MAT && t->src[1] && t->src[1]->type == GGML_TYPE_F32) {
            if ((t->src[1]->ne[0] % 256) != 0) { return false; }
            return is_target_backbone(t->src[0]->name, il);
        }
        if (t->op == GGML_OP_MUL_MAT_ID && t->type == GGML_TYPE_F32 && t->src[2] && t->src[2]->type == GGML_TYPE_I32) {
            return is_target_down_exps(t->src[0]->name, il);
        }
        return false;
    }

    void observe_node(struct ggml_tensor * t) {
        if (!t || !t->src[0]) { return; }
        std::lock_guard<std::mutex> lk(mtx);
        int32_t il = -1;

        if (t->op == GGML_OP_MUL_MAT && t->src[1] && t->src[1]->type == GGML_TYPE_F32 && is_target_backbone(t->src[0]->name, il)) {
            const struct ggml_tensor * x = t->src[1];
            const uint32_t in_dim = (uint32_t) x->ne[0];
            if (in_dim == 0 || (in_dim % 256) != 0 || !ggml_is_contiguous(x)) { return; }
            const uint64_t n_tok = (uint64_t) (ggml_nelements(x) / in_dim);
            if (n_tok == 0) { return; }

            auto & acc = accs[t->src[0]->name];
            if (acc.n_tr + acc.n_val >= max_tokens) { return; }
            if (acc.in_dim == 0) {
                acc.in_dim = in_dim;
                acc.h_tr.assign((size_t) in_dim * in_dim, 0.0);
                acc.h_val.assign((size_t) in_dim * in_dim, 0.0);
            }
            if (acc.in_dim != in_dim) { return; }

            host_x.resize((size_t) n_tok * in_dim);
            ggml_backend_tensor_get(x, host_x.data(), 0, host_x.size() * sizeof(float));

            const uint32_t nb = in_dim / 256;
            for (uint64_t tok = 0; tok < n_tok; ++tok) {
                if (acc.n_tr + acc.n_val >= max_tokens) { break; }
                float * row = host_x.data() + tok * in_dim;
                for (uint32_t b = 0; b < nb; ++b) {
                    geotier_hess_rht256_fwd(row + b * 256);
                }
                const uint64_t tot_idx = acc.n_tr + acc.n_val;
                const bool is_val = (tot_idx % val_mod) == 0;
                double * H = is_val ? acc.h_val.data() : acc.h_tr.data();
                if (is_val) { acc.n_val++; } else { acc.n_tr++; }
                // Symmetric upper-triangle rank-1 update (mirrored on flush)
                for (uint32_t i = 0; i < in_dim; ++i) {
                    const double xi = (double) row[i];
                    double * hi = H + (size_t) i * in_dim;
                    for (uint32_t j = i; j < in_dim; ++j) {
                        hi[j] += xi * (double) row[j];
                    }
                }
            }
            return;
        }

        if (t->op == GGML_OP_MUL_MAT_ID && t->type == GGML_TYPE_F32 && t->src[2] && is_target_down_exps(t->src[0]->name, il)) {
            const struct ggml_tensor * ids = t->src[2];
            if (!ggml_is_contiguous(t) || !ggml_is_contiguous(ids)) { return; }
            const int64_t n_embd = t->ne[0];
            const int64_t n_used = t->ne[1];
            const int64_t n_tok  = t->ne[2];
            const int64_t n_exp  = t->src[0]->ne[2];
            if (n_embd <= 0 || n_used <= 0 || n_tok <= 0 || n_exp <= 0) { return; }

            auto & es = exp_stats[il];
            if ((int64_t) es.energy.size() < n_exp) {
                es.energy.assign((size_t) n_exp, 0.0);
                es.counts.assign((size_t) n_exp, 0);
            }
            host_x.resize((size_t) ggml_nelements(t));
            host_ids.resize((size_t) ggml_nelements(ids));
            ggml_backend_tensor_get(t,   host_x.data(),   0, host_x.size()   * sizeof(float));
            ggml_backend_tensor_get(ids, host_ids.data(), 0, host_ids.size() * sizeof(int32_t));

            for (int64_t tok = 0; tok < n_tok; ++tok) {
                for (int64_t r = 0; r < n_used; ++r) {
                    const int64_t id_pos = tok * n_used + r;
                    if (id_pos >= (int64_t) host_ids.size()) { continue; }
                    const int32_t eid = host_ids[(size_t) id_pos];
                    if (eid < 0 || eid >= n_exp) { continue; }
                    const float * vec = host_x.data() + ((size_t) (tok * n_used + r) * (size_t) n_embd);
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
        if (accs.empty() && exp_stats.empty()) { return; }
        size_t n_written = 0;
        for (auto & kv : accs) {
            const std::string & tname = kv.first;
            auto & acc = kv.second;
            if (acc.n_tr == 0) { continue; }
            const uint32_t D = acc.in_dim;
            const double inv_tr  = 1.0 / (double) acc.n_tr;
            const double inv_val = acc.n_val > 0 ? (1.0 / (double) acc.n_val) : inv_tr;

            std::vector<float> h_tr_f((size_t) D * D);
            std::vector<float> h_val_f((size_t) D * D);
            for (uint32_t i = 0; i < D; ++i) {
                for (uint32_t j = i; j < D; ++j) {
                    const float vtr = (float) (acc.h_tr[(size_t) i * D + j] * inv_tr);
                    h_tr_f[(size_t) i * D + j] = vtr;
                    h_tr_f[(size_t) j * D + i] = vtr;
                    const float vva = acc.n_val > 0
                        ? (float) (acc.h_val[(size_t) i * D + j] * inv_val)
                        : vtr;
                    h_val_f[(size_t) i * D + j] = vva;
                    h_val_f[(size_t) j * D + i] = vva;
                }
            }
            std::string safe = tname;
            for (char & c : safe) { if (c == '/') { c = '_'; } }
            const std::string fpath = out_dir + "/" + safe + ".ghes";
            std::ofstream fout(fpath, std::ios::binary);
            if (!fout) { continue; }
            const char magic[4] = {'G', 'H', 'E', 'S'};
            const uint32_t ver = 1;
            fout.write(magic, 4);
            fout.write(reinterpret_cast<const char *>(&ver), 4);
            fout.write(reinterpret_cast<const char *>(&D), 4);
            fout.write(reinterpret_cast<const char *>(&acc.n_tr), 8);
            fout.write(reinterpret_cast<const char *>(&acc.n_val), 8);
            fout.write(reinterpret_cast<const char *>(h_tr_f.data()),  (std::streamsize) (h_tr_f.size()  * sizeof(float)));
            fout.write(reinterpret_cast<const char *>(h_val_f.data()), (std::streamsize) (h_val_f.size() * sizeof(float)));
            ++n_written;
        }
        if (!exp_stats.empty()) {
            const std::string jpath = out_dir + "/expert_energy.json";
            std::ofstream jf(jpath);
            if (jf) {
                jf << "{\n";
                size_t k = 0;
                for (const auto & kv : exp_stats) {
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
                    jf << "]}" << (++k < exp_stats.size() ? ",\n" : "\n");
                }
                jf << "}\n";
            }
        }
        LLAMA_LOG_INFO("geotier_hessian: flushed %zu .ghes rotated Hessians + %zu MoE expert-energy layers to %s\n",
                       n_written, exp_stats.size(), out_dir.c_str());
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
            "    void * geotier_hess_ctx = nullptr; // GeoTier v13.5 calibration Hessian collector\n};",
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

    print("SUCCESS: GeoTier v13.5 Calibration Hessian & MoE Expert-Energy Collector applied cleanly!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 apply_geotier_hessian_dump.py /path/to/llama-cpp-e8g2")
        sys.exit(2)
    apply(Path(sys.argv[1]))
