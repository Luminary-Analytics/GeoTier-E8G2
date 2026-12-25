#!/usr/bin/env python3
"""
GeoTier v13.2 DSpark Cumulative-Confidence Stopping Patcher (`apply_geotier_v13_2_dspark_cump.py`).

Wires Steve Heller's `+8%` DSpark cumulative-confidence stopping rule into
`common_speculative_impl_draft_dspark` (`common/speculative.cpp`):

  - Runtime env var: `LLAMA_DSPARK_CUM_P_MIN` (float, default `0.0` = disabled so
    existing `--spec-draft-p-min` behavior is 100% unchanged unless enabled).
  - Recommended value: `LLAMA_DSPARK_CUM_P_MIN=0.36` (with `--spec-draft-p-min 0`,
    which is already the default in llama.cpp).
  - Accumulates `cum_p *= clamp(conf_i, 0.0f, 1.0f)` across draft positions and
    stops extending the draft block as soon as `cum_p < cum_p_min`.
  - Validates `dflash.has_confidence_head` at startup and logs `cum_p_min` via `LOG_INF`.

Usage:
    python3 apply_geotier_v13_2_dspark_cump.py /path/to/llama-cpp-e8g2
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


def apply(repo: Path) -> None:
    spec_cpp = repo / "common/speculative.cpp"
    assert spec_cpp.exists(), f"Missing {spec_cpp}"

    # 1. Ensure <cstdlib> is included for std::getenv / std::strtof
    replace_once(
        spec_cpp,
        old="#include <cmath>\n#include <cstring>",
        new="#include <cmath>\n#include <cstdlib>\n#include <cstring>",
        guard="#include <cstdlib>",
    )

    # 2. Add cum_p_min member + env parsing + confidence-head validation + startup log
    replace_once(
        spec_cpp,
        old="""    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;""",
        new="""    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // GeoTier v13.2: optional cumulative-confidence stopping threshold (LLAMA_DSPARK_CUM_P_MIN, e.g. 0.36)
    float cum_p_min = 0.0f;""",
        guard="float cum_p_min = 0.0f;",
    )

    replace_once(
        spec_cpp,
        old="""        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");""",
        new="""        if (const char * env_cum_p = std::getenv("LLAMA_DSPARK_CUM_P_MIN")) {
            char * end = nullptr;
            const float parsed = std::strtof(env_cum_p, &end);
            if (end != env_cum_p && std::isfinite(parsed) && parsed > 0.0f) {
                cum_p_min = parsed;
            }
        }

        if (this->params.p_min > 0.0f || cum_p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0 and unset LLAMA_DSPARK_CUM_P_MIN");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s, cum_p_min=%.3f\\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false", cum_p_min);""",
        guard='std::getenv("LLAMA_DSPARK_CUM_P_MIN")',
    )

    # 3. Apply cumulative confidence product cutoff in draft()
    replace_once(
        spec_cpp,
        old="""            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }""",
        new="""            // DSpark: read from the first draft slot, truncate below per-token or cumulative confidence threshold
            const float * conf = (params.p_min > 0.0f || cum_p_min > 0.0f) ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            float cum_p = 1.0f;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf) {
                    const float p_i = conf[(size_t) idx * n_embd_dec];
                    if (params.p_min > 0.0f && p_i < params.p_min) {
                        break;
                    }
                    if (cum_p_min > 0.0f) {
                        cum_p *= std::clamp(p_i, 0.0f, 1.0f);
                        if (cum_p < cum_p_min) {
                            break;
                        }
                    }
                }""",
        guard="cum_p *= std::clamp(p_i, 0.0f, 1.0f);",
    )

    print("SUCCESS: GeoTier v13.2 DSpark cumulative-confidence stopping (LLAMA_DSPARK_CUM_P_MIN) applied!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 apply_geotier_v13_2_dspark_cump.py /path/to/llama-cpp-e8g2")
        sys.exit(2)
    apply(Path(sys.argv[1]))
