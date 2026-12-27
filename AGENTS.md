# GeoTier-E8G2 Engineering & Agent Rules

This file is read by AI coding agents (Antigravity, Claude Code, Codex, Cursor) and human maintainers working in `GeoTier-E8G2`.

---

## 1. Overlay-Patch Architecture Invariant

- `GeoTier-E8G2` applies ordered, **idempotent** Python patchers (`runtime/apply_*.py`) over upstream `llama.cpp` via `build_llama_cpp_e8g2.sh`.
- Never treat `llama-cpp-e8g2/` as the source of truth for committed changes without also updating the corresponding `runtime/apply_*.py` script (and `runtime/contrib/<module_name>/` for contributed modules).
- Keep `main` as the single active integration branch (`v13.5+`).

---

## 2. External Contributions & Optional Module Pattern

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full contributor contract:

1. **Pull Request Workflow:** All external contributions land via reviewed Pull Requests against `main`. Keep `GeoTier-E8G2` focused on compression formats, kernels, memory tiering, and inference/serving (keeping `GeoField` training code in its separate repository).
2. **Contrib Module Layout & Opt-In Isolation:**
   - Place contributed source files, tests, `README.md`, and MIT notices under **`runtime/contrib/<module_name>/`** (following `runtime/contrib/e8g2_mmq_kernel_v13/` and `runtime/contrib/e8g2_rotate_once_v13/`).
   - Integrate via one thin, idempotent `runtime/apply_*.py` script invoked at the end of `build_llama_cpp_e8g2.sh` (or a clean `.patch` wrapped into an `apply_*.py` script).
   - Optional or distributed subsystems MUST be **off by default at runtime** (enabled only via an explicit CLI flag or env var), introduce **zero overhead or behavior change** on single-machine paths, avoid heavy external dependencies (standard POSIX/WinSock sockets or an optional CMake flag), and include a single-machine loopback or unit test.
3. **Mandatory Attribution:**
   - Never remove, obscure, or downgrade external contributor notices. Preserve prominent MIT attribution in **`THIRD-PARTY-NOTICES.txt`**, `README.md`, release notes, and each `runtime/contrib/<module_name>/` header (including `Copyright (c) 2026 StreamingKV LLC (Steve Heller)` for merged StreamingKV LLC kernels and any future contributed modules).

---

## 3. Active Engineering & Documentation Invariants (Do Not Regress)

1. **Matryoshka-E8 Safety Guards & Parallel Reader:**
   - Whenever `LLAMA_MATRYOSHKA_DELTA_PATH` is mounted outside explicit draft mode, never allow silent `34 B` CliffsNotes-only fallbacks on `--moe-cache-cpu-share` (`cpu_map`) or `get_slot_map == nullptr` (batches `> LLAMA_MOE_CACHE_MAX_BATCH`). Enforce explicit warnings or refusals until full host-side recombination is implemented.
   - Preserve the **16-thread parallel Matryoshka delta batch reader** (`7b1e9eb`) so high-bandwidth Optane/NVMe arrays are not bottlenecked by single-threaded reads.
   - Keep `split_e8g2_matryoshka.py` CLI documentation synced with the actual arguments (`split <file> --out-dir`).
2. **Accurate Kimi-K3.1-Pro Sampling Documentation:**
   - Document Moonshot's recommended Kimi-K3.1-Pro settings **as a complete set** (`thinking` enabled with prior thinking passed back, `temp=1.0`, `top_p=0.95`) rather than attributing loop prevention to a single parameter alone.
3. **Cloud Safety:**
   - Follow zero-data-loss rules on any paid cloud GPU runs: verify downloaded artifacts locally before deleting pods, never combine download and pod deletion in one command, and confirm costs before provisioning.
