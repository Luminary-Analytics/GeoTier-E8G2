# Contributing to GeoTier-E8G2

Thank you for contributing to **GeoTier-E8G2**! Our goal is simple: put frontier open-weight AI into the hands of everyday people running ordinary hardware, with one clean repo, reproducible builds, and clear credit for everyone who helps build it.

---

## 1. Target Branch & Workflow

- **Target branch:** Build and open Pull Requests against **`main`** (our single active integration branch, currently `v13.5+`).
- **PR review:** All contributions land via reviewed Pull Requests. Small, self-contained PRs with clear verification steps and parity numbers merge fastest.
- **Scope boundary:** `GeoTier-E8G2` covers compression formats (`E8G2`, `E8RM13`, `Matryoshka-E8`), CUDA/Metal/CPU kernels, memory tiering, and inference/distributed serving over `llama.cpp`. RLVR training and `GeoField` model architectures live separately in `GeoField`.

---

## 2. Repository Architecture (Overlay-Patch Model)

`GeoTier-E8G2` does **not** commit a full fork of `llama.cpp`. Instead:

1. `build_llama_cpp_e8g2.sh` clones upstream `llama.cpp` into `llama-cpp-e8g2/`.
2. It runs ordered, **idempotent** Python patchers (`runtime/apply_*.py`) on top of `llama-cpp-e8g2/`.
3. It configures CMake, builds `llama-server`, `llama-completion`, `llama-bench`, `llama-quantize`, and `test-quantize-fns`, and runs parity tests.

---

## 3. Standard Layout for Contributed Kernels & Optional Modules

To keep single-machine code clean and prevent merge conflicts as upstream `llama.cpp` moves, contributed kernels and optional subsystems (such as multi-machine / distributed expert compute) MUST follow this layout:

1. **Self-contained module directory under `runtime/contrib/<module_name>/`**
   - Matches existing contributions (`runtime/contrib/e8g2_mmq_kernel_v13/`, `runtime/contrib/e8g2_rotate_once_v13/`).
   - Holds all standalone source/header files (e.g., coordinator, worker daemon, protocol/framing, tests), a concise `README.md` (usage, flags, verified benchmarks), and the contributor's MIT license/copyright header.
2. **Thin, idempotent integration script (`runtime/apply_<feature>.py`)**
   - Copies or links files from `runtime/contrib/<module_name>/` into `llama-cpp-e8g2/` and applies the minimal required hooks (CMake targets, CLI flags, dispatch hooks).
   - Must be **idempotent** (safe to run twice without duplicating edits) and wired at the end of `build_llama_cpp_e8g2.sh`.
   - *(Note: If you prefer submitting standalone files plus a clean `.patch` against `llama-cpp-e8g2/`, we are happy to wrap the `.patch` into a thin `runtime/apply_*.py` script during PR review.)*
3. **Strict Opt-In Isolation (Zero Single-Machine Regression)**
   - Optional/distributed modules MUST be **off by default at runtime**, enabled only by an explicit CLI flag or environment variable.
   - When disabled, single-machine paths MUST incur **zero overhead and zero behavior change**.
   - Avoid heavy third-party dependencies: prefer standard POSIX / WinSock sockets (or gate behind an optional CMake flag such as `-DGGML_GEOTIER_DISTRIBUTED=ON`) so Linux, macOS, and Windows builds stay dependency-free.
4. **Standalone Verification / Loopback Tests**
   - Kernels: pass `test-quantize-fns`, `test-backend-ops`, and exact/NMSE parity checks against FP64/FP32 reference.
   - Distributed / runtime modules: include a small single-machine loopback test (or unit test target) so reviewers and CI can verify the module without needing a multi-machine cluster.

---

## 4. Licensing & Attribution

- All contributions are accepted under the **MIT License** (matching `LICENSE` and upstream `llama.cpp`).
- Every external contributor receives prominent attribution:
  - Add your copyright & license line to **`THIRD-PARTY-NOTICES.txt`** (e.g., `Copyright (c) 2026 <Author / Organization>. Licensed under the MIT License.`).
  - Include a brief credit entry in the PR description so it carries directly into **`README.md`** and **GitHub Release notes**.
