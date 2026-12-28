#!/usr/bin/env bash
# 1-command build script for llama-cpp-e8g2 (native GGML_TYPE_E8G2 + fused gate+up+GLU CUDA + >8GiB mmap fix)
#
# Usage:
#   ./build_llama_cpp_e8g2.sh --cuda    # NVIDIA GPU (set CUDA_ARCHS="120" for RTX 5090, default "86;89;90;120")
#   ./build_llama_cpp_e8g2.sh --metal   # Apple Silicon (M1/M2/M3/M4)
#   ./build_llama_cpp_e8g2.sh --cpu     # CPU SIMD only (ARM NEON SDOT or x86_64 AVX2)

set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${SCRIPT_DIR}/runtime"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/llama-cpp-e8g2}"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-98c03e148c97f481373e906b16e7d29e02933613}"
BACKEND="${1:---cuda}"
CUDA_ARCHS="${CUDA_ARCHS:-86;89;90;120}"

case "${BACKEND}" in
  --cuda|--metal|--cpu) ;;
  *)
    echo "Usage: $0 [--cuda | --metal | --cpu]" >&2
    exit 1
    ;;
esac

if [[ ! -d "${RUNTIME_DIR}" ]]; then
  echo "Error: runtime/ directory not found next to $0" >&2
  exit 1
fi

if [[ ! -d "${OUT_DIR}/.git" ]]; then
  echo "[1/4] Cloning upstream ggml-org/llama.cpp at pinned commit ${LLAMA_CPP_REF} into ${OUT_DIR}..."
  mkdir -p "${OUT_DIR}"
  git -C "${OUT_DIR}" init -q
  git -C "${OUT_DIR}" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "${OUT_DIR}" fetch --depth 1 origin "${LLAMA_CPP_REF}"
  git -C "${OUT_DIR}" checkout -q FETCH_HEAD
else
  echo "[1/4] Using existing checkout at ${OUT_DIR}..."
fi

echo "[2/4] Applying native GGML_TYPE_E8G2 + GeoTier v9.0 patches (+ E8RM-13 1.6875 bpw, TargetMass, HotPin v2) (core/CPU SIMD, GPU Metal+fused CUDA, gguf-py, Nucleus/BatchConsensus, VRAMCache, Zero-Copy HugePage 2TierCache crf_admit, LookaheadPrefetch, CacheConsensus, HotPin, IoUring)..."
cp "${RUNTIME_DIR}/ggml-e8g2-cb.h" "${OUT_DIR}/ggml/src/ggml-e8g2-cb.h"
cp "${RUNTIME_DIR}/e8g2_cb.h" "${OUT_DIR}/ggml/src/ggml-metal/kernels/e8g2_cb.h"
cp "${RUNTIME_DIR}/e8g2_cb.h" "${OUT_DIR}/ggml/src/ggml-cuda/e8g2_cb.h"
python3 "${RUNTIME_DIR}/apply_e8g2_core_cpu.py" "${OUT_DIR}"
python3 "${RUNTIME_DIR}/apply_e8g2_gpu.py" "${OUT_DIR}"
python3 "${RUNTIME_DIR}/apply_e8g2_gguf_py.py" "${OUT_DIR}"
if [[ -f "${RUNTIME_DIR}/apply_geotier_nucleus.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_nucleus.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_batch_consensus.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_batch_consensus.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_prefetch_telemetry.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_prefetch_telemetry.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_vram_cache.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_vram_cache.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_2tier_cache.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_2tier_cache.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_prefetch.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_prefetch.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_cache_consensus.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_cache_consensus.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_multilookahead.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_multilookahead.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_hotpin.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_hotpin.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_iouring.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_iouring.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_target_mass.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_target_mass.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_vram_hotpin.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_vram_hotpin.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_e8rm13_core_cpu.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_e8rm13_core_cpu.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_e8rm13_gpu.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_e8rm13_gpu.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_e8rm13_tiled_v12_2.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_e8rm13_tiled_v12_2.py" "${OUT_DIR}"
fi
if [[ -f "${RUNTIME_DIR}/apply_geotier_v11_large_batch_rs.py" ]]; then
  python3 "${RUNTIME_DIR}/apply_geotier_v11_large_batch_rs.py" "${OUT_DIR}"
fi
for s in \
  apply_e8_metal_tiled_v12_4.py apply_e8_metal_fast_v12_5.py \
  apply_e8_metal_v12_6.py apply_e8_metal_prerot_v12_7.py \
  apply_e8_metal_mma_v12_8.py apply_e8_metal_mma_id_v12_9.py \
  apply_e8_metal_hybrid_id_v12_10.py apply_e8_metal_sram_cb_v12_11.py \
  apply_fused_situ_and_zeroshift_v12_12.py apply_fused_res_mix_v12_13.py \
  apply_cuda_situ_resmix_v12_13.py apply_matryoshka_e8.py \
  apply_geotier_v13_1_mmq.py apply_geotier_v13_2_prerot.py \
  apply_geotier_v13_2_dspark_cump.py \
  apply_matryoshka_e8_runtime_v13_1.py \
  apply_geotier_sticky_router.py \
  apply_e8m_cliffs_cuda_v13_3.py \
  apply_matryoshka_rank_split_v13_4.py \
  apply_geotier_hessian_dump.py \
  apply_geotier_v14_matryoshka_guards_and_prefetch.py \
  apply_geotier_v14_1_e8g2_fast.py \
  apply_geotier_v14_1_e8rm13_and_id_fast.py; do
  if [[ -f "${RUNTIME_DIR}/${s}" ]]; then
    python3 "${RUNTIME_DIR}/${s}" "${OUT_DIR}"
  fi
done

CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON)
if [[ "$(uname -m)" == "x86_64" ]]; then
  CMAKE_ARGS+=(-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF)
fi
if [[ "${BACKEND}" == "--cuda" ]]; then
  export PATH="/usr/local/cuda/bin:${PATH}"
  NVCC_PATH="$(command -v nvcc || true)"
  if [[ -z "${NVCC_PATH}" ]]; then
    echo "Error: nvcc not found on PATH (check /usr/local/cuda/bin)" >&2
    exit 1
  fi
  CMAKE_ARGS+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_COMPILER=${NVCC_PATH}" "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}")
elif [[ "${BACKEND}" == "--metal" ]]; then
  CMAKE_ARGS+=(-DGGML_METAL=ON)
else
  CMAKE_ARGS+=(-DGGML_METAL=OFF -DGGML_CUDA=OFF)
fi

NPROC="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)}"
if [[ "${BACKEND}" == "--cuda" && -z "${JOBS:-}" && "${NPROC}" -gt 16 ]]; then
  NPROC=16
fi
echo "[3/4] Building llama-server, llama-completion, llama-bench, llama-quantize, test-quantize-fns (${BACKEND}, -j${NPROC})..."
cmake -S "${OUT_DIR}" -B "${OUT_DIR}/build" "${CMAKE_ARGS[@]}"
cmake --build "${OUT_DIR}/build" \
  --target llama-server llama-completion llama-bench llama-quantize test-quantize-fns \
  -j "${NPROC}"

echo "[4/4] Running upstream test-quantize-fns parity verification..."
"${OUT_DIR}/build/bin/test-quantize-fns"

echo ""
echo "SUCCESS! Binaries ready in ${OUT_DIR}/build/bin/:"
echo "  - ${OUT_DIR}/build/bin/llama-server"
echo "  - ${OUT_DIR}/build/bin/llama-completion"
echo "  - ${OUT_DIR}/build/bin/llama-bench"
echo "  - ${OUT_DIR}/build/bin/llama-quantize"
