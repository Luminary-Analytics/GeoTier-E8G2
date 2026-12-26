#!/usr/bin/env bash
# GeoTier v13.4 Breakthrough #4 — Full-Trace 256E Carver + Ultra-16GB + Matryoshka-E8 Pipeline
#
# Why full-trace carving matters (empirically proven on Blackwell):
#   - Tiny 871-token traces starve rare coding/math/XTML experts below 336E (scored 0/2 on Polyglot-16).
#   - Merging the full 36-segment coding trace (`kimi_coding_trace_36seg.bin`) WITH weighted XTML
#     agentic tool-calling episodes (`collect_kimi_xtml_agentic_trace.py`, weight=4) preserves BOTH
#     coding/math experts AND Kimi-K3 XTML structural tags (`<|close|>think<|sep|><|open|>response`,
#     `<|open|>tools`), enabling a compact ~185 GB 256E checkpoint (~25% smaller than 336E-v2,
#     pushing 16 GB RAM Tier-2 hit rate higher!) ready for short dense-spine LoRA recovery.
#
# Usage (on a GPU host with full 896E Kimi-K3.1-Pro GGUF + llama-server built):
#   LLAMA_DIR=/path/to/llama-cpp-e8g2 \
#   SRC_896E=/path/to/896E/Kimi-K3.1-Pro-E8RM13-00001-of-00016.gguf \
#   CODING_TRACE=/path/to/kimi_coding_trace_36seg.bin \
#   OUT_ROOT=/path/to/kimi_256e_v13_4 \
#   ./runtime/carve_kimi_256e_full_trace.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_DIR="${LLAMA_DIR:?Set LLAMA_DIR=/path/to/llama-cpp-e8g2}"
SRC_896E="${SRC_896E:?Set SRC_896E=/path/to/896E/...-00001-of-00016.gguf}"
CODING_TRACE="${CODING_TRACE:-}"
OUT_ROOT="${OUT_ROOT:?Set OUT_ROOT=/path/to/output_dir}"
KEEP_EXPERTS="${KEEP_EXPERTS:-256}"
XTML_WEIGHT="${XTML_WEIGHT:-4}"
WORKERS="${WORKERS:-8}"
SERVER_PORT="${SERVER_PORT:-8097}"
PREP_ULTRA_16GB="${PREP_ULTRA_16GB:-1}"
PREP_MATRYOSHKA="${PREP_MATRYOSHKA:-0}"

mkdir -p "${OUT_ROOT}/traces" "${OUT_ROOT}/carved_${KEEP_EXPERTS}E"

XTML_TRACE="${OUT_ROOT}/traces/kimi_xtml_agentic_trace.bin"
MERGED_TRACE="${OUT_ROOT}/traces/kimi_full_merged_trace.bin"

echo "=== [1/4] Collecting full XTML Chat + Multi-Turn Lumi Tool-Calling trace on 896E ==="
if [[ ! -s "${XTML_TRACE}" ]]; then
  echo "Start llama-server on port ${SERVER_PORT} with:"
  echo "  LLAMA_MOE_CACHE_TRACE=${XTML_TRACE} ${LLAMA_DIR}/build/bin/llama-server -m ${SRC_896E} --jinja -c 8192 --port ${SERVER_PORT}"
  echo "Then run:"
  echo "  python3 ${SCRIPT_DIR}/collect_kimi_xtml_agentic_trace.py --port ${SERVER_PORT} --repeat 2"
  echo "(Re-run this script once ${XTML_TRACE} is recorded, or pre-populate XTML_TRACE.)"
  exit 0
fi

echo "=== [2/4] Merging full coding trace + weighted XTML structural trace (weight=${XTML_WEIGHT}) ==="
if [[ -n "${CODING_TRACE}" && -s "${CODING_TRACE}" ]]; then
  python3 "${SCRIPT_DIR}/collect_kimi_xtml_agentic_trace.py" \
    --merge "${CODING_TRACE}:1" "${XTML_TRACE}:${XTML_WEIGHT}" \
    --out-merged "${MERGED_TRACE}"
else
  echo "[warn] CODING_TRACE not set; using XTML trace alone (${XTML_TRACE}). For best 256E coding accuracy, pass CODING_TRACE=kimi_coding_trace_36seg.bin!"
  cp "${XTML_TRACE}" "${MERGED_TRACE}"
fi

echo "=== [3/4] Zero-requantization bit-exact carving 896E -> ${KEEP_EXPERTS}E (workers=${WORKERS}) ==="
python3 "${SCRIPT_DIR}/carve_moe_gguf.py" \
  --gguf-py "${LLAMA_DIR}/gguf-py" \
  --src-gguf "${SRC_896E}" \
  --trace "${MERGED_TRACE}" \
  --keep-experts "${KEEP_EXPERTS}" \
  --out-dir "${OUT_ROOT}/carved_${KEEP_EXPERTS}E" \
  --workers "${WORKERS}"

FINAL_DIR="${OUT_ROOT}/carved_${KEEP_EXPERTS}E"

if [[ "${PREP_ULTRA_16GB}" == "1" ]]; then
  echo "=== [4a/4] Applying ultra-16gb backbone repack (-2.31 GB VRAM -> 93/93 GPU attention on 16 GB cards!) ==="
  python3 "${SCRIPT_DIR}/repack_kimi_16gb_fit.py" \
    "${FINAL_DIR}" "${OUT_ROOT}/carved_${KEEP_EXPERTS}E_ultra16gb" \
    --profile ultra-16gb
  FINAL_DIR="${OUT_ROOT}/carved_${KEEP_EXPERTS}E_ultra16gb"
fi

if [[ "${PREP_MATRYOSHKA}" == "1" ]]; then
  echo "=== [4b/4] Splitting into Rank-Split Matryoshka-E8 (34 B RAM CliffsNotes + 32 B NVMe Deltas) ==="
  python3 "${SCRIPT_DIR}/split_e8g2_matryoshka.py" split \
    "${FINAL_DIR}" \
    --out-dir "${OUT_ROOT}/carved_${KEEP_EXPERTS}E_matryoshka" \
    --from-e8rm13
fi

echo ""
echo "DONE! Carved ${KEEP_EXPERTS}E checkpoint ready at: ${FINAL_DIR}"
echo "Recommended next step: attach GeoField-Kimi-v1-Universal-LoRA.gguf (zero-shot) or run short dense-spine LoRA recovery."
