# PR: `llama-moe-cache`: Add Zero-Copy HugePage Tier-2 Host-RAM Block Cache with O(1) 8-Class Decayed-CRF + Admission Filtering (`LLAMA_MOE_RAM_CACHE_MIB`)

## Motivation

When serving large MoE models that exceed host RAM (e.g., 552B DeepSeek-V4.1, 2.8T Kimi-K3.1-Pro) on a single GPU + 64–256 GB host RAM + NVMe SSD:
- Plain Linux `mmap` utilizes host RAM via the OS page cache, but stalls severely under multi-threaded 4 KiB page-fault lock contention (`~0.26–0.46 tok/s` on 2.8T Kimi even on a `6.36 GB/s` local NVMe).
- `LLAMA_MOE_CACHE_DIRECT_IO=1` (`O_DIRECT` / `F_NOCACHE`) eliminates page-fault lock contention and saturates NVMe bandwidth, **but bypasses 100% of host RAM**, forcing every Tier-1 VRAM miss all the way back to SSD.

## Summary of Changes (`src/llama-moe-cache.cpp` only)

This PR adds an opt-in, lock-free **Tier-2 Host-RAM Block Cache** (`geotier_ram_block_cache`) directly inside `moe_cache_reader`, controlled by `LLAMA_MOE_RAM_CACHE_MIB=<N>` (zero behavior change when unset):

1. **Zero-Copy Pinned / Pre-Faulted HugePage Backing**:
   - Attempts discrete-GPU pinned host memory (`ggml_backend_dev_host_buffer_type` / `CUDA_Host`, configurable via `LLAMA_MOE_RAM_CACHE_PINNED=1|0`) so Tier-2 hits issue **zero-`memcpy` direct async GPU DMA** (`ggml_backend_tensor_set_async`), race-free via `copy()`'s per-layer backend sync and `cur_gen` pinning.
   - Falls back cleanly to 2 MiB-aligned memory with `madvise(..., MADV_HUGEPAGE)` on Linux and 8-thread startup pre-faulting (eliminating millions of single-threaded runtime minor page faults), coalescing contiguous hits into `moe_cache_reader`'s existing pinned 2 MiB DMA slots.
2. **Adaptive Block Granularity**:
   - Auto-selects `256 KiB` blocks for `< 16 GiB` caches (30B–100B MoEs) and `2 MiB` blocks for `>= 16 GiB` caches (500B–2.8T MoEs, `8×` fewer hash lookups and zero NVMe read fragmentation), overridable via `LLAMA_MOE_RAM_CACHE_BLOCK_KIB=256|512|1024|2048`.
3. **O(1) 8-Class Decayed-CRF + Admission Filtering (`LLAMA_MOE_RAM_CACHE_POLICY=crf_admit|crf|lru`, default `crf_admit`)**:
   - At tight commodity RAM ratios (6%–20% of model size), plain LRU suffers severe scan thrashing from one-hit-wonder experts.
   - 8 segregated LRU frequency classes (`score = score * 2^(-dt/half_life) + 1`, `half_life=512` upload ticks) with ghost frequency retention and admission filtering (`crf_admit`) strictly dominates LRU at every tested capacity while maintaining 100% bit-exact outputs.
4. **Prefill-Bypass Guard**:
   - Automatically skips admitting massive prompt sweeps (`> 25%` of Tier-2 capacity) so long prefills never evict hot decode experts.

## Benchmarks (100% Bit-Exact Output Parity Verified)

### `Qwen3-30B-A3B` (`7.58 GiB`, real `F_NOCACHE` NVMe, `256 MiB` Tier-1 VRAM, 1,024 coding tokens)
| Tier-2 RAM (% Model) | Plain `LRU` Hit / NVMe | **`crf_admit` Hit / NVMe** | Hit Gain | NVMe Savings vs AR (`325 MiB/tok`) |
|---|---:|---:|---:|---:|
| 10% (`768 MiB`) | `19.80%` / `107.26 MiB/tok` | **`39.95%` / `82.61 MiB/tok`** | **`2.02×`** | `3.93×` |
| 15% (`1152 MiB`) | `42.71%` / `78.09 MiB/tok` | **`52.72%` / `65.97 MiB/tok`** | `+10.01%` | `4.93×` |
| 20% (`1536 MiB`) | `56.41%` / `60.57 MiB/tok` | **`62.90%` / `52.54 MiB/tok`** | `+6.49%` | `6.19×` |
| 33% (`2560 MiB`) | `73.91%` / `37.76 MiB/tok` | **`78.95%` / `31.11 MiB/tok`** | `+5.04%` | `10.45×` |
| 50% (`3840 MiB`, LRU) | `88.85%` / `17.25 MiB/tok` | — | — | **`18.84×`** |

### Live 2.8T `Kimi-K3.1-Pro-E8G2` (`727.3 GB`) on Single Blackwell GPUs (`O_DIRECT` Local NVMe)
- **Tight 6.05% RAM (`44 GiB`, 1× RTX 5090)**: Plain `LRU` `13.64%` hit (`1,140.9 GiB` NVMe) vs **`crf_admit` `27.24%` hit (`2.00×` LRU!)**, saving **`362 GiB` (`-27.5%`)** NVMe traffic (`2.279 tok/s` peak, `60/60` acc).
- **Zero-Copy `CUDA_Host` + `2 MiB` Blocks (1× RTX PRO 6000 Blackwell, `3.77 GB/s` 4T NVMe, 6 coding turns / 368 tok, 100% bit-exact `323/382` acc)**:
  - Strict 32 GB RTX 5090 VRAM cap (`T1=1.5 GiB`): `0 GiB` T2 **`1.862 tok/s`** (`5.65 GiB/tok` NVMe) → `96 GiB` T2 **`2.305 tok/s` / `3.156` peak** (`34.93%` hit, `3.72 GiB/tok`) → `136 GiB` T2 **`2.616 tok/s` / `3.211` peak** (`41.08%` hit, `3.38 GiB/tok`, `-838 GiB` NVMe!).
  - Full 96 GB Blackwell (`60 GiB` T1 + `136 GiB` T2 Zero-Copy `2 MiB`): **`60.14%` T1 + `26.51%` T2 hit**, cutting NVMe **`2.06×`** (`2,080.6 → 1,008.5 GiB`, `2.74 GiB/tok`) and reaching **`4.947 tok/s` peak / `3.454 tok/s` warm / `2.766 tok/s` agg** (`62/62` = `100%` warm edit acc).

## Full Technical Report & Artifacts
- Zenodo v7.0 Preprint & Logs: https://zenodo.org/records/25445793
- 2.8T Kimi-K3.1-Pro-E8G2 Weights & Runtime: https://huggingface.co/LuminaryAnalytics/Kimi-K3.1-Pro-E8G2-GGUF
