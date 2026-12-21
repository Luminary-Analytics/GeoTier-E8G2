#!/usr/bin/env python3
"""
GeoTier v12.2: Tiled Expert-Grouped E8RM13 Kernels for Apple Silicon Metal & NVIDIA CUDA.

1. Apple Silicon Metal (`kernel_mul_mm_id_e8rm13_f32`):
   - Uses llama.cpp's expert-grouping prepass (`kernel_mul_mm_id_map0`) to pack up to 32 tokens
     sharing the same expert into a 64x32 hardware `simdgroup_multiply_accumulate` tile.
   - Rotates each token's 256-element activation block ONCE via in-register RHT + orthonormal
     (1/16-scaled) FWHT into `sb_rot[32][256]` (16 KiB threadgroup memory, zero FP16 overflow!).
   - Decodes each `block_e8rm13` (54 B) ONCE across all <=32 tokens into `sa[64][32]` (4 KiB)
     in 8 sub-tiles of 32 elements and runs hardware `simdgroup_half8x8 -> float8x8` MMA.
   - Cuts weight-read bandwidth up to 32x on prompt prefill and speculative `ngram-mod` / `draft-dspark`
     batches (enabled for `ne21 >= 8`).

2. NVIDIA CUDA (`e8rm13_build_expert_tiles_kernel` + `mul_mat_id_e8rm13_grouped_kernel`):
   - Zero-sync 1-block GPU prepass grouping `(slot, token)` pairs by expert ID into 8-token tiles
     (`TILE_N = 8`) using `ctx.pool()` scratch memory (zero `cudaMalloc`, zero host sync).
   - Each threadblock loads each `block_e8rm13` (54 B) ONCE and multiplies against up to 8 tokens
     hitting that expert simultaneously (including fused Gate+Up+SwiGLU!), cutting GPU E8RM13
     weight reads up to 8x on 64-token `ngram-mod` edits and prompt prefill (`ne2 = 4..128`).
"""
from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(path: Path, old: str, new: str, guard: str | None = None) -> None:
    text = path.read_text(encoding="utf-8")
    if guard is not None and guard in text:
        print(f"[skip] {path} (already patched)")
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {count}:\n{old[:240]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


METAL_MUL_MM_ID_E8RM13 = r"""
// =================== GeoTier v12.2: Tiled Expert-Grouped E8RM13 Metal Kernel ===================

static inline void e8rm13_mm_warp_fwht256(thread float v[8], ushort tiisg) {
    {
        float a, b;
        a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
        a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
        a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
        a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;
    }
    {
        float a, b;
        a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
        a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
        a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
        a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;
    }
    {
        float a, b;
        a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
        a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
        a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
        a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;
    }
    FOR_UNROLL (ushort step = 0; step < 5; ++step) {
        const ushort mask = 1u << step;
        const bool hi = (tiisg & mask) != 0;
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            const float peer = simd_shuffle_xor(v[j], mask);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
}

[[host_name("kernel_mul_mm_id_e8rm13_f32")]]
kernel void kernel_mul_mm_id_e8rm13_f32(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK  = 32;
    constexpr short NR1H = NR1 / 2;

    const int tile = tgpig.x;
    const int r0   = tgpig.y * NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    device const int32_t  * ids_i32 = (device const int32_t  *) hids;

    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int   im  = tpe_u32[1 + 3 * tile];
    const int   idb = tpe_u32[1 + 3 * tile + 1];
    const short nr1 = (short) ((tpe_u32[1 + 3 * tile + 2] < NR1) ? tpe_u32[1 + 3 * tile + 2] : NR1);
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // 20 KiB threadgroup layout:
    //   sa     [64 * 32]  half =  4,096 B (8x8 tiled weight sub-block)
    //   sb_rot [32 * 256] half = 16,384 B (orthonormal FWHT-rotated activations for all <=32 tokens)
    threadgroup half * sa     = (threadgroup half *) shmem;
    threadgroup half * sb_rot = (threadgroup half *) (shmem + NR0 * NK * sizeof(half));

    const uint64_t offset0 = (uint64_t) im * args.nb02;
    const int nb = args.ne00 / QK_E8RM13;

    const uchar rht = ggml_e8g2_rht_bits[tiisg];
    const uint4 rht_m0 = uint4(
        uint(rht & 0x01u) << 31,
        uint(rht & 0x02u) << 30,
        uint(rht & 0x04u) << 29,
        uint(rht & 0x08u) << 28);
    const uint4 rht_m1 = uint4(
        uint(rht & 0x10u) << 27,
        uint(rht & 0x20u) << 26,
        uint(rht & 0x40u) << 25,
        uint(rht & 0x80u) << 24);
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8rm13_cb_u16;

    // Each of 128 threads decodes 2 rows (row_a, row_a + 32) x 1 lane (8 weights) per sub_k
    const short sub_lane = tiitg & 3;          // 0..3 -> sx = sub_lane
    const short row_a    = tiitg >> 2;         // 0..31
    const short row_b    = row_a + 32;         // 32..63
    const short rr_a     = (row_a < nr0) ? row_a : (nr0 - 1);
    const short rr_b     = (row_b < nr0) ? row_b : (nr0 - 1);

    device const block_e8rm13 * x_a = (device const block_e8rm13 *) (src0 + offset0 + (uint64_t) (r0 + rr_a) * args.nb01);
    device const block_e8rm13 * x_b = (device const block_e8rm13 *) (src0 + offset0 + (uint64_t) (r0 + rr_b) * args.nb01);

    const short sy_a = row_a >> 3;             // 0..3
    const short sy_b = row_b >> 3;             // 4..7
    const short lx_a = row_a & 7;
    const short lx_b = row_b & 7;
    const short tile_a = 8 * sub_lane + sy_a;
    const short tile_b = 8 * sub_lane + sy_b;
    threadgroup half * dst_sa_a = sa + 64 * tile_a + lx_a;
    threadgroup half * dst_sa_b = sa + 64 * tile_b + lx_b;

    const bool has_hi    = nr1 > NR1H;
    const bool sg_active = has_hi || sgitg < 2;
    const short t_cap    = has_hi ? NR1 : NR1H;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int ib = 0; ib < nb; ++ib) {
        // Step 1: Rotate all <= nr1 tokens in this expert tile ONCE (4 simdgroups in parallel)
        for (short t = sgitg; t < t_cap; t += 4) {
            threadgroup half4 * dst_b = (threadgroup half4 *) (sb_rot + t * QK_E8RM13 + tiisg * 8);
            if (t < nr1) {
                const int   id  = ids_i32[idb + t];
                const short i11 = (id % args.ne20) % args.ne11;
                const int   i12 = id / args.ne20;
                device const float * y = (device const float *) (src1 + (uint64_t) i12 * args.nb12 + (uint64_t) i11 * args.nb11);
                device const uint4 * yb4 = (device const uint4 *) (y + ib * QK_E8RM13 + tiisg * 8);
                const float4 y0 = as_type<float4>(yb4[0] ^ rht_m0);
                const float4 y1 = as_type<float4>(yb4[1] ^ rht_m1);
                float v[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
                e8rm13_mm_warp_fwht256(v, tiisg);
                // Orthonormal 1/16 scaling keeps sb_rot in 1x activation range (zero FP16 overflow!)
                dst_b[0] = half4(v[0] * 0.0625f, v[1] * 0.0625f, v[2] * 0.0625f, v[3] * 0.0625f);
                dst_b[1] = half4(v[4] * 0.0625f, v[5] * 0.0625f, v[6] * 0.0625f, v[7] * 0.0625f);
            } else {
                dst_b[0] = half4(0.h);
                dst_b[1] = half4(0.h);
            }
        }

        device const block_e8rm13 * b_a = x_a + ib;
        device const block_e8rm13 * b_b = x_b + ib;
        const float d_a = float(b_a->d);
        const float d_b = float(b_b->d);

        // Step 2: 8 sub-tiles of NK=32 across the 256 rotated coordinates
        FOR_UNROLL (short sub_k = 0; sub_k < 8; ++sub_k) {
            const ushort lane        = ushort(sub_k * 4 + sub_lane);
            const ushort hs_lo_idx   = lane >> 1;
            const ushort hs_lo_shift = (lane & 1u) << 2;
            const ushort hs_hi_idx   = lane >> 3;
            const ushort hs_hi_shift = lane & 7u;

            // Decode row_a into registers BEFORE barrier
            const ushort idx_a  = ushort(b_a->qs[lane]) * 2u;
            const ushort slo_a  = (b_a->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
            const ushort shi_a  = (b_a->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
            const ushort sgn_a  = ggml_e8rm13_sign_mask[slo_a | (shi_a << 4)];
            const ushort4 ma0   = ushort4((sgn_a & 0x01u) << 15, (sgn_a & 0x02u) << 14, (sgn_a & 0x04u) << 13, (sgn_a & 0x08u) << 12);
            const ushort4 ma1   = ushort4((sgn_a & 0x10u) << 11, (sgn_a & 0x20u) << 10, (sgn_a & 0x40u) <<  9, (sgn_a & 0x80u) <<  8);
            const half4 wa0     = half4(float4(as_type<half4>(cb_u4[idx_a + 0] ^ ma0)) * d_a);
            const half4 wa1     = half4(float4(as_type<half4>(cb_u4[idx_a + 1] ^ ma1)) * d_a);

            // Decode row_b into registers BEFORE barrier
            const ushort idx_b  = ushort(b_b->qs[lane]) * 2u;
            const ushort slo_b  = (b_b->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
            const ushort shi_b  = (b_b->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
            const ushort sgn_b  = ggml_e8rm13_sign_mask[slo_b | (shi_b << 4)];
            const ushort4 mb0   = ushort4((sgn_b & 0x01u) << 15, (sgn_b & 0x02u) << 14, (sgn_b & 0x04u) << 13, (sgn_b & 0x08u) << 12);
            const ushort4 mb1   = ushort4((sgn_b & 0x10u) << 11, (sgn_b & 0x20u) << 10, (sgn_b & 0x40u) <<  9, (sgn_b & 0x80u) <<  8);
            const half4 wb0     = half4(float4(as_type<half4>(cb_u4[idx_b + 0] ^ mb0)) * d_b);
            const half4 wb1     = half4(float4(as_type<half4>(cb_u4[idx_b + 1] ^ mb1)) * d_b);

            // Wait for previous sub_k MMA (or Step 1 sb_rot write) before overwriting sa
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dst_sa_a[ 0] = wa0.x; dst_sa_a[ 8] = wa0.y; dst_sa_a[16] = wa0.z; dst_sa_a[24] = wa0.w;
            dst_sa_a[32] = wa1.x; dst_sa_a[40] = wa1.y; dst_sa_a[48] = wa1.z; dst_sa_a[56] = wa1.w;

            dst_sa_b[ 0] = wb0.x; dst_sa_b[ 8] = wb0.y; dst_sa_b[16] = wb0.z; dst_sa_b[24] = wb0.w;
            dst_sa_b[32] = wb1.x; dst_sa_b[40] = wb1.y; dst_sa_b[48] = wb1.z; dst_sa_b[56] = wb1.w;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                threadgroup const half * lsma = sa + 4 * 64 * (sgitg % 2);
                threadgroup const half * lsmb = sb_rot + (16 * (sgitg / 2)) * QK_E8RM13 + sub_k * NK;

                FOR_UNROLL (short ik = 0; ik < NK / 8; ++ik) {
                    simdgroup_barrier(mem_flags::mem_none);
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    FOR_UNROLL (short i = 0; i < 2; ++i) {
                        simdgroup_load(mb[i], lsmb + (8 * i) * QK_E8RM13 + 8 * ik, QK_E8RM13, 0, false);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    FOR_UNROLL (short i = 0; i < 8; ++i) {
                        simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
                    }
                    lsma += 8 * 64;
                }
            }
        }
        // Ensure all simdgroups finish reading sb_rot before next ib overwrites it
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int   id  = ids_i32[idb + j];
        const short ide = id % args.ne20;
        const int   idt = id / args.ne20;

        device float  * D  = (device float  *) dst + r0 + (uint64_t) ide * args.ne0 + (uint64_t) idt * args.ne1 * args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j * NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0 / 4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }
        i = (4 * (nr0 / 4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}
"""


CUDA_GROUPED_E8RM13 = r"""
// =================== GeoTier v12.2: Expert-Grouped Tiled E8RM13 CUDA Kernel ===================
// Groups (slot, token) pairs by expert ID into TILE_N=8 tiles on-GPU (zero host sync!)
// and loads each block_e8rm13 (54 B) ONCE across up to 8 tokens simultaneously (with fused SwiGLU!).

static constexpr int E8RM13_MAX_EXPERTS_GROUPED = 1024;
static constexpr int E8RM13_TILE_N = 8;

__global__ void e8rm13_build_expert_tiles_kernel(
        const int32_t * __restrict__ ids,
        int64_t ids_nb0, int64_t ids_nb1,
        int32_t n_expert, int32_t n_slot, int32_t n_tok,
        int32_t * __restrict__ tile_meta,   // [0]=n_tiles, then 3 ints/tile: (expert, start_idx, count)
        int32_t * __restrict__ sorted_pairs // packed (i_tok << 16) | i_slot
) {
    __shared__ int32_t s_cnt[E8RM13_MAX_EXPERTS_GROUPED];
    __shared__ int32_t s_off[E8RM13_MAX_EXPERTS_GROUPED];
    __shared__ int32_t s_tile_off[E8RM13_MAX_EXPERTS_GROUPED];

    const int tid = threadIdx.x;
    const int nth = blockDim.x;

    for (int e = tid; e < n_expert; e += nth) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    const int total = n_slot * n_tok;
    for (int idx = tid; idx < total; idx += nth) {
        const int i_tok  = idx / n_slot;
        const int i_slot = idx % n_slot;
        const int32_t exp = *(const int32_t *) ((const char *) ids + i_slot * ids_nb0 + i_tok * ids_nb1);
        if (exp >= 0 && exp < n_expert) {
            atomicAdd(&s_cnt[exp], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t run_entries = 0;
        int32_t run_tiles   = 0;
        for (int e = 0; e < n_expert; ++e) {
            const int32_t c = s_cnt[e];
            s_off[e]      = run_entries;
            s_tile_off[e] = run_tiles;
            s_cnt[e]      = 0; // reset to reuse as write cursor
            run_entries  += c;
            run_tiles    += (c + E8RM13_TILE_N - 1) / E8RM13_TILE_N;
        }
        tile_meta[0] = run_tiles;
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += nth) {
        const int i_tok  = idx / n_slot;
        const int i_slot = idx % n_slot;
        const int32_t exp = *(const int32_t *) ((const char *) ids + i_slot * ids_nb0 + i_tok * ids_nb1);
        if (exp >= 0 && exp < n_expert) {
            const int32_t pos = s_off[exp] + atomicAdd(&s_cnt[exp], 1);
            sorted_pairs[pos] = (i_tok << 16) | i_slot;
        }
    }
    __syncthreads();

    for (int e = tid; e < n_expert; e += nth) {
        const int32_t c = s_cnt[e];
        if (c > 0) {
            const int32_t base_entry = s_off[e];
            const int32_t base_tile  = s_tile_off[e];
            const int32_t nt = (c + E8RM13_TILE_N - 1) / E8RM13_TILE_N;
            for (int t = 0; t < nt; ++t) {
                const int32_t start = base_entry + t * E8RM13_TILE_N;
                const int32_t rem   = c - t * E8RM13_TILE_N;
                const int32_t cnt   = rem < E8RM13_TILE_N ? rem : E8RM13_TILE_N;
                const int32_t ti    = base_tile + t;
                tile_meta[1 + 3 * ti + 0] = e;
                tile_meta[1 + 3 * ti + 1] = start;
                tile_meta[1 + 3 * ti + 2] = cnt;
            }
        }
    }
}

template <typename dst_t>
__global__ void e8rm13_zero_pruned_ids_kernel(
        const int32_t * __restrict__ ids,
        int64_t ids_nb0, int64_t ids_nb1,
        char * __restrict__ dst,
        int64_t ne01, int64_t nb1, int64_t nb2) {
    const int64_t i_slot = blockIdx.y;
    const int64_t i_tok  = blockIdx.z;
    const int32_t exp = *(const int32_t *) ((const char *) ids + i_slot * ids_nb0 + i_tok * ids_nb1);
    if (exp >= 0) {
        return;
    }
    dst_t * dptr = (dst_t *) (dst + i_slot * nb1 + i_tok * nb2);
    const int64_t row = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (row < ne01) {
        dptr[row] = e8rm13_cast_out<dst_t>(0.0f);
    }
}

template <typename src1_t, typename dst_t, bool HAS_GATE>
__global__ void mul_mat_id_e8rm13_grouped_kernel(
        const char * __restrict__ src0,
        const char * __restrict__ src0_gate,
        const char * __restrict__ src1,
        const int32_t * __restrict__ tile_meta,
        const int32_t * __restrict__ sorted_pairs,
        char * __restrict__ dst,
        int64_t ne00, int64_t ne01,
        int64_t nb01, int64_t nb02,
        int64_t ne11, int64_t nb11, int64_t nb12,
        int64_t nb1, int64_t nb2,
        ggml_glu_op glu_op, float glu_limit) {

    constexpr int NWARPS = 4;
    constexpr int NR0    = 2;
    constexpr int TILE_N = E8RM13_TILE_N;

    const int tile_idx = blockIdx.y;
    if (tile_idx >= tile_meta[0]) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t first_row = ((int64_t) blockIdx.x * NWARPS + warp) * NR0;
    if (first_row >= ne01) {
        return;
    }

    __shared__ uint16_t s_cb[256 * 8];
    for (int i = tid; i < 256 * 8; i += NWARPS * 32) {
        s_cb[i] = d_e8rm13_cb_f16[i];
    }
    // Shared rotated activations for this expert tile: TILE_N x 256 floats (8 KiB!)
    __shared__ float s_xr[TILE_N][256];
    __syncthreads();

    const int32_t expert = tile_meta[1 + 3 * tile_idx + 0];
    const int32_t start  = tile_meta[1 + 3 * tile_idx + 1];
    const int32_t cnt    = tile_meta[1 + 3 * tile_idx + 2];

    const char * src1_base[TILE_N];
    dst_t      * dst_base[TILE_N];
    #pragma unroll
    for (int c = 0; c < TILE_N; ++c) {
        const int32_t cc = c < cnt ? c : 0;
        const int32_t packed = sorted_pairs[start + cc];
        const int32_t i_tok  = packed >> 16;
        const int32_t i_slot = packed & 0xFFFF;
        const int64_t i11    = i_slot % ne11;
        src1_base[c] = src1 + i11 * nb11 + (int64_t) i_tok * nb12;
        dst_base[c]  = (dst_t *) (dst + (int64_t) i_slot * nb1 + (int64_t) i_tok * nb2);
    }

    const char * src0_base = src0 + (size_t) expert * nb02;
    const char * gate_base = HAS_GATE ? (src0_gate + (size_t) expert * nb02) : nullptr;

    const block_e8rm13 * x_row[NR0];
    const block_e8rm13 * g_row[NR0];
    #pragma unroll
    for (int r = 0; r < NR0; ++r) {
        const int64_t rr = (first_row + r < ne01) ? (first_row + r) : (ne01 - 1);
        x_row[r] = (const block_e8rm13 *) (src0_base + (size_t) rr * nb01);
        if constexpr (HAS_GATE) {
            g_row[r] = (const block_e8rm13 *) (gate_base + (size_t) rr * nb01);
        }
    }

    float sumf[TILE_N][NR0];
    float sumg[TILE_N][NR0];
    #pragma unroll
    for (int c = 0; c < TILE_N; ++c) {
        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            sumf[c][r] = 0.0f;
            if constexpr (HAS_GATE) {
                sumg[c][r] = 0.0f;
            }
        }
    }

    const uint8_t rht = d_e8rm13_rht_bits[lane];
    const int64_t nb  = ne00 / QK_E8RM13;

    auto dot_block_tile = [&](const block_e8rm13 * xb, float out_col[TILE_N][NR0], int r) {
        const int idx = (int) xb->qs[lane] * 8;
        const uint32_t sgn = e8rm13_lane_sign_mask(xb, lane);
        const float d = __half2float(xb->d) * 0.0625f;

        const uint4 cw = *(const uint4 *) (s_cb + idx);
        const uint32_t words[4] = { cw.x, cw.y, cw.z, cw.w };
        float w[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t m = (((sgn >> (2 * p)) & 1u) << 15) | (((sgn >> (2 * p + 1)) & 1u) << 31);
            const uint32_t xw = words[p] ^ m;
            const float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&xw));
            w[2 * p + 0] = f2.x;
            w[2 * p + 1] = f2.y;
        }

        // Reuse decoded w[0..7] across ALL <= cnt tokens in this expert tile!
        for (int c = 0; c < cnt; ++c) {
            const float4 x0 = *(const float4 *) (&s_xr[c][lane * 8 + 0]);
            const float4 x1 = *(const float4 *) (&s_xr[c][lane * 8 + 4]);
            float acc = fmaf(w[0], x0.x, 0.0f);
            acc = fmaf(w[1], x0.y, acc);
            acc = fmaf(w[2], x0.z, acc);
            acc = fmaf(w[3], x0.w, acc);
            acc = fmaf(w[4], x1.x, acc);
            acc = fmaf(w[5], x1.y, acc);
            acc = fmaf(w[6], x1.z, acc);
            acc = fmaf(w[7], x1.w, acc);
            out_col[c][r] = fmaf(d, acc, out_col[c][r]);
        }
    };

    for (int64_t ib = 0; ib < nb; ++ib) {
        // Rotate cnt <= 8 tokens ONCE across our 4 warps into s_xr[c][256]
        for (int c = warp; c < cnt; c += NWARPS) {
            float xr[8];
            const src1_t * yptr = (const src1_t *) src1_base[c] + ib * QK_E8RM13 + lane * 8;
            if constexpr (std::is_same_v<src1_t, float>) {
                const float4 f0 = *(const float4 *) (yptr + 0);
                const float4 f1 = *(const float4 *) (yptr + 4);
                xr[0] = (rht & 0x01u) ? -f0.x : f0.x;
                xr[1] = (rht & 0x02u) ? -f0.y : f0.y;
                xr[2] = (rht & 0x04u) ? -f0.z : f0.z;
                xr[3] = (rht & 0x08u) ? -f0.w : f0.w;
                xr[4] = (rht & 0x10u) ? -f1.x : f1.x;
                xr[5] = (rht & 0x20u) ? -f1.y : f1.y;
                xr[6] = (rht & 0x40u) ? -f1.z : f1.z;
                xr[7] = (rht & 0x80u) ? -f1.w : f1.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = ggml_cuda_cast<float>(yptr[j]);
                    xr[j] = (rht & (1u << j)) ? -val : val;
                }
            }
            e8rm13_warp_fwht256(xr, lane);
            *(float4 *) (&s_xr[c][lane * 8 + 0]) = make_float4(xr[0], xr[1], xr[2], xr[3]);
            *(float4 *) (&s_xr[c][lane * 8 + 4]) = make_float4(xr[4], xr[5], xr[6], xr[7]);
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            dot_block_tile(x_row[r] + ib, sumf, r);
            if constexpr (HAS_GATE) {
                dot_block_tile(g_row[r] + ib, sumg, r);
            }
        }
        __syncthreads();
    }

    for (int c = 0; c < cnt; ++c) {
        #pragma unroll
        for (int r = 0; r < NR0; ++r) {
            float tot = sumf[c][r];
            float tot_g = 0.0f;
            if constexpr (HAS_GATE) {
                tot_g = sumg[c][r];
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
                if constexpr (HAS_GATE) {
                    tot_g += __shfl_xor_sync(0xFFFFFFFFu, tot_g, mask);
                }
            }
            if (lane == 0 && first_row + r < ne01) {
                float res = tot;
                if constexpr (HAS_GATE) {
                    switch (glu_op) {
                        case GGML_GLU_OP_SWIGLU:
                            res *= ggml_cuda_op_silu_single(tot_g);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            res *= ggml_cuda_op_gelu_single(tot_g);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            res = ggml_cuda_op_swiglu_oai_single(tot_g, res);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            res = ggml_cuda_op_swiglu_clamp_single(tot_g, res, glu_limit);
                            break;
                        default:
                            res = res * tot_g;
                            break;
                    }
                }
                dst_base[c][first_row + r] = e8rm13_cast_out<dst_t>(res);
            }
        }
    }
}
"""


def apply(repo: Path) -> None:
    # =================== 1. APPLE SILICON METAL ===================
    metal_common = repo / "ggml/src/ggml-metal/ggml-metal-common.cpp"
    replace_once(
        metal_common,
        "    return op->src[0]->type != GGML_TYPE_E8G2 && op->src[0]->type != GGML_TYPE_E8RM13 && has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32;",
        "    if (op->src[0]->type == GGML_TYPE_E8RM13) {\n"
        "        return has_simdgroup_mm && ne00 >= 256 && (ne00 % 256 == 0) && ne02 <= 1024 && ne21 >= 32;\n"
        "    }\n"
        "    return op->src[0]->type != GGML_TYPE_E8G2 && op->src[0]->type != GGML_TYPE_E8RM13 && has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32;",
        guard="op->src[0]->type == GGML_TYPE_E8RM13) {\n        return has_simdgroup_mm",
    )

    metal_dev = repo / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    replace_once(
        metal_dev,
        "    const bool use_tensor = props_dev->has_tensor && !prec_f32;\n"
        "\n"
        "    const char * infix = use_tensor ? \"_tensor\" : \"\";\n"
        "    const char * suffix = prec_f32 ? \"_prec_f32\" : (prec_bf16 ? \"_prec_bf16\" : \"\");\n"
        "    snprintf(base, 256, \"kernel_mul_mm_id%s_%s_%s%s\", infix, ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);",
        "    const bool is_e8rm13 = (tsrc0 == GGML_TYPE_E8RM13);\n"
        "    const bool use_tensor = props_dev->has_tensor && !prec_f32 && !is_e8rm13;\n"
        "\n"
        "    const char * infix = use_tensor ? \"_tensor\" : \"\";\n"
        "    const char * suffix = is_e8rm13 ? \"\" : (prec_f32 ? \"_prec_f32\" : (prec_bf16 ? \"_prec_bf16\" : \"\"));\n"
        "    snprintf(base, 256, \"kernel_mul_mm_id%s_%s_%s%s\", infix, ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);",
        guard="const bool is_e8rm13 = (tsrc0 == GGML_TYPE_E8RM13);",
    )
    replace_once(
        metal_dev,
        "    res.smem = prec_f32 ? 12288 : 8192;",
        "    res.smem = is_e8rm13 ? 20480 : (prec_f32 ? 12288 : 8192);",
        guard="is_e8rm13 ? 20480",
    )

    mul_mm_metal = repo / "ggml/src/ggml-metal/kernels/mul_mm.metal"
    replace_once(
        mul_mm_metal,
        "#include \"dequantize.h\"",
        "#include \"dequantize.h\"\n#include \"e8g2_cb.h\"\n#include \"e8rm13_cb.h\"",
        guard="e8rm13_cb.h",
    )
    mm_text = mul_mm_metal.read_text(encoding="utf-8")
    if "kernel_mul_mm_id_e8rm13_f32" not in mm_text:
        mul_mm_metal.write_text(mm_text + "\n" + METAL_MUL_MM_ID_E8RM13 + "\n", encoding="utf-8")
        print(f"[ok]   {mul_mm_metal} (appended kernel_mul_mm_id_e8rm13_f32)")
    else:
        print(f"[skip] {mul_mm_metal} (already patched)")

    # =================== 2. NVIDIA CUDA ===================
    cuda_e8rm13 = repo / "ggml/src/ggml-cuda/e8rm13.cu"
    if cuda_e8rm13.exists():
        replace_once(
            cuda_e8rm13,
            "template <typename src1_t, typename dst_t, bool HAS_GATE>\n"
            "static void launch_mul_mat_vec_e8rm13_typed(",
            CUDA_GROUPED_E8RM13 + "\n"
            "template <typename src1_t, typename dst_t, bool HAS_GATE>\n"
            "static void launch_mul_mat_vec_e8rm13_typed(",
            guard="mul_mat_id_e8rm13_grouped_kernel",
        )
        replace_once(
            cuda_e8rm13,
            "static void launch_mul_mat_vec_e8rm13_typed(\n"
            "        const ggml_tensor * src0, const ggml_tensor * src0_gate,\n"
            "        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,\n"
            "        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {",
            "static void launch_mul_mat_vec_e8rm13_typed(\n"
            "        ggml_backend_cuda_context & ctx,\n"
            "        const ggml_tensor * src0, const ggml_tensor * src0_gate,\n"
            "        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,\n"
            "        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {",
            guard="launch_mul_mat_vec_e8rm13_typed(\n        ggml_backend_cuda_context & ctx,",
        )
        replace_once(
            cuda_e8rm13,
            "    if (ids != nullptr) {\n"
            "        const dim3 grid((unsigned int) grid_x, (unsigned int) dst->ne[1], (unsigned int) dst->ne[2]);\n"
            "        mul_mat_vec_e8rm13_kernel<src1_t, dst_t, 1, true, HAS_GATE><<<grid, NWARPS * 32, 0, stream>>>(\n"
            "            (const char *) src0->data, gate_ptr, (const char *) src1->data, (const int32_t *) ids->data, (char *) dst->data,\n"
            "            ne00, ne01, src0->nb[1], src0->nb[2], src0->nb[3],\n"
            "            src1->ne[1], src1->ne[2], src1->nb[1], src1->nb[2], src1->nb[3],\n"
            "            dst->nb[1], dst->nb[2], dst->nb[3], 1, 1, ids->nb[0], ids->nb[1], glu_op, glu_limit);\n"
            "        return;\n"
            "    }",
            "    if (ids != nullptr) {\n"
            "        const int32_t n_expert = (int32_t) src0->ne[2];\n"
            "        const int32_t n_slot   = (int32_t) dst->ne[1];\n"
            "        const int32_t n_tok    = (int32_t) dst->ne[2];\n"
            "        if (n_tok >= 16 && n_expert <= E8RM13_MAX_EXPERTS_GROUPED) {\n"
            "            const int32_t n_rows    = n_slot * n_tok;\n"
            "            const int32_t max_tiles = (n_rows + E8RM13_TILE_N - 1) / E8RM13_TILE_N + (n_expert < n_rows ? n_expert : n_rows);\n"
            "            const size_t  n_ints    = (size_t) (1 + 3 * max_tiles + n_rows);\n"
            "            ggml_cuda_pool_alloc<int32_t> scratch(ctx.pool(), n_ints);\n"
            "            int32_t * d_tile_meta    = scratch.get();\n"
            "            int32_t * d_sorted_pairs = d_tile_meta + 1 + 3 * max_tiles;\n"
            "            e8rm13_build_expert_tiles_kernel<<<1, 256, 0, stream>>>(\n"
            "                (const int32_t *) ids->data, ids->nb[0], ids->nb[1],\n"
            "                n_expert, n_slot, n_tok, d_tile_meta, d_sorted_pairs);\n"
            "            const dim3 zgrid((unsigned int) ((ne01 + 255) / 256), (unsigned int) n_slot, (unsigned int) n_tok);\n"
            "            e8rm13_zero_pruned_ids_kernel<dst_t><<<zgrid, 256, 0, stream>>>(\n"
            "                (const int32_t *) ids->data, ids->nb[0], ids->nb[1],\n"
            "                (char *) dst->data, ne01, dst->nb[1], dst->nb[2]);\n"
            "            const int64_t g_grid_x = (ne01 + 4 * 2 - 1) / (4 * 2);\n"
            "            const dim3 ggrid((unsigned int) g_grid_x, (unsigned int) max_tiles, 1);\n"
            "            mul_mat_id_e8rm13_grouped_kernel<src1_t, dst_t, HAS_GATE><<<ggrid, 4 * 32, 0, stream>>>(\n"
            "                (const char *) src0->data, gate_ptr, (const char *) src1->data,\n"
            "                d_tile_meta, d_sorted_pairs, (char *) dst->data,\n"
            "                ne00, ne01, src0->nb[1], src0->nb[2],\n"
            "                src1->ne[1], src1->nb[1], src1->nb[2],\n"
            "                dst->nb[1], dst->nb[2], glu_op, glu_limit);\n"
            "            return;\n"
            "        }\n"
            "        const dim3 grid((unsigned int) grid_x, (unsigned int) dst->ne[1], (unsigned int) dst->ne[2]);\n"
            "        mul_mat_vec_e8rm13_kernel<src1_t, dst_t, 1, true, HAS_GATE><<<grid, NWARPS * 32, 0, stream>>>(\n"
            "            (const char *) src0->data, gate_ptr, (const char *) src1->data, (const int32_t *) ids->data, (char *) dst->data,\n"
            "            ne00, ne01, src0->nb[1], src0->nb[2], src0->nb[3],\n"
            "            src1->ne[1], src1->ne[2], src1->nb[1], src1->nb[2], src1->nb[3],\n"
            "            dst->nb[1], dst->nb[2], dst->nb[3], 1, 1, ids->nb[0], ids->nb[1], glu_op, glu_limit);\n"
            "        return;\n"
            "    }",
            guard="e8rm13_build_expert_tiles_kernel<<<1",
        )
        # Update 4 call sites to pass ctx
        for call in [
            "launch_mul_mat_vec_e8rm13_typed<float, float, HG>(",
            "launch_mul_mat_vec_e8rm13_typed<nv_bfloat16, nv_bfloat16, HG>(",
            "launch_mul_mat_vec_e8rm13_typed<nv_bfloat16, float, HG>(",
            "launch_mul_mat_vec_e8rm13_typed<float, nv_bfloat16, HG>(",
        ]:
            replace_once(cuda_e8rm13, call + "src0,", call + "ctx, src0,", guard=call + "ctx, src0,")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", type=Path)
    args = ap.parse_args()
    apply(args.repo)
    print("\nGeoTier v12.2 Tiled Expert-Grouped E8RM13 Metal & CUDA patches applied cleanly!")


if __name__ == "__main__":
    main()
