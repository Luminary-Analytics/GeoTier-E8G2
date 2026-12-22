#!/usr/bin/env python3
"""
GeoTier v12.4: Tiled Hardware `simdgroup_matrix` Metal `MUL_MAT` for `E8G2` & `E8RM13`
+ Small-Batch (`ne21 >= 4`) Expert-Grouped `MUL_MAT_ID` Dispatch.

Why this is massive on Apple Silicon (M1–M4 / M3 Ultra) for 2.8T Kimi-K3.1-Pro:
1. Previously, `ggml_metal_op_mul_mat_use_mm` excluded `GGML_TYPE_E8G2` and `GGML_TYPE_E8RM13`.
   Because Kimi's 93-layer backbone keeps 8.85 GB of attention projections (`attn_q/k/v/o/gate`)
   in `E8G2`, prompt prefill (e.g. 2,523 tokens) and every DSpark speculative verify step
   (`ne11 = 4..17`) fell back to 1-token-per-threadgroup `kernel_mul_mv_e8g2_f32`, re-reading
   all 8.85 GB once per token (capping prefill at ~21 tok/s and adding ~300 ms/step!).
2. Previously, `ggml_metal_op_mul_mat_id_use_mm` gated `kernel_mul_mm_id_e8rm13_f32` at
   `ne21 >= 32`, so DSpark verify batches (`ne21 = 4..17`) never used expert-grouped tiling.

This patch adds:
- `kernel_mul_mm_e8g2_f32` and `kernel_mul_mm_e8rm13_f32` (64x32 hardware `simdgroup_matrix`,
  20 KiB threadgroup RAM, 1/16-orthonormal FWHT activation tiling, enabled for `ne11 >= 2`,
  env-tunable via `GEOTIER_E8_MM_MIN_N`).
- Lowers `kernel_mul_mm_id_e8rm13_f32` dispatch threshold from `ne21 >= 32` to `ne21 >= 4`
  (env-tunable via `GEOTIER_E8RM13_MM_ID_MIN_N`).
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


METAL_MUL_MM_E8 = r"""
// =================== GeoTier v12.4: Tiled E8G2 & E8RM13 Metal MUL_MAT Kernels ===================

[[host_name("kernel_mul_mm_e8g2_f32")]]
kernel void kernel_mul_mm_e8g2_f32(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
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

    const int im = tgpig.z;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    threadgroup half * sa     = (threadgroup half *) shmem;
    threadgroup half * sb_rot = (threadgroup half *) (shmem + NR0 * NK * sizeof(half));

    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

    const uint64_t offset0 = (uint64_t) (i12 / args.r2) * args.nb02 + (uint64_t) (i13 / args.r3) * args.nb03;
    const uint64_t offset1 = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    const int nb = args.ne00 / QK_E8G2;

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
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8g2_cb_u16;

    const short sub_lane = tiitg & 3;
    const short row_a    = tiitg >> 2;
    const short row_b    = row_a + 32;
    const short rr_a     = (row_a < nr0) ? row_a : (nr0 - 1);
    const short rr_b     = (row_b < nr0) ? row_b : (nr0 - 1);

    device const block_e8g2 * x_a = (device const block_e8g2 *) (src0 + offset0 + (uint64_t) (r0 + rr_a) * args.nb01);
    device const block_e8g2 * x_b = (device const block_e8g2 *) (src0 + offset0 + (uint64_t) (r0 + rr_b) * args.nb01);

    const short sy_a = row_a >> 3;
    const short sy_b = row_b >> 3;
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
        for (short t = sgitg; t < t_cap; t += 4) {
            threadgroup half4 * dst_b = (threadgroup half4 *) (sb_rot + t * QK_E8G2 + tiisg * 8);
            if (t < nr1) {
                device const float * y = (device const float *) (src1 + offset1 + (uint64_t) (r1 + t) * args.nb11);
                device const uint4 * yb4 = (device const uint4 *) (y + ib * QK_E8G2 + tiisg * 8);
                const float4 y0 = as_type<float4>(yb4[0] ^ rht_m0);
                const float4 y1 = as_type<float4>(yb4[1] ^ rht_m1);
                float v[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
                e8rm13_mm_warp_fwht256(v, tiisg);
                dst_b[0] = half4(v[0] * 0.0625f, v[1] * 0.0625f, v[2] * 0.0625f, v[3] * 0.0625f);
                dst_b[1] = half4(v[4] * 0.0625f, v[5] * 0.0625f, v[6] * 0.0625f, v[7] * 0.0625f);
            } else {
                dst_b[0] = half4(0.h);
                dst_b[1] = half4(0.h);
            }
        }

        device const block_e8g2 * b_a = x_a + ib;
        device const block_e8g2 * b_b = x_b + ib;
        const float d_a = float(b_a->d);
        const float d_b = float(b_b->d);

        FOR_UNROLL (short sub_k = 0; sub_k < 8; ++sub_k) {
            const ushort lane = ushort(sub_k * 4 + sub_lane);

            const ushort code_a = b_a->qs[lane];
            const ushort idx_a  = (code_a & 0xFFu) * 2u;
            const ushort sgn_a  = code_a >> 8;
            const ushort4 ma0   = ushort4((sgn_a & 0x01u) << 15, (sgn_a & 0x02u) << 14, (sgn_a & 0x04u) << 13, (sgn_a & 0x08u) << 12);
            const ushort4 ma1   = ushort4((sgn_a & 0x10u) << 11, (sgn_a & 0x20u) << 10, (sgn_a & 0x40u) <<  9, (sgn_a & 0x80u) <<  8);
            const half4 wa0     = half4(float4(as_type<half4>(cb_u4[idx_a + 0] ^ ma0)) * d_a);
            const half4 wa1     = half4(float4(as_type<half4>(cb_u4[idx_a + 1] ^ ma1)) * d_a);

            const ushort code_b = b_b->qs[lane];
            const ushort idx_b  = (code_b & 0xFFu) * 2u;
            const ushort sgn_b  = code_b >> 8;
            const ushort4 mb0   = ushort4((sgn_b & 0x01u) << 15, (sgn_b & 0x02u) << 14, (sgn_b & 0x04u) << 13, (sgn_b & 0x08u) << 12);
            const ushort4 mb1   = ushort4((sgn_b & 0x10u) << 11, (sgn_b & 0x20u) << 10, (sgn_b & 0x40u) <<  9, (sgn_b & 0x80u) <<  8);
            const half4 wb0     = half4(float4(as_type<half4>(cb_u4[idx_b + 0] ^ mb0)) * d_b);
            const half4 wb1     = half4(float4(as_type<half4>(cb_u4[idx_b + 1] ^ mb1)) * d_b);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            dst_sa_a[ 0] = wa0.x; dst_sa_a[ 8] = wa0.y; dst_sa_a[16] = wa0.z; dst_sa_a[24] = wa0.w;
            dst_sa_a[32] = wa1.x; dst_sa_a[40] = wa1.y; dst_sa_a[48] = wa1.z; dst_sa_a[56] = wa1.w;

            dst_sa_b[ 0] = wb0.x; dst_sa_b[ 8] = wb0.y; dst_sa_b[16] = wb0.z; dst_sa_b[24] = wb0.w;
            dst_sa_b[32] = wb1.x; dst_sa_b[40] = wb1.y; dst_sa_b[48] = wb1.z; dst_sa_b[56] = wb1.w;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                threadgroup const half * lsma = sa + 4 * 64 * (sgitg % 2);
                threadgroup const half * lsmb = sb_rot + (16 * (sgitg / 2)) * QK_E8G2 + sub_k * NK;

                FOR_UNROLL (short ik = 0; ik < NK / 8; ++ik) {
                    simdgroup_barrier(mem_flags::mem_none);
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    FOR_UNROLL (short i = 0; i < 2; ++i) {
                        simdgroup_load(mb[i], lsmb + (8 * i) * QK_E8G2 + 8 * ik, QK_E8G2, 0, false);
                    }
                    simdgroup_barrier(mem_flags::mem_none);
                    FOR_UNROLL (short i = 0; i < 8; ++i) {
                        simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
                    }
                    lsma += 8 * 64;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1) {
        device float * C = (device float *) dst +
            (r0 + 32 * (sgitg & 1)) +
            (uint64_t) (r1 + 16 * (sgitg >> 1)) * args.ne0 +
            (uint64_t) im * args.ne1 * args.ne0;
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + (uint64_t) 8 * args.ne0 * (i / 4), args.ne0, 0, false);
        }
    } else {
        if (sg_active) {
            threadgroup float * temp_str = ((threadgroup float *) shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short j = sgitg; j < nr1; j += 4) {
            device float  * D  = (device float  *) dst + r0 + (uint64_t) (r1 + j) * args.ne0 + (uint64_t) im * args.ne1 * args.ne0;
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
}

[[host_name("kernel_mul_mm_e8rm13_f32")]]
kernel void kernel_mul_mm_e8rm13_f32(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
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

    const int im = tgpig.z;
    const int r0 = tgpig.y * NR0;
    const int r1 = tgpig.x * NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    threadgroup half * sa     = (threadgroup half *) shmem;
    threadgroup half * sb_rot = (threadgroup half *) (shmem + NR0 * NK * sizeof(half));

    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

    const uint64_t offset0 = (uint64_t) (i12 / args.r2) * args.nb02 + (uint64_t) (i13 / args.r3) * args.nb03;
    const uint64_t offset1 = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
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

    const short sub_lane = tiitg & 3;
    const short row_a    = tiitg >> 2;
    const short row_b    = row_a + 32;
    const short rr_a     = (row_a < nr0) ? row_a : (nr0 - 1);
    const short rr_b     = (row_b < nr0) ? row_b : (nr0 - 1);

    device const block_e8rm13 * x_a = (device const block_e8rm13 *) (src0 + offset0 + (uint64_t) (r0 + rr_a) * args.nb01);
    device const block_e8rm13 * x_b = (device const block_e8rm13 *) (src0 + offset0 + (uint64_t) (r0 + rr_b) * args.nb01);

    const short sy_a = row_a >> 3;
    const short sy_b = row_b >> 3;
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
        for (short t = sgitg; t < t_cap; t += 4) {
            threadgroup half4 * dst_b = (threadgroup half4 *) (sb_rot + t * QK_E8RM13 + tiisg * 8);
            if (t < nr1) {
                device const float * y = (device const float *) (src1 + offset1 + (uint64_t) (r1 + t) * args.nb11);
                device const uint4 * yb4 = (device const uint4 *) (y + ib * QK_E8RM13 + tiisg * 8);
                const float4 y0 = as_type<float4>(yb4[0] ^ rht_m0);
                const float4 y1 = as_type<float4>(yb4[1] ^ rht_m1);
                float v[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
                e8rm13_mm_warp_fwht256(v, tiisg);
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

        FOR_UNROLL (short sub_k = 0; sub_k < 8; ++sub_k) {
            const ushort lane        = ushort(sub_k * 4 + sub_lane);
            const ushort hs_lo_idx   = lane >> 1;
            const ushort hs_lo_shift = (lane & 1u) << 2;
            const ushort hs_hi_idx   = lane >> 3;
            const ushort hs_hi_shift = lane & 7u;

            const ushort idx_a  = ushort(b_a->qs[lane]) * 2u;
            const ushort slo_a  = (b_a->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
            const ushort shi_a  = (b_a->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
            const ushort sgn_a  = ggml_e8rm13_sign_mask[slo_a | (shi_a << 4)];
            const ushort4 ma0   = ushort4((sgn_a & 0x01u) << 15, (sgn_a & 0x02u) << 14, (sgn_a & 0x04u) << 13, (sgn_a & 0x08u) << 12);
            const ushort4 ma1   = ushort4((sgn_a & 0x10u) << 11, (sgn_a & 0x20u) << 10, (sgn_a & 0x40u) <<  9, (sgn_a & 0x80u) <<  8);
            const half4 wa0     = half4(float4(as_type<half4>(cb_u4[idx_a + 0] ^ ma0)) * d_a);
            const half4 wa1     = half4(float4(as_type<half4>(cb_u4[idx_a + 1] ^ ma1)) * d_a);

            const ushort idx_b  = ushort(b_b->qs[lane]) * 2u;
            const ushort slo_b  = (b_b->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
            const ushort shi_b  = (b_b->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
            const ushort sgn_b  = ggml_e8rm13_sign_mask[slo_b | (shi_b << 4)];
            const ushort4 mb0   = ushort4((sgn_b & 0x01u) << 15, (sgn_b & 0x02u) << 14, (sgn_b & 0x04u) << 13, (sgn_b & 0x08u) << 12);
            const ushort4 mb1   = ushort4((sgn_b & 0x10u) << 11, (sgn_b & 0x20u) << 10, (sgn_b & 0x40u) <<  9, (sgn_b & 0x80u) <<  8);
            const half4 wb0     = half4(float4(as_type<half4>(cb_u4[idx_b + 0] ^ mb0)) * d_b);
            const half4 wb1     = half4(float4(as_type<half4>(cb_u4[idx_b + 1] ^ mb1)) * d_b);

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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1) {
        device float * C = (device float *) dst +
            (r0 + 32 * (sgitg & 1)) +
            (uint64_t) (r1 + 16 * (sgitg >> 1)) * args.ne0 +
            (uint64_t) im * args.ne1 * args.ne0;
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + (uint64_t) 8 * args.ne0 * (i / 4), args.ne0, 0, false);
        }
    } else {
        if (sg_active) {
            threadgroup float * temp_str = ((threadgroup float *) shmem) + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short j = sgitg; j < nr1; j += 4) {
            device float  * D  = (device float  *) dst + r0 + (uint64_t) (r1 + j) * args.ne0 + (uint64_t) im * args.ne1 * args.ne0;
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
}
"""


def patch_metal(root: Path) -> None:
    # 1. Append kernel_mul_mm_e8g2_f32 and kernel_mul_mm_e8rm13_f32 to mul_mm.metal
    mul_mm = root / "ggml/src/ggml-metal/kernels/mul_mm.metal"
    txt = mul_mm.read_text(encoding="utf-8")
    if "kernel_mul_mm_e8g2_f32" not in txt:
        mul_mm.write_text(txt.rstrip() + "\n" + METAL_MUL_MM_E8.lstrip(), encoding="utf-8")
        print(f"[ok]   {mul_mm} (+kernel_mul_mm_e8g2_f32, +kernel_mul_mm_e8rm13_f32)")
    else:
        print(f"[skip] {mul_mm} (already patched)")

    # 2. ggml-metal-common.cpp: enable E8G2/E8RM13 in mul_mat_use_mm & lower mul_mat_id_use_mm to ne21 >= 4
    common_cpp = root / "ggml/src/ggml-metal/ggml-metal-common.cpp"
    replace_once(
        common_cpp,
        """bool ggml_metal_op_mul_mat_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm) {
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne11 = op->src[1]->ne[1];

    return op->src[0]->type != GGML_TYPE_E8G2 &&
           op->src[0]->type != GGML_TYPE_E8RM13 &&
           !ggml_is_transposed(op->src[0]) &&
           !ggml_is_transposed(op->src[1]) &&
           has_simdgroup_mm && ne11 > 8 && ne00 >= 32;
}""",
        """bool ggml_metal_op_mul_mat_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm) {
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne11 = op->src[1]->ne[1];

    if (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) {
        static const bool disable_mm = getenv("GEOTIER_E8_NO_MM") != nullptr;
        static const int min_n = []() {
            const char * e = getenv("GEOTIER_E8_MM_MIN_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 1) : 2;
        }();
        return !disable_mm && has_simdgroup_mm &&
               op->src[1]->type == GGML_TYPE_F32 &&
               !ggml_is_transposed(op->src[0]) &&
               !ggml_is_transposed(op->src[1]) &&
               ne00 >= 256 && (ne00 % 256 == 0) && ne11 >= min_n;
    }

    return op->src[0]->type != GGML_TYPE_E8G2 &&
           op->src[0]->type != GGML_TYPE_E8RM13 &&
           !ggml_is_transposed(op->src[0]) &&
           !ggml_is_transposed(op->src[1]) &&
           has_simdgroup_mm && ne11 > 8 && ne00 >= 32;
}""",
        guard="GEOTIER_E8_MM_MIN_N",
    )

    common_txt = common_cpp.read_text(encoding="utf-8")
    old_mm_id_a = """    if (op->src[0]->type == GGML_TYPE_E8RM13) {
        static const bool disable_mm = getenv("GEOTIER_E8RM13_NO_MM_ID") != nullptr;
        return !disable_mm && has_simdgroup_mm && ne00 >= 256 && (ne00 % 256 == 0) && ne02 <= 1024 && ne21 >= 32;
    }"""
    old_mm_id_b = """    if (op->src[0]->type == GGML_TYPE_E8RM13) {
        return has_simdgroup_mm && ne00 >= 256 && (ne00 % 256 == 0) && ne02 <= 1024 && ne21 >= 32;
    }"""
    replace_once(
        common_cpp,
        old_mm_id_a if old_mm_id_a in common_txt else old_mm_id_b,
        """    if (op->src[0]->type == GGML_TYPE_E8RM13) {
        static const bool disable_mm = getenv("GEOTIER_E8RM13_NO_MM_ID") != nullptr;
        static const int min_n = []() {
            const char * e = getenv("GEOTIER_E8RM13_MM_ID_MIN_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 1) : 4;
        }();
        return !disable_mm && has_simdgroup_mm && ne00 >= 256 && (ne00 % 256 == 0) && ne02 <= 1024 && ne21 >= min_n;
    }""",
        guard="GEOTIER_E8RM13_MM_ID_MIN_N",
    )

    # 3. ggml-metal-device.cpp: route E8G2/E8RM13 in ggml_metal_library_get_pipeline_mul_mm
    device_cpp = root / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    replace_once(
        device_cpp,
        """    const bool use_tensor = has_tensor && !prec_f32;

    // src0 in the operand type can wrap device memory directly, which requires aligned rows
    const bool direct = use_tensor &&
        (tsrc0 == GGML_TYPE_F16 || (tsrc0 == GGML_TYPE_BF16 && props_dev->has_bfloat)) &&
        (op->src[0]->nb[1] % 16 == 0) && ((uintptr_t) op->src[0]->data % 16 == 0);

    const char * infix = direct ? "_tensor_direct" : (use_tensor ? "_tensor" : "");
    const char * suffix = prec_f32 ? "_prec_f32" : (prec_bf16 ? "_prec_bf16" : "");""",
        """    const bool is_e8 = (tsrc0 == GGML_TYPE_E8G2 || tsrc0 == GGML_TYPE_E8RM13);
    const bool use_tensor = has_tensor && !prec_f32 && !is_e8;

    // src0 in the operand type can wrap device memory directly, which requires aligned rows
    const bool direct = use_tensor &&
        (tsrc0 == GGML_TYPE_F16 || (tsrc0 == GGML_TYPE_BF16 && props_dev->has_bfloat)) &&
        (op->src[0]->nb[1] % 16 == 0) && ((uintptr_t) op->src[0]->data % 16 == 0);

    const char * infix = direct ? "_tensor_direct" : (use_tensor ? "_tensor" : "");
    const char * suffix = is_e8 ? "" : (prec_f32 ? "_prec_f32" : (prec_bf16 ? "_prec_bf16" : ""));""",
        guard="const bool is_e8 = (tsrc0 == GGML_TYPE_E8G2 || tsrc0 == GGML_TYPE_E8RM13);",
    )

    replace_once(
        device_cpp,
        """        res.smem = prec_f32 ? 12288 : (bc_out ? 8192 : (4096 + 2048));

        if (tsrc0 == GGML_TYPE_F8_E4M3 && !prec_f32) {
            res.smem += 256*sizeof(uint16_t);
        }
    }

    res.nsg = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;""",
        """        res.smem = is_e8 ? 20480 : (prec_f32 ? 12288 : (bc_out ? 8192 : (4096 + 2048)));

        if (tsrc0 == GGML_TYPE_F8_E4M3 && !prec_f32) {
            res.smem += 256*sizeof(uint16_t);
        }
    }

    res.nsg = is_e8 ? 4 : (N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y);""",
        guard="res.smem = is_e8 ? 20480",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_metal(args.llama_cpp_root)
    print("DONE: GeoTier v12.4 Metal tiled E8G2/E8RM13 MUL_MAT + small-batch MUL_MAT_ID patched.")


if __name__ == "__main__":
    main()
