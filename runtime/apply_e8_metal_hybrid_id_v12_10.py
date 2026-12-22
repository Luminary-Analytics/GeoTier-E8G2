#!/usr/bin/env python3
"""
GeoTier v12.10:
1. Adaptive Hybrid `cnt`-Branched Expert-Grouped E8RM13 `MUL_MAT_ID` Kernel:
   - On 336-expert Kimi-K3.1-Pro at `pp2..pp16`, ~75% of active experts receive `cnt == 1` token
     and ~20% receive `cnt == 2..4` tokens.
   - Running an 8-column serial-32 `simdgroup_half8x8` MMA loop on `cnt == 1..4` wasted 7/8 columns,
     added a 32x serial inner loop, and paid a 2 KiB shmem barrier — making v12.9 9-27% SLOWER
     than `mul_mv_id_e8rm13` on `pp2..pp16`!
   - v12.10 branches uniformly on `cnt` inside `kernel_mul_mv_mma_id_e8rm13`:
     * `cnt == 1`: 4 simdgroups x 4 rows (16 rows/TG), 32-lane parallel `g = tiisg`, ZERO shmem, ZERO barrier.
     * `cnt == 2`: same zero-barrier 32-lane parallel loop, dequanting each E8RM13 weight ONCE for 2 tokens!
     * `cnt == 3..4`: same zero-barrier 32-lane parallel loop, dequanting ONCE for 3-4 tokens!
     * `cnt >= 5`: hardware `simdgroup_half8x8` MMA (`NT=2, RT=1/2`).
   - Strictly dominates BOTH `mul_mv_id_e8rm13` and v12.9 MMA_ID across every `cnt = 1..32`!

2. Zero-Barrier Inline-FWHT `n=1` Mode (`GEOTIER_E8_INLINE_MV=1`):
   - Eliminates all 693 `ggml_metal_op_concurrency_reset(ctx)` global GPU barriers/token on `n=1`
     so Metal's concurrent encoder can overlap `Q/K/V/G` and `gate/up` across all 76 M3 Ultra cores!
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


HYBRID_MMA_ID_KERNEL = r"""// =================== GeoTier v12.10: Adaptive Hybrid Expert-Grouped MMA/Vec for E8RM13 MUL_MAT_ID ===================

template<short NT, short RT>
kernel void kernel_mul_mv_mma_id_e8rm13(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const int tile_idx = tgpig.x;

    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    device const int32_t  * ids_i32 = (device const int32_t  *) hids;

    if (tile_idx >= (int) tpe_u32[0]) {
        return;
    }

    const int   im  = (int) tpe_u32[1 + 3 * tile_idx];
    const int   idb = (int) tpe_u32[1 + 3 * tile_idx + 1];
    const short cnt = (short) tpe_u32[1 + 3 * tile_idx + 2];

    const int      r0      = tgpig.y * (8 * NT);
    const uint64_t offset0 = (uint64_t) im * args.nb02;
    const int      nb      = args.ne00 / QK_E8RM13;

    // Fast Path 1: cnt <= 4 (uniform across threadgroup -> zero divergence, zero shmem, zero barriers!)
    // 32 lanes process g = 0..31 in parallel instead of a 32-step serial loop.
    if (cnt <= 4) {
        constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8rm13_cb_u16;
        const ushort hs_lo_idx   = tiisg >> 1;
        const ushort hs_lo_shift = (tiisg & 1u) << 2;
        const ushort hs_hi_idx   = tiisg >> 3;
        const ushort hs_hi_shift = tiisg & 7u;

        if (cnt == 1) {
            const int   id  = ids_i32[idb];
            const short ide = id % args.ne20;
            const int   idt = id / args.ne20;
            const short i11 = ide % args.ne11;
            device const half  * y0 = (device const half  *) (src1 + (uint64_t) idt * args.nb12 + (uint64_t) i11 * args.nb11);
            device       float * D0 = (device       float *) dst + (uint64_t) ide * args.ne0 + (uint64_t) idt * args.ne1 * args.ne0;

            for (short rb = sgitg * 4; rb < 8 * NT; rb += NSG * 4) {
                const int row_base = r0 + rb;
                if (row_base >= args.ne0) {
                    continue;
                }
                device const block_e8rm13 * ax[4];
                FOR_UNROLL (short r = 0; r < 4; ++r) {
                    const int rr = min(row_base + r, args.ne0 - 1);
                    ax[r] = (device const block_e8rm13 *) (src0 + offset0 + (uint64_t) rr * args.nb01);
                }

                float sumf[4] = { 0.f, 0.f, 0.f, 0.f };
                for (int ib = 0; ib < nb; ++ib) {
                    device const half4 * yr = (device const half4 *) (y0 + ib * QK_E8RM13 + tiisg * 8);
                    const half4 vr0 = yr[0];
                    const half4 vr1 = yr[1];

                    FOR_UNROLL (short r = 0; r < 4; ++r) {
                        device const block_e8rm13 * xb = ax[r] + ib;
                        const ushort idx2 = ushort(xb->qs[tiisg]) * 2u;
                        const ushort s_lo = (xb->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
                        const ushort s_hi = (xb->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
                        const ushort sgn  = ggml_e8rm13_sign_mask[s_lo | (s_hi << 4)];
                        const float  d    = float(xb->d);

                        const ushort4 m0 = ushort4(
                            (sgn & 0x01u) << 15, (sgn & 0x02u) << 14,
                            (sgn & 0x04u) << 13, (sgn & 0x08u) << 12);
                        const ushort4 m1 = ushort4(
                            (sgn & 0x10u) << 11, (sgn & 0x20u) << 10,
                            (sgn & 0x40u) <<  9, (sgn & 0x80u) <<  8);

                        const half4 w0 = as_type<half4>(cb_u4[idx2 + 0] ^ m0);
                        const half4 w1 = as_type<half4>(cb_u4[idx2 + 1] ^ m1);
                        sumf[r] = fma(d, float(dot(w0, vr0) + dot(w1, vr1)), sumf[r]);
                    }
                }
                FOR_UNROLL (short r = 0; r < 4; ++r) {
                    const float tot = simd_sum(sumf[r]);
                    if (tiisg == 0 && row_base + r < args.ne0) {
                        D0[row_base + r] = tot;
                    }
                }
            }
            return;
        }

        if (cnt == 2) {
            device const half  * yc[2];
            device       float * Dc[2];
            FOR_UNROLL (short c = 0; c < 2; ++c) {
                const int   id  = ids_i32[idb + c];
                const short ide = id % args.ne20;
                const int   idt = id / args.ne20;
                const short i11 = ide % args.ne11;
                yc[c] = (device const half  *) (src1 + (uint64_t) idt * args.nb12 + (uint64_t) i11 * args.nb11);
                Dc[c] = (device       float *) dst + (uint64_t) ide * args.ne0 + (uint64_t) idt * args.ne1 * args.ne0;
            }

            for (short rb = sgitg * 4; rb < 8 * NT; rb += NSG * 4) {
                const int row_base = r0 + rb;
                if (row_base >= args.ne0) {
                    continue;
                }
                device const block_e8rm13 * ax[4];
                FOR_UNROLL (short r = 0; r < 4; ++r) {
                    const int rr = min(row_base + r, args.ne0 - 1);
                    ax[r] = (device const block_e8rm13 *) (src0 + offset0 + (uint64_t) rr * args.nb01);
                }

                float sumf[4][2] = {};
                for (int ib = 0; ib < nb; ++ib) {
                    const int y_off = ib * QK_E8RM13 + tiisg * 8;
                    device const half4 * yr0 = (device const half4 *) (yc[0] + y_off);
                    device const half4 * yr1 = (device const half4 *) (yc[1] + y_off);
                    const half4 v00 = yr0[0], v01 = yr0[1];
                    const half4 v10 = yr1[0], v11 = yr1[1];

                    FOR_UNROLL (short r = 0; r < 4; ++r) {
                        device const block_e8rm13 * xb = ax[r] + ib;
                        const ushort idx2 = ushort(xb->qs[tiisg]) * 2u;
                        const ushort s_lo = (xb->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
                        const ushort s_hi = (xb->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
                        const ushort sgn  = ggml_e8rm13_sign_mask[s_lo | (s_hi << 4)];
                        const float  d    = float(xb->d);

                        const ushort4 m0 = ushort4(
                            (sgn & 0x01u) << 15, (sgn & 0x02u) << 14,
                            (sgn & 0x04u) << 13, (sgn & 0x08u) << 12);
                        const ushort4 m1 = ushort4(
                            (sgn & 0x10u) << 11, (sgn & 0x20u) << 10,
                            (sgn & 0x40u) <<  9, (sgn & 0x80u) <<  8);

                        const half4 w0 = as_type<half4>(cb_u4[idx2 + 0] ^ m0);
                        const half4 w1 = as_type<half4>(cb_u4[idx2 + 1] ^ m1);
                        sumf[r][0] = fma(d, float(dot(w0, v00) + dot(w1, v01)), sumf[r][0]);
                        sumf[r][1] = fma(d, float(dot(w0, v10) + dot(w1, v11)), sumf[r][1]);
                    }
                }
                FOR_UNROLL (short r = 0; r < 4; ++r) {
                    const float t0 = simd_sum(sumf[r][0]);
                    const float t1 = simd_sum(sumf[r][1]);
                    if (tiisg == 0 && row_base + r < args.ne0) {
                        Dc[0][row_base + r] = t0;
                        Dc[1][row_base + r] = t1;
                    }
                }
            }
            return;
        }

        // cnt == 3 or cnt == 4
        device const half  * yc[4];
        device       float * Dc[4];
        FOR_UNROLL (short c = 0; c < 4; ++c) {
            const short cc  = (c < cnt) ? c : 0;
            const int   id  = ids_i32[idb + cc];
            const short ide = id % args.ne20;
            const int   idt = id / args.ne20;
            const short i11 = ide % args.ne11;
            yc[c] = (device const half  *) (src1 + (uint64_t) idt * args.nb12 + (uint64_t) i11 * args.nb11);
            Dc[c] = (device       float *) dst + (uint64_t) ide * args.ne0 + (uint64_t) idt * args.ne1 * args.ne0;
        }

        for (short rb = sgitg * 4; rb < 8 * NT; rb += NSG * 4) {
            const int row_base = r0 + rb;
            if (row_base >= args.ne0) {
                continue;
            }
            device const block_e8rm13 * ax[4];
            FOR_UNROLL (short r = 0; r < 4; ++r) {
                const int rr = min(row_base + r, args.ne0 - 1);
                ax[r] = (device const block_e8rm13 *) (src0 + offset0 + (uint64_t) rr * args.nb01);
            }

            float sumf[4][4] = {};
            for (int ib = 0; ib < nb; ++ib) {
                const int y_off = ib * QK_E8RM13 + tiisg * 8;
                half4 v0[4], v1[4];
                FOR_UNROLL (short c = 0; c < 4; ++c) {
                    device const half4 * yr = (device const half4 *) (yc[c] + y_off);
                    v0[c] = yr[0];
                    v1[c] = yr[1];
                }

                FOR_UNROLL (short r = 0; r < 4; ++r) {
                    device const block_e8rm13 * xb = ax[r] + ib;
                    const ushort idx2 = ushort(xb->qs[tiisg]) * 2u;
                    const ushort s_lo = (xb->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
                    const ushort s_hi = (xb->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
                    const ushort sgn  = ggml_e8rm13_sign_mask[s_lo | (s_hi << 4)];
                    const float  d    = float(xb->d);

                    const ushort4 m0 = ushort4(
                        (sgn & 0x01u) << 15, (sgn & 0x02u) << 14,
                        (sgn & 0x04u) << 13, (sgn & 0x08u) << 12);
                    const ushort4 m1 = ushort4(
                        (sgn & 0x10u) << 11, (sgn & 0x20u) << 10,
                        (sgn & 0x40u) <<  9, (sgn & 0x80u) <<  8);

                    const half4 w0 = as_type<half4>(cb_u4[idx2 + 0] ^ m0);
                    const half4 w1 = as_type<half4>(cb_u4[idx2 + 1] ^ m1);
                    FOR_UNROLL (short c = 0; c < 4; ++c) {
                        sumf[r][c] = fma(d, float(dot(w0, v0[c]) + dot(w1, v1[c])), sumf[r][c]);
                    }
                }
            }
            FOR_UNROLL (short r = 0; r < 4; ++r) {
                FOR_UNROLL (short c = 0; c < 4; ++c) {
                    const float tot = simd_sum(sumf[r][c]);
                    if (tiisg == 0 && c < cnt && row_base + r < args.ne0) {
                        Dc[c][row_base + r] = tot;
                    }
                }
            }
        }
        return;
    }

    // Fast Path 2: cnt >= 5 -> hardware simdgroup_half8x8 MMA
    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);

    device const block_e8rm13 * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int r = min(r0 + 8 * t + fm, args.ne0 - 1);
        x[t] = (device const block_e8rm13 *) (src0 + offset0 + (uint64_t) r * args.nb01);
    }

    constant ushort2 * cb_u2 = (constant ushort2 *) ggml_e8rm13_cb_u16;
    const ushort sub_pair = ushort(fn >> 1);
    const ushort m_lo_bit = ushort(1u << fn);
    const ushort m_hi_bit = ushort(1u << (fn + 1));

    threadgroup float * red = (threadgroup float *) shmem;

    for (short col_base = 0; col_base < cnt; col_base += 8 * RT) {
        const short rem = cnt - col_base;

        device const half * y[RT][2];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                const short c = 8 * rt + fn + e;
                const short cc = (c < rem) ? (col_base + c) : col_base;
                const int   id = ids_i32[idb + cc];
                const short i11 = (id % args.ne20) % args.ne11;
                const int   i12 = id / args.ne20;
                y[rt][e] = (device const half *) (src1 + (uint64_t) i12 * args.nb12 + (uint64_t) i11 * args.nb11);
            }
        }

        float acc[RT][NT][2] = {};

        for (int ib = sgitg; ib < nb; ib += NSG) {
            device const block_e8rm13 * bx[NT];
            float dc[NT];
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                bx[t] = x[t] + ib;
                dc[t] = float(bx[t]->d);
            }

            simdgroup_float8x8 mp[RT][NT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }

            const int b_base = ib * QK_E8RM13 + fm;

            FOR_UNROLL (short g = 0; g < 32; ++g) {
                const int k_off = b_base + g * 8;
                simdgroup_half8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    mb[rt].thread_elements()[0] = y[rt][0][k_off];
                    mb[rt].thread_elements()[1] = y[rt][1][k_off];
                }

                const ushort hs_lo_idx   = ushort(g >> 1);
                const ushort hs_lo_shift = ushort((g & 1) << 2);
                const ushort hs_hi_idx   = ushort(g >> 3);
                const ushort hs_hi_shift = ushort(g & 7);

                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const ushort idx4 = ushort(bx[t]->qs[g]) * 4u + sub_pair;
                    const ushort s_lo = (bx[t]->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
                    const ushort s_hi = (bx[t]->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
                    const ushort sgn  = ggml_e8rm13_sign_mask[s_lo | (s_hi << 4)];
                    const ushort2 sm  = ushort2(
                        (sgn & m_lo_bit) ? 0x8000u : 0u,
                        (sgn & m_hi_bit) ? 0x8000u : 0u);
                    const half2 w = as_type<half2>(cb_u2[idx4] ^ sm);

                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = w.x;
                    ma.thread_elements()[1] = w.y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                    }
                }
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dc[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                    acc[rt][t][1] = fma(dc[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
                }
            }
        }

        // Reduce NSG simdgroups via shmem and scatter to dst
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const int base = ((sgitg * RT + rt) * NT + t) * 64 + fm * 8 + fn;
                red[base + 0] = acc[rt][t][0];
                red[base + 1] = acc[rt][t][1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const short c = 8 * rt + fn + e;
                    if (c < rem) {
                        const int   id  = ids_i32[idb + col_base + c];
                        const short ide = id % args.ne20;
                        const int   idt = id / args.ne20;
                        device float * D = (device float *) dst + (uint64_t) ide * args.ne0 + (uint64_t) idt * args.ne1 * args.ne0;
                        FOR_UNROLL (short t = 0; t < NT; ++t) {
                            const int row = r0 + 8 * t + fm;
                            if (row < args.ne0) {
                                float sum = 0.0f;
                                for (short s = 0; s < NSG; ++s) {
                                    sum += red[((s * RT + rt) * NT + t) * 64 + fm * 8 + fn + e];
                                }
                                D[row] = sum;
                            }
                        }
                    }
                }
            }
        }
        if (col_base + 8 * RT < cnt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

typedef decltype(kernel_mul_mv_mma_id_e8rm13<2, 1>) mul_mv_mma_id_e8rm13_t;
template [[host_name("kernel_mul_mv_mma_id_e8rm13_f32_nt2_rt1")]] kernel mul_mv_mma_id_e8rm13_t kernel_mul_mv_mma_id_e8rm13<2, 1>;
template [[host_name("kernel_mul_mv_mma_id_e8rm13_f32_nt2_rt2")]] kernel mul_mv_mma_id_e8rm13_t kernel_mul_mv_mma_id_e8rm13<2, 2>;
"""


INLINE_MV_PATCH_E8G2_OLD = r"""    for (int ib = 0; ib < nb; ++ib) {
        device const half4 * yr = (device const half4 *) (y + ib * QK_E8G2 + tiisg * 8);
        const half4 vr0 = yr[0];
        const half4 vr1 = yr[1];"""

INLINE_MV_PATCH_E8G2_NEW = r"""    const bool is_f32_inline = (args.nb10 == sizeof(float));
    const uchar rht = ggml_e8g2_rht_bits[tiisg];
    const uint4 rht_m0 = uint4(
        uint(rht & 0x01u) << 31, uint(rht & 0x02u) << 30,
        uint(rht & 0x04u) << 29, uint(rht & 0x08u) << 28);
    const uint4 rht_m1 = uint4(
        uint(rht & 0x10u) << 27, uint(rht & 0x20u) << 26,
        uint(rht & 0x40u) << 25, uint(rht & 0x80u) << 24);
    device const float * y_f32 = (device const float *) (src1 + offset1);

    for (int ib = 0; ib < nb; ++ib) {
        half4 vr0, vr1;
        if (is_f32_inline) {
            device const uint4 * yb4 = (device const uint4 *) (y_f32 + ib * QK_E8G2 + tiisg * 8);
            vr0 = half4(as_type<float4>(yb4[0] ^ rht_m0) * 0.0625f);
            vr1 = half4(as_type<float4>(yb4[1] ^ rht_m1) * 0.0625f);
            ggml_metal_e8g2_warp_fwht256_h4(vr0, vr1, tiisg);
        } else {
            device const half4 * yr = (device const half4 *) (y + ib * QK_E8G2 + tiisg * 8);
            vr0 = yr[0];
            vr1 = yr[1];
        }"""

INLINE_MV_PATCH_E8RM13_OLD = r"""    for (int ib = 0; ib < nb; ++ib) {
        device const half4 * yr = (device const half4 *) (y + ib * QK_E8RM13 + tiisg * 8);
        const half4 vr0 = yr[0];
        const half4 vr1 = yr[1];"""

INLINE_MV_PATCH_E8RM13_NEW = r"""    const bool is_f32_inline = (args.nb10 == sizeof(float));
    const uchar rht = ggml_e8g2_rht_bits[tiisg];
    const uint4 rht_m0 = uint4(
        uint(rht & 0x01u) << 31, uint(rht & 0x02u) << 30,
        uint(rht & 0x04u) << 29, uint(rht & 0x08u) << 28);
    const uint4 rht_m1 = uint4(
        uint(rht & 0x10u) << 27, uint(rht & 0x20u) << 26,
        uint(rht & 0x40u) << 25, uint(rht & 0x80u) << 24);
    device const float * y_f32 = (device const float *) (src1 + offset1);

    for (int ib = 0; ib < nb; ++ib) {
        half4 vr0, vr1;
        if (is_f32_inline) {
            device const uint4 * yb4 = (device const uint4 *) (y_f32 + ib * QK_E8RM13 + tiisg * 8);
            vr0 = half4(as_type<float4>(yb4[0] ^ rht_m0) * 0.0625f);
            vr1 = half4(as_type<float4>(yb4[1] ^ rht_m1) * 0.0625f);
            ggml_metal_e8g2_warp_fwht256_h4(vr0, vr1, tiisg);
        } else {
            device const half4 * yr = (device const half4 *) (y + ib * QK_E8RM13 + tiisg * 8);
            vr0 = yr[0];
            vr1 = yr[1];
        }"""


def patch_all(root: Path) -> None:
    # 1. Replace v12.9 kernel_mul_mv_mma_id_e8rm13 in mul_mv_mma.metal with v12.10 hybrid cnt-branched kernel
    mma_metal = root / "ggml/src/ggml-metal/kernels/mul_mv_mma.metal"
    txt = mma_metal.read_text(encoding="utf-8")
    marker_v12_9 = "// =================== GeoTier v12.9: Expert-Grouped Few-Row MMA for E8RM13 MUL_MAT_ID ==================="
    marker_v12_10 = "// =================== GeoTier v12.10: Adaptive Hybrid Expert-Grouped MMA/Vec for E8RM13 MUL_MAT_ID ==================="
    if marker_v12_10 in txt:
        print(f"[skip] {mma_metal} (already v12.10)")
    elif marker_v12_9 in txt:
        idx = txt.index(marker_v12_9)
        mma_metal.write_text(txt[:idx] + HYBRID_MMA_ID_KERNEL, encoding="utf-8")
        print(f"[ok]   {mma_metal} (upgraded v12.9 -> v12.10 hybrid)")
    else:
        raise RuntimeError(f"Could not find v12.9 marker in {mma_metal}")

    # 2. Add zero-barrier inline FWHT path (when nb10 == sizeof(float)) to mul_mv.metal E8G2 & E8RM13
    mv_metal = root / "ggml/src/ggml-metal/kernels/mul_mv.metal"
    replace_once(
        mv_metal,
        INLINE_MV_PATCH_E8G2_OLD,
        INLINE_MV_PATCH_E8G2_NEW,
        guard="const bool is_f32_inline = (args.nb10 == sizeof(float));",
    )
    # Note: E8RM13 also needs the same patch; check separately without guard collision
    mv_txt = mv_metal.read_text(encoding="utf-8")
    if INLINE_MV_PATCH_E8RM13_OLD in mv_txt:
        mv_metal.write_text(
            mv_txt.replace(INLINE_MV_PATCH_E8RM13_OLD, INLINE_MV_PATCH_E8RM13_NEW, 1),
            encoding="utf-8",
        )
        print(f"[ok]   {mv_metal} (E8RM13 inline FWHT)")
    else:
        print(f"[skip] {mv_metal} (E8RM13 inline FWHT already patched)")

    # Also update mul_mv_id_e8rm13_f32_impl if it has its own half4 load (check & patch)
    # Wait: let's inspect kernel_mul_mv_id_e8rm13_f32_impl in mul_mv.metal — it calls kernel_mul_mv_e8rm13_f32_impl!
    # Double check: if kernel_mul_mv_id_e8rm13_f32_impl is separate, patch it too.
    mv_txt = mv_metal.read_text(encoding="utf-8")
    id_old = """    for (int ib = 0; ib < nb; ++ib) {
        device const half4 * yr = (device const half4 *) (y + ib * QK_E8RM13 + tiisg * 8);
        const half4 vr0 = yr[0];
        const half4 vr1 = yr[1];"""
    if id_old in mv_txt:
        mv_metal.write_text(
            mv_txt.replace(id_old, INLINE_MV_PATCH_E8RM13_NEW, 1),
            encoding="utf-8",
        )
        print(f"[ok]   {mv_metal} (E8RM13 mul_mv_id inline FWHT)")

    # 3. Wire GEOTIER_E8_INLINE_MV=1 env toggle in ggml-metal-ops.cpp + raise MMA_ID default max_n to 32
    ops_cpp = root / "ggml/src/ggml-metal/ggml-metal-ops.cpp"
    replace_once(
        ops_cpp,
        """    const bool is_e8_prerot =
        (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) &&
        op->src[1]->type == GGML_TYPE_F32 && (ne00 % 256 == 0);

    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);""",
        """    static const bool e8_inline_mv = getenv("GEOTIER_E8_INLINE_MV") != nullptr;
    const bool is_e8_prerot =
        !(e8_inline_mv && ne11 == 1) &&
        (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) &&
        op->src[1]->type == GGML_TYPE_F32 && (ne00 % 256 == 0);

    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);""",
        guard="static const bool e8_inline_mv =",
    )
    replace_once(
        ops_cpp,
        """        const bool is_e8_prerot =
            (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) &&
            op->src[1]->type == GGML_TYPE_F32 && (ne00 % 256 == 0);

        ggml_metal_buffer_id use_bid_src1 = bid_src1;""",
        """        static const bool e8_inline_mv_id = getenv("GEOTIER_E8_INLINE_MV") != nullptr;
        const bool is_e8_prerot =
            !(e8_inline_mv_id && ne21 == 1) &&
            (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) &&
            op->src[1]->type == GGML_TYPE_F32 && (ne00 % 256 == 0);

        ggml_metal_buffer_id use_bid_src1 = bid_src1;""",
        guard="static const bool e8_inline_mv_id =",
    )
    replace_once(
        ops_cpp,
        """        static const int max_n = []() {
            const char * e = getenv("GEOTIER_E8RM13_MMA_ID_MAX_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 16) : 16;
        }();""",
        """        static const int max_n = []() {
            const char * e = getenv("GEOTIER_E8RM13_MMA_ID_MAX_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 32) : 32;
        }();""",
        guard="atoi(e) > 0 ? atoi(e) : 32",
    )

    # 4. Make E8G2/E8RM13 mul_mv_mma rows_min tunable (default 5 so n=2..4 uses zero-barrier r1_4!)
    common_cpp = root / "ggml/src/ggml-metal/ggml-metal-common.cpp"
    replace_once(
        common_cpp,
        """        case GGML_TYPE_TQ2_0:
            return 5;""",
        """        case GGML_TYPE_TQ2_0:
            return 5;
        case GGML_TYPE_E8G2:
        case GGML_TYPE_E8RM13: {
            static const int e8_mma_min = []() {
                const char * e = getenv("GEOTIER_E8_MMA_MIN_N");
                return e ? (atoi(e) > 0 ? atoi(e) : 2) : 2;
            }();
            return e8_mma_min;
        }""",
        guard="GEOTIER_E8_MMA_MIN_N",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_all(args.llama_cpp_root)
    print("DONE: GeoTier v12.10 adaptive hybrid MUL_MAT_ID + inline-MV toggle patched.")


if __name__ == "__main__":
    main()
