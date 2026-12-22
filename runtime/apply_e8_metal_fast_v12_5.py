#!/usr/bin/env python3
"""
GeoTier v12.5: High-Bandwidth Apple Silicon Metal Kernels for E8G2 & E8RM13.

Fixes the 3 root causes revealed by `test-backend-ops perf` on M3 Ultra (where Q4_0 hit
829 GB/s at n=1 and 95.5 us at n=8, while E8G2/E8RM13 were stuck at 150-198 GB/s & 511-544 us):
1. Divergent `constant` codebook stalls -> stages the 4 KiB codebook (`s_cb[512]`) and
   32-byte RM(1,3) sign table (`s_sgn[32]`) once into `threadgroup` SRAM at kernel entry.
2. FP32 unpack + small `N_R0=4` -> bumps `N_R0` to 8 (halving `warp_fwht256` cost) and uses
   native 2x-throughput FP16 `half4` dot products (`vr0h = half4(v * 0.0625f)`).
3. Small-batch (`ne11 = 2..15`) threadgroup starvation in 64x32 `mul_mm` -> adds
   high-occupancy multi-token `kernel_mul_mv_{e8g2,e8rm13}_f32_r1_{4,8}` (zero K-loop barriers,
   single weight decode reused across 4 or 8 tokens in registers), sets `GEOTIER_E8_MM_MIN_N=16`,
   and restores `GEOTIER_E8RM13_MM_ID_MIN_N=32`.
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


NEW_E8G2_E8RM13_MV = r"""template<int nr0, typename args_t>
void kernel_mul_mv_e8g2_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const short tiitg = sgitg * 32 + tiisg;
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8g2_cb_u16;
    threadgroup ushort4 * s_cb = (threadgroup ushort4 *) shmem;
    for (short i = tiitg; i < 512; i += NSG * 32) {
        s_cb[i] = cb_u4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00 / QK_E8G2;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset1 = r1 * args.nb11 + (i12) * args.nb12 + (i13) * args.nb13;
    device const float * y = (device const float *) (src1 + offset1);

    device const block_e8g2 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8g2 *) ((device char *) src0 + offset0);
    }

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

    float sumf[nr0] = { 0.f };

    for (int ib = 0; ib < nb; ++ib) {
        device const uint4 * yb4 = (device const uint4 *) (y + ib * QK_E8G2 + tiisg * 8);
        const float4 y0 = as_type<float4>(yb4[0] ^ rht_m0);
        const float4 y1 = as_type<float4>(yb4[1] ^ rht_m1);
        float v[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
        ggml_metal_e8g2_warp_fwht256(v, tiisg);
        const half4 vr0 = half4(v[0] * 0.0625f, v[1] * 0.0625f, v[2] * 0.0625f, v[3] * 0.0625f);
        const half4 vr1 = half4(v[4] * 0.0625f, v[5] * 0.0625f, v[6] * 0.0625f, v[7] * 0.0625f);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_e8g2 * xb = ax[row] + ib;
            const ushort code = xb->qs[tiisg];
            const ushort idx2 = (code & 0xFFu) * 2u;
            const ushort sgn  = code >> 8;
            const float  d    = float(xb->d);

            const ushort4 m0 = ushort4(
                (sgn & 0x01u) << 15,
                (sgn & 0x02u) << 14,
                (sgn & 0x04u) << 13,
                (sgn & 0x08u) << 12);
            const ushort4 m1 = ushort4(
                (sgn & 0x10u) << 11,
                (sgn & 0x20u) << 10,
                (sgn & 0x40u) <<  9,
                (sgn & 0x80u) <<  8);

            const half4 w0 = as_type<half4>(s_cb[idx2 + 0] ^ m0);
            const half4 w1 = as_type<half4>(s_cb[idx2 + 1] ^ m1);

            const float acc = float(dot(w0, vr0) + dot(w1, vr1));
            sumf[row] = fma(d, acc, sumf[row]);
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

template<int nr0, int nr1>
void kernel_mul_mv_e8g2_f32_r1_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const short tiitg = sgitg * 32 + tiisg;
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8g2_cb_u16;
    threadgroup ushort4 * s_cb = (threadgroup ushort4 *) shmem;
    for (short i = tiitg; i < 512; i += NSG * 32) {
        s_cb[i] = cb_u4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00 / QK_E8G2;
    const int r0 = tgpig.x;
    const int r1_base = tgpig.y * nr1;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const short nr1_act = (short) min(nr1, args.ne11 - r1_base);
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    device const float * ys[nr1];
    FOR_UNROLL (int t = 0; t < nr1; ++t) {
        const int rt = (t < nr1_act) ? (r1_base + t) : r1_base;
        ys[t] = (device const float *) (src1 + (uint64_t) rt * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13);
    }

    device const block_e8g2 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8g2 *) ((device char *) src0 + offset0);
    }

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

    float sumf[nr0][nr1];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        FOR_UNROLL (short t = 0; t < nr1; ++t) {
            sumf[row][t] = 0.f;
        }
    }

    for (int ib = 0; ib < nb; ++ib) {
        half4 vr0[nr1];
        half4 vr1[nr1];
        FOR_UNROLL (short t = 0; t < nr1; ++t) {
            if (t < nr1_act) {
                device const uint4 * yb4 = (device const uint4 *) (ys[t] + ib * QK_E8G2 + tiisg * 8);
                const float4 y0 = as_type<float4>(yb4[0] ^ rht_m0);
                const float4 y1 = as_type<float4>(yb4[1] ^ rht_m1);
                float v[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
                ggml_metal_e8g2_warp_fwht256(v, tiisg);
                vr0[t] = half4(v[0] * 0.0625f, v[1] * 0.0625f, v[2] * 0.0625f, v[3] * 0.0625f);
                vr1[t] = half4(v[4] * 0.0625f, v[5] * 0.0625f, v[6] * 0.0625f, v[7] * 0.0625f);
            } else {
                vr0[t] = half4(0.h);
                vr1[t] = half4(0.h);
            }
        }

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_e8g2 * xb = ax[row] + ib;
            const ushort code = xb->qs[tiisg];
            const ushort idx2 = (code & 0xFFu) * 2u;
            const ushort sgn  = code >> 8;
            const float  d    = float(xb->d);

            const ushort4 m0 = ushort4(
                (sgn & 0x01u) << 15,
                (sgn & 0x02u) << 14,
                (sgn & 0x04u) << 13,
                (sgn & 0x08u) << 12);
            const ushort4 m1 = ushort4(
                (sgn & 0x10u) << 11,
                (sgn & 0x20u) << 10,
                (sgn & 0x40u) <<  9,
                (sgn & 0x80u) <<  8);

            const half4 w0 = as_type<half4>(s_cb[idx2 + 0] ^ m0);
            const half4 w1 = as_type<half4>(s_cb[idx2 + 1] ^ m1);

            FOR_UNROLL (short t = 0; t < nr1; ++t) {
                const float acc = float(dot(w0, vr0[t]) + dot(w1, vr1[t]));
                sumf[row][t] = fma(d, acc, sumf[row][t]);
            }
        }
    }

    device float * dst_base = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1;
    FOR_UNROLL (short t = 0; t < nr1; ++t) {
        if (t < nr1_act) {
            device float * dst_f32 = dst_base + (uint64_t) (r1_base + t) * args.ne0;
            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                const float tot = simd_sum(sumf[row][t]);
                if (tiisg == 0 && first_row + row < args.ne01) {
                    dst_f32[first_row + row] = tot;
                }
            }
        }
    }
}

[[host_name("kernel_mul_mv_e8g2_f32")]]
kernel void kernel_mul_mv_e8g2_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8g2_f32_impl<N_R0_E8G2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8g2_f32_r1_4")]]
kernel void kernel_mul_mv_e8g2_f32_r1_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8g2_f32_r1_impl<4, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8g2_f32_r1_8")]]
kernel void kernel_mul_mv_e8g2_f32_r1_8(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8g2_f32_r1_impl<4, 8>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}


template<int nr0, typename args_t>
void kernel_mul_mv_e8rm13_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const short tiitg = sgitg * 32 + tiisg;
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8rm13_cb_u16;
    threadgroup ushort4 * s_cb  = (threadgroup ushort4 *) shmem;
    threadgroup uchar   * s_sgn = (threadgroup uchar   *) (shmem + 4096);
    for (short i = tiitg; i < 512; i += NSG * 32) {
        s_cb[i] = cb_u4[i];
    }
    if (tiitg < 32) {
        s_sgn[tiitg] = ggml_e8rm13_sign_mask[tiitg];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00 / QK_E8RM13;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset1 = r1 * args.nb11 + (i12) * args.nb12 + (i13) * args.nb13;
    device const float * y = (device const float *) (src1 + offset1);

    device const block_e8rm13 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8rm13 *) ((device char *) src0 + offset0);
    }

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

    const ushort hs_lo_idx   = tiisg >> 1;
    const ushort hs_lo_shift = (tiisg & 1u) << 2;
    const ushort hs_hi_idx   = tiisg >> 3;
    const ushort hs_hi_shift = tiisg & 7u;

    float sumf[nr0] = { 0.f };

    for (int ib = 0; ib < nb; ++ib) {
        device const uint4 * yb4 = (device const uint4 *) (y + ib * QK_E8RM13 + tiisg * 8);
        const float4 y0 = as_type<float4>(yb4[0] ^ rht_m0);
        const float4 y1 = as_type<float4>(yb4[1] ^ rht_m1);
        float v[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
        ggml_metal_e8g2_warp_fwht256(v, tiisg);
        const half4 vr0 = half4(v[0] * 0.0625f, v[1] * 0.0625f, v[2] * 0.0625f, v[3] * 0.0625f);
        const half4 vr1 = half4(v[4] * 0.0625f, v[5] * 0.0625f, v[6] * 0.0625f, v[7] * 0.0625f);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_e8rm13 * xb = ax[row] + ib;
            const ushort idx2 = ushort(xb->qs[tiisg]) * 2u;
            const ushort s_lo = (xb->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
            const ushort s_hi = (xb->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
            const ushort sgn  = s_sgn[s_lo | (s_hi << 4)];
            const float  d    = float(xb->d);

            const ushort4 m0 = ushort4(
                (sgn & 0x01u) << 15,
                (sgn & 0x02u) << 14,
                (sgn & 0x04u) << 13,
                (sgn & 0x08u) << 12);
            const ushort4 m1 = ushort4(
                (sgn & 0x10u) << 11,
                (sgn & 0x20u) << 10,
                (sgn & 0x40u) <<  9,
                (sgn & 0x80u) <<  8);

            const half4 w0 = as_type<half4>(s_cb[idx2 + 0] ^ m0);
            const half4 w1 = as_type<half4>(s_cb[idx2 + 1] ^ m1);

            const float acc = float(dot(w0, vr0) + dot(w1, vr1));
            sumf[row] = fma(d, acc, sumf[row]);
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

template<int nr0, int nr1>
void kernel_mul_mv_e8rm13_f32_r1_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const short tiitg = sgitg * 32 + tiisg;
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8rm13_cb_u16;
    threadgroup ushort4 * s_cb  = (threadgroup ushort4 *) shmem;
    threadgroup uchar   * s_sgn = (threadgroup uchar   *) (shmem + 4096);
    for (short i = tiitg; i < 512; i += NSG * 32) {
        s_cb[i] = cb_u4[i];
    }
    if (tiitg < 32) {
        s_sgn[tiitg] = ggml_e8rm13_sign_mask[tiitg];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00 / QK_E8RM13;
    const int r0 = tgpig.x;
    const int r1_base = tgpig.y * nr1;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const short nr1_act = (short) min(nr1, args.ne11 - r1_base);
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    device const float * ys[nr1];
    FOR_UNROLL (int t = 0; t < nr1; ++t) {
        const int rt = (t < nr1_act) ? (r1_base + t) : r1_base;
        ys[t] = (device const float *) (src1 + (uint64_t) rt * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13);
    }

    device const block_e8rm13 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8rm13 *) ((device char *) src0 + offset0);
    }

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

    const ushort hs_lo_idx   = tiisg >> 1;
    const ushort hs_lo_shift = (tiisg & 1u) << 2;
    const ushort hs_hi_idx   = tiisg >> 3;
    const ushort hs_hi_shift = tiisg & 7u;

    float sumf[nr0][nr1];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        FOR_UNROLL (short t = 0; t < nr1; ++t) {
            sumf[row][t] = 0.f;
        }
    }

    for (int ib = 0; ib < nb; ++ib) {
        half4 vr0[nr1];
        half4 vr1[nr1];
        FOR_UNROLL (short t = 0; t < nr1; ++t) {
            if (t < nr1_act) {
                device const uint4 * yb4 = (device const uint4 *) (ys[t] + ib * QK_E8RM13 + tiisg * 8);
                const float4 y0 = as_type<float4>(yb4[0] ^ rht_m0);
                const float4 y1 = as_type<float4>(yb4[1] ^ rht_m1);
                float v[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
                ggml_metal_e8g2_warp_fwht256(v, tiisg);
                vr0[t] = half4(v[0] * 0.0625f, v[1] * 0.0625f, v[2] * 0.0625f, v[3] * 0.0625f);
                vr1[t] = half4(v[4] * 0.0625f, v[5] * 0.0625f, v[6] * 0.0625f, v[7] * 0.0625f);
            } else {
                vr0[t] = half4(0.h);
                vr1[t] = half4(0.h);
            }
        }

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_e8rm13 * xb = ax[row] + ib;
            const ushort idx2 = ushort(xb->qs[tiisg]) * 2u;
            const ushort s_lo = (xb->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
            const ushort s_hi = (xb->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
            const ushort sgn  = s_sgn[s_lo | (s_hi << 4)];
            const float  d    = float(xb->d);

            const ushort4 m0 = ushort4(
                (sgn & 0x01u) << 15,
                (sgn & 0x02u) << 14,
                (sgn & 0x04u) << 13,
                (sgn & 0x08u) << 12);
            const ushort4 m1 = ushort4(
                (sgn & 0x10u) << 11,
                (sgn & 0x20u) << 10,
                (sgn & 0x40u) <<  9,
                (sgn & 0x80u) <<  8);

            const half4 w0 = as_type<half4>(s_cb[idx2 + 0] ^ m0);
            const half4 w1 = as_type<half4>(s_cb[idx2 + 1] ^ m1);

            FOR_UNROLL (short t = 0; t < nr1; ++t) {
                const float acc = float(dot(w0, vr0[t]) + dot(w1, vr1[t]));
                sumf[row][t] = fma(d, acc, sumf[row][t]);
            }
        }
    }

    device float * dst_base = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1;
    FOR_UNROLL (short t = 0; t < nr1; ++t) {
        if (t < nr1_act) {
            device float * dst_f32 = dst_base + (uint64_t) (r1_base + t) * args.ne0;
            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                const float tot = simd_sum(sumf[row][t]);
                if (tiisg == 0 && first_row + row < args.ne01) {
                    dst_f32[first_row + row] = tot;
                }
            }
        }
    }
}

[[host_name("kernel_mul_mv_e8rm13_f32")]]
kernel void kernel_mul_mv_e8rm13_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8rm13_f32_impl<N_R0_E8RM13, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8rm13_f32_r1_4")]]
kernel void kernel_mul_mv_e8rm13_f32_r1_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8rm13_f32_r1_impl<4, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8rm13_f32_r1_8")]]
kernel void kernel_mul_mv_e8rm13_f32_r1_8(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8rm13_f32_r1_impl<4, 8>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}"""


def patch_all(root: Path) -> None:
    # 1. Bump N_R0_E8G2 & N_R0_E8RM13 from 4 -> 8
    impl_h = root / "ggml/src/ggml-metal/ggml-metal-impl.h"
    replace_once(
        impl_h,
        """#define N_R0_E8G2 4
#define N_SG_E8G2 2

#define N_R0_E8RM13 4
#define N_SG_E8RM13 2""",
        """#define N_R0_E8G2 8
#define N_SG_E8G2 2

#define N_R0_E8RM13 8
#define N_SG_E8RM13 2""",
        guard="#define N_R0_E8G2 8",
    )

    # 2. Replace E8G2 & E8RM13 mul_mv kernels in mul_mv.metal
    mul_mv = root / "ggml/src/ggml-metal/kernels/mul_mv.metal"
    txt = mul_mv.read_text(encoding="utf-8")
    if "kernel_mul_mv_e8g2_f32_r1_4" not in txt:
        start_anchor = "template<int nr0, typename args_t>\nvoid kernel_mul_mv_e8g2_f32_impl("
        end_anchor = "    kernel_mul_mv_e8rm13_f32_impl<N_R0_E8RM13, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);\n}"
        i0 = txt.index(start_anchor)
        i1 = txt.index(end_anchor, i0) + len(end_anchor)
        mul_mv.write_text(txt[:i0] + NEW_E8G2_E8RM13_MV + txt[i1:], encoding="utf-8")
        print(f"[ok]   {mul_mv} (threadgroup s_cb + half4 + r1_4/r1_8)")
    else:
        print(f"[skip] {mul_mv} (already patched)")

    # 3. Update ggml-metal-common.cpp default thresholds: MM_MIN_N=16, MM_ID_MIN_N=32
    common_cpp = root / "ggml/src/ggml-metal/ggml-metal-common.cpp"
    replace_once(
        common_cpp,
        """        static const int min_n = []() {
            const char * e = getenv("GEOTIER_E8_MM_MIN_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 1) : 2;
        }();""",
        """        static const int min_n = []() {
            const char * e = getenv("GEOTIER_E8_MM_MIN_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 1) : 16;
        }();""",
        guard="return e ? (atoi(e) > 0 ? atoi(e) : 1) : 16;",
    )
    replace_once(
        common_cpp,
        """        static const int min_n = []() {
            const char * e = getenv("GEOTIER_E8RM13_MM_ID_MIN_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 1) : 4;
        }();""",
        """        static const int min_n = []() {
            const char * e = getenv("GEOTIER_E8RM13_MM_ID_MIN_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 1) : 32;
        }();""",
        guard="return e ? (atoi(e) > 0 ? atoi(e) : 1) : 32;",
    )

    # 4. Wire smem + r1_4 / r1_8 in ggml-metal-device.cpp (both mul_mv and mul_mv_id)
    dev_cpp = root / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    dev_txt = dev_cpp.read_text(encoding="utf-8")
    old_block = """        case GGML_TYPE_E8G2:
            {
                nsg  = N_SG_E8G2;
                nr0  = N_R0_E8G2;
            } break;
        case GGML_TYPE_E8RM13:
            {
                nsg  = N_SG_E8RM13;
                nr0  = N_R0_E8RM13;
            } break;"""
    if dev_txt.count(old_block) == 2:
        # First occurrence is get_pipeline_mul_mv (supports r1_4 / r1_8)
        new_mv_block = """        case GGML_TYPE_E8G2:
            {
                nsg  = N_SG_E8G2;
                smem = 4096;
                if (ne11 >= 5) {
                    nr0 = 4;
                    nr1 = 8;
                    suffix = "_r1_8";
                } else if (ne11 >= 2) {
                    nr0 = 4;
                    nr1 = 4;
                    suffix = "_r1_4";
                } else {
                    nr0 = N_R0_E8G2;
                }
            } break;
        case GGML_TYPE_E8RM13:
            {
                nsg  = N_SG_E8RM13;
                smem = 4224;
                if (ne11 >= 5) {
                    nr0 = 4;
                    nr1 = 8;
                    suffix = "_r1_8";
                } else if (ne11 >= 2) {
                    nr0 = 4;
                    nr1 = 4;
                    suffix = "_r1_4";
                } else {
                    nr0 = N_R0_E8RM13;
                }
            } break;"""
        # Second occurrence is get_pipeline_mul_mv_id (uses s_cb + s_sgn smem!)
        new_mvid_block = """        case GGML_TYPE_E8G2:
            {
                nsg  = N_SG_E8G2;
                nr0  = N_R0_E8G2;
                smem = 4096;
            } break;
        case GGML_TYPE_E8RM13:
            {
                nsg  = N_SG_E8RM13;
                nr0  = N_R0_E8RM13;
                smem = 4224;
            } break;"""
        dev_txt = dev_txt.replace(old_block, new_mv_block, 1)
        dev_txt = dev_txt.replace(old_block, new_mvid_block, 1)
        dev_cpp.write_text(dev_txt, encoding="utf-8")
        print(f"[ok]   {dev_cpp} (wired smem + r1_4/r1_8 for mul_mv & smem for mul_mv_id)")
    elif 'suffix = "_r1_8";' in dev_txt:
        print(f"[skip] {dev_cpp} (already patched)")
    else:
        raise RuntimeError(f"Expected 2 occurrences of E8G2/E8RM13 switch block in {dev_cpp}, found {dev_txt.count(old_block)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_all(args.llama_cpp_root)
    print("DONE: GeoTier v12.5 fast threadgroup-SRAM + half4 + r1_4/r1_8 Metal kernels patched.")


if __name__ == "__main__":
    main()
