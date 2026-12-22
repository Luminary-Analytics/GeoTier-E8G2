#!/usr/bin/env python3
"""
GeoTier v12.6: Zero-Shmem High-Occupancy `half4`-FWHT Metal Kernels for E8G2 & E8RM13.

Key lessons learned from v12.5 M3 Ultra microbenchmarks:
- Any `threadgroup` memory (>0 B) or `N_R0=8` cuts M3 GPU occupancy 4x (82 us -> 351 us!).
- Keeping `smem = 0` and `N_R0 = 4, N_SG = 2` preserves 100% M3 GPU occupancy (like Q4_0's 829 GB/s).
- Replacing 40 scalar `float` `simd_shuffle_xor`s in `warp_fwht256` with 10 vectorized `half4`
  `simd_shuffle_xor`s cuts FWHT ALU & register pressure 4x, paired with native 2x-throughput
  `half4` dot products.
- For `ne11 = 2..15`, zero-shmem `r1_4` (`nr0 = 2, nr1 = 4`, only 8 float accumulators, 1024 TGs)
  reuses each weight load across 4 tokens without spilling registers or starving GPU cores.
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


V12_6_MV_BLOCK = r"""static inline void ggml_metal_e8g2_warp_fwht256_h4(thread half4 & h0, thread half4 & h1, ushort tiisg) {
    h0 = half4(h0.x + h0.y, h0.x - h0.y, h0.z + h0.w, h0.z - h0.w);
    h1 = half4(h1.x + h1.y, h1.x - h1.y, h1.z + h1.w, h1.z - h1.w);
    h0 = half4(h0.x + h0.z, h0.y + h0.w, h0.x - h0.z, h0.y - h0.w);
    h1 = half4(h1.x + h1.z, h1.y + h1.w, h1.x - h1.z, h1.y - h1.w);
    {
        const half4 t = h0;
        h0 = t + h1;
        h1 = t - h1;
    }
    FOR_UNROLL (ushort step = 0; step < 5; ++step) {
        const ushort mask = 1u << step;
        const bool hi = (tiisg & mask) != 0;
        const half4 p0 = simd_shuffle_xor(h0, mask);
        const half4 p1 = simd_shuffle_xor(h1, mask);
        h0 = hi ? (p0 - h0) : (h0 + p0);
        h1 = hi ? (p1 - h1) : (h1 + p1);
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_e8g2_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    (void) shmem;
    const short NSG = FC_mul_mv_nsg;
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
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8g2_cb_u16;

    float sumf[nr0] = { 0.f };

    for (int ib = 0; ib < nb; ++ib) {
        device const uint4 * yb4 = (device const uint4 *) (y + ib * QK_E8G2 + tiisg * 8);
        half4 vr0 = half4(as_type<float4>(yb4[0] ^ rht_m0) * 0.0625f);
        half4 vr1 = half4(as_type<float4>(yb4[1] ^ rht_m1) * 0.0625f);
        ggml_metal_e8g2_warp_fwht256_h4(vr0, vr1, tiisg);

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

            const half4 w0 = as_type<half4>(cb_u4[idx2 + 0] ^ m0);
            const half4 w1 = as_type<half4>(cb_u4[idx2 + 1] ^ m1);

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
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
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
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8g2_cb_u16;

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
                half4 h0 = half4(as_type<float4>(yb4[0] ^ rht_m0) * 0.0625f);
                half4 h1 = half4(as_type<float4>(yb4[1] ^ rht_m1) * 0.0625f);
                ggml_metal_e8g2_warp_fwht256_h4(h0, h1, tiisg);
                vr0[t] = h0;
                vr1[t] = h1;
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

            const half4 w0 = as_type<half4>(cb_u4[idx2 + 0] ^ m0);
            const half4 w1 = as_type<half4>(cb_u4[idx2 + 1] ^ m1);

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
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8g2_f32_impl<N_R0_E8G2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8g2_f32_r1_4")]]
kernel void kernel_mul_mv_e8g2_f32_r1_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8g2_f32_r1_impl<2, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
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
    (void) shmem;
    const short NSG = FC_mul_mv_nsg;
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
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8rm13_cb_u16;

    const ushort hs_lo_idx   = tiisg >> 1;
    const ushort hs_lo_shift = (tiisg & 1u) << 2;
    const ushort hs_hi_idx   = tiisg >> 3;
    const ushort hs_hi_shift = tiisg & 7u;

    float sumf[nr0] = { 0.f };

    for (int ib = 0; ib < nb; ++ib) {
        device const uint4 * yb4 = (device const uint4 *) (y + ib * QK_E8RM13 + tiisg * 8);
        half4 vr0 = half4(as_type<float4>(yb4[0] ^ rht_m0) * 0.0625f);
        half4 vr1 = half4(as_type<float4>(yb4[1] ^ rht_m1) * 0.0625f);
        ggml_metal_e8g2_warp_fwht256_h4(vr0, vr1, tiisg);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_e8rm13 * xb = ax[row] + ib;
            const ushort idx2 = ushort(xb->qs[tiisg]) * 2u;
            const ushort s_lo = (xb->hs_lo[hs_lo_idx] >> hs_lo_shift) & 0x0Fu;
            const ushort s_hi = (xb->hs_hi[hs_hi_idx] >> hs_hi_shift) & 0x01u;
            const ushort sgn  = ggml_e8rm13_sign_mask[s_lo | (s_hi << 4)];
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

            const half4 w0 = as_type<half4>(cb_u4[idx2 + 0] ^ m0);
            const half4 w1 = as_type<half4>(cb_u4[idx2 + 1] ^ m1);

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
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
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
    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8rm13_cb_u16;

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
                half4 h0 = half4(as_type<float4>(yb4[0] ^ rht_m0) * 0.0625f);
                half4 h1 = half4(as_type<float4>(yb4[1] ^ rht_m1) * 0.0625f);
                ggml_metal_e8g2_warp_fwht256_h4(h0, h1, tiisg);
                vr0[t] = h0;
                vr1[t] = h1;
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
            const ushort sgn  = ggml_e8rm13_sign_mask[s_lo | (s_hi << 4)];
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

            const half4 w0 = as_type<half4>(cb_u4[idx2 + 0] ^ m0);
            const half4 w1 = as_type<half4>(cb_u4[idx2 + 1] ^ m1);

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
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8rm13_f32_impl<N_R0_E8RM13, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8rm13_f32_r1_4")]]
kernel void kernel_mul_mv_e8rm13_f32_r1_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8rm13_f32_r1_impl<2, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}"""


def patch_all(root: Path) -> None:
    # 1. Restore N_R0_E8G2 = 4, N_R0_E8RM13 = 4 (100% M3 GPU occupancy!)
    impl_h = root / "ggml/src/ggml-metal/ggml-metal-impl.h"
    replace_once(
        impl_h,
        """#define N_R0_E8G2 8
#define N_SG_E8G2 2

#define N_R0_E8RM13 8
#define N_SG_E8RM13 2""",
        """#define N_R0_E8G2 4
#define N_SG_E8G2 2

#define N_R0_E8RM13 4
#define N_SG_E8RM13 2""",
        guard="#define N_R0_E8G2 4",
    )

    # 2. Replace E8G2 & E8RM13 mul_mv kernels in mul_mv.metal
    mul_mv = root / "ggml/src/ggml-metal/kernels/mul_mv.metal"
    txt = mul_mv.read_text(encoding="utf-8")
    start_anchor = "template<int nr0, typename args_t>\nvoid kernel_mul_mv_e8g2_f32_impl("
    if "ggml_metal_e8g2_warp_fwht256_h4" not in txt:
        end_anchor = '    kernel_mul_mv_e8rm13_f32_r1_impl<4, 8>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);\n}'
        i0 = txt.index(start_anchor)
        i1 = txt.index(end_anchor, i0) + len(end_anchor)
        mul_mv.write_text(txt[:i0] + V12_6_MV_BLOCK + txt[i1:], encoding="utf-8")
        print(f"[ok]   {mul_mv} (zero-shmem half4-FWHT + zero-shmem nr0=2,nr1=4 r1_4)")
    else:
        print(f"[skip] {mul_mv} (already patched)")

    # 3. Update ggml-metal-device.cpp: smem = 0, use r1_4 (nr0=2, nr1=4) for ne11 = 2..15
    dev_cpp = root / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    replace_once(
        dev_cpp,
        """        case GGML_TYPE_E8G2:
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
            } break;""",
        """        case GGML_TYPE_E8G2:
            {
                nsg  = N_SG_E8G2;
                if (ne11 >= 2) {
                    nr0 = 2;
                    nr1 = 4;
                    suffix = "_r1_4";
                } else {
                    nr0 = N_R0_E8G2;
                }
            } break;
        case GGML_TYPE_E8RM13:
            {
                nsg  = N_SG_E8RM13;
                if (ne11 >= 2) {
                    nr0 = 2;
                    nr1 = 4;
                    suffix = "_r1_4";
                } else {
                    nr0 = N_R0_E8RM13;
                }
            } break;""",
        guard='nr0 = 2;\n                    nr1 = 4;\n                    suffix = "_r1_4";',
    )
    replace_once(
        dev_cpp,
        """        case GGML_TYPE_E8G2:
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
            } break;""",
        """        case GGML_TYPE_E8G2:
            {
                nsg  = N_SG_E8G2;
                nr0  = N_R0_E8G2;
            } break;
        case GGML_TYPE_E8RM13:
            {
                nsg  = N_SG_E8RM13;
                nr0  = N_R0_E8RM13;
            } break;""",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_all(args.llama_cpp_root)
    print("DONE: GeoTier v12.6 zero-shmem half4-FWHT + r1_4 Metal kernels patched.")


if __name__ == "__main__":
    main()
