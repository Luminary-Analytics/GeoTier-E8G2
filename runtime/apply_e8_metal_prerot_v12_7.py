#!/usr/bin/env python3
"""
GeoTier v12.7: Pre-Rotated `y_rot` (Zero-FWHT Inner Loop!) for Apple Silicon Metal E8G2 & E8RM13.

Root cause proved by v12.6 M3 Ultra microbenchmarks:
- On `m=4096, k=14336`, `mul_mv_e8g2`/`mul_mv_e8rm13` were 73% compute-bound recomputing
  the exact same 256-point `RHT+FWHT(y)` 1,024–16,384 times across simdgroups!
- Meanwhile, the entire input vector `y` is only 28 KB (`n=1`) to 229 KB (`n=8`) in FP16,
  fitting 100% inside M3 Ultra's L2 cache.

This patch adds a tiny 1-pass `kernel_e8_prerot_f32_f16` using ggml-metal's built-in
per-op fleeting scratch (`ggml_backend_metal_buffer_type_get_alloc_size`), rotating `src1`
EXACTLY ONCE into contiguous `half` `y_rot` (`1/16`-orthonormal FWHT) before `MUL_MAT` (`mul_mv`
`n=1`, `r1_4` `n=2..4`, `r1_8` `n=5..15`) and `MUL_MAT_ID` (`mul_mv_id` `n=1..31`), eliminating
100% of `warp_fwht256` calls and `simd_shuffle_xor`s from all E8G2 & E8RM13 inner loops!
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


PREROT_AND_MV_BLOCK = r"""static inline void ggml_metal_e8g2_warp_fwht256_h4(thread half4 & h0, thread half4 & h1, ushort tiisg) {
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

[[host_name("kernel_e8_prerot_f32_f16")]]
kernel void kernel_e8_prerot_f32_f16(
        constant ggml_metal_kargs_e8_prerot & args,
        device const char * src1,
        device       char * dst_yrot,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int ib = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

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

    device const float * y = (device const float *) (src1 + (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13);
    device const uint4 * yb4 = (device const uint4 *) (y + ib * QK_E8G2 + tiisg * 8);
    half4 h0 = half4(as_type<float4>(yb4[0] ^ rht_m0) * 0.0625f);
    half4 h1 = half4(as_type<float4>(yb4[1] ^ rht_m1) * 0.0625f);
    ggml_metal_e8g2_warp_fwht256_h4(h0, h1, tiisg);

    const uint64_t out_elem = ((uint64_t) im * args.ne11 + (uint64_t) r1) * (uint64_t) args.ne10 + (uint64_t) ib * QK_E8G2 + tiisg * 8;
    device half4 * out4 = (device half4 *) ((device half *) dst_yrot + out_elem);
    out4[0] = h0;
    out4[1] = h1;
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

    const uint64_t offset1 = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    device const half * y = (device const half *) (src1 + offset1);

    device const block_e8g2 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8g2 *) ((device char *) src0 + offset0);
    }

    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8g2_cb_u16;
    float sumf[nr0] = { 0.f };

    for (int ib = 0; ib < nb; ++ib) {
        device const half4 * yr = (device const half4 *) (y + ib * QK_E8G2 + tiisg * 8);
        const half4 vr0 = yr[0];
        const half4 vr1 = yr[1];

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

    device const half * y_base = (device const half *) (src1 + (uint64_t) r1_base * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13);
    const uint64_t y_stride_h = args.nb11 / sizeof(half);

    device const block_e8g2 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8g2 *) ((device char *) src0 + offset0);
    }

    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8g2_cb_u16;

    float sumf[nr0][nr1];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        FOR_UNROLL (short t = 0; t < nr1; ++t) {
            sumf[row][t] = 0.f;
        }
    }

    for (int ib = 0; ib < nb; ++ib) {
        const uint64_t b_off = (uint64_t) ib * QK_E8G2 + tiisg * 8;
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
                if (t < nr1_act) {
                    device const half4 * yr = (device const half4 *) (y_base + (uint64_t) t * y_stride_h + b_off);
                    const float acc = float(dot(w0, yr[0]) + dot(w1, yr[1]));
                    sumf[row][t] = fma(d, acc, sumf[row][t]);
                }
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
    kernel_mul_mv_e8g2_f32_r1_impl<4, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8g2_f32_r1_8")]]
kernel void kernel_mul_mv_e8g2_f32_r1_8(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8g2_f32_r1_impl<2, 8>(args, src0, src1, dst, tgpig, tiisg, sgitg);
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

    const uint64_t offset1 = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    device const half * y = (device const half *) (src1 + offset1);

    device const block_e8rm13 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8rm13 *) ((device char *) src0 + offset0);
    }

    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8rm13_cb_u16;

    const ushort hs_lo_idx   = tiisg >> 1;
    const ushort hs_lo_shift = (tiisg & 1u) << 2;
    const ushort hs_hi_idx   = tiisg >> 3;
    const ushort hs_hi_shift = tiisg & 7u;

    float sumf[nr0] = { 0.f };

    for (int ib = 0; ib < nb; ++ib) {
        device const half4 * yr = (device const half4 *) (y + ib * QK_E8RM13 + tiisg * 8);
        const half4 vr0 = yr[0];
        const half4 vr1 = yr[1];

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

    device const half * y_base = (device const half *) (src1 + (uint64_t) r1_base * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13);
    const uint64_t y_stride_h = args.nb11 / sizeof(half);

    device const block_e8rm13 * ax[nr0];
    FOR_UNROLL (int row = 0; row < nr0; ++row) {
        const int rr = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
        ax[row] = (device const block_e8rm13 *) ((device char *) src0 + offset0);
    }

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
        const uint64_t b_off = (uint64_t) ib * QK_E8RM13 + tiisg * 8;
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
                if (t < nr1_act) {
                    device const half4 * yr = (device const half4 *) (y_base + (uint64_t) t * y_stride_h + b_off);
                    const float acc = float(dot(w0, yr[0]) + dot(w1, yr[1]));
                    sumf[row][t] = fma(d, acc, sumf[row][t]);
                }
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
    kernel_mul_mv_e8rm13_f32_r1_impl<4, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_e8rm13_f32_r1_8")]]
kernel void kernel_mul_mv_e8rm13_f32_r1_8(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8rm13_f32_r1_impl<2, 8>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}"""


def patch_all(root: Path) -> None:
    # 1. ggml-metal-impl.h: add ggml_metal_kargs_e8_prerot
    impl_h = root / "ggml/src/ggml-metal/ggml-metal-impl.h"
    replace_once(
        impl_h,
        "} ggml_metal_kargs_mul_mv;",
        """} ggml_metal_kargs_mul_mv;

typedef struct {
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
} ggml_metal_kargs_e8_prerot;""",
        guard="ggml_metal_kargs_e8_prerot",
    )

    # 2. ggml-metal-device.h & .cpp: add ggml_metal_library_get_pipeline_e8_prerot + wire r1_4/r1_8
    dev_h = root / "ggml/src/ggml-metal/ggml-metal-device.h"
    replace_once(
        dev_h,
        "struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_zero    (ggml_metal_library_t lib);",
        """struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_zero    (ggml_metal_library_t lib);
struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_e8_prerot         (ggml_metal_library_t lib);""",
        guard="ggml_metal_library_get_pipeline_e8_prerot",
    )

    dev_cpp = root / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    replace_once(
        dev_cpp,
        """ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_zero(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_mul_mm_id_zero");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_mul_mm_id_zero", "kernel_mul_mm_id_zero", nullptr);
    }

    return res;
}""",
        """ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_zero(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_mul_mm_id_zero");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_mul_mm_id_zero", "kernel_mul_mm_id_zero", nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_e8_prerot(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_e8_prerot_f32_f16");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_e8_prerot_f32_f16", "kernel_e8_prerot_f32_f16", nullptr);
    }

    return res;
}""",
        guard="ggml_metal_library_get_pipeline_e8_prerot",
    )

    replace_once(
        dev_cpp,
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
        """        case GGML_TYPE_E8G2:
            {
                nsg  = N_SG_E8G2;
                if (ne11 >= 5) {
                    nr0 = 2;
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
                if (ne11 >= 5) {
                    nr0 = 2;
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
        guard='nr0 = 2;\n                    nr1 = 8;\n                    suffix = "_r1_8";',
    )

    # 3. ggml-metal-ops.h + ggml-metal.cpp: extra fleeting scratch for y_rot
    ops_h = root / "ggml/src/ggml-metal/ggml-metal-ops.h"
    replace_once(
        ops_h,
        "size_t ggml_metal_op_mul_mat_id_extra_ids(const struct ggml_tensor * op);",
        """size_t ggml_metal_op_mul_mat_id_extra_ids(const struct ggml_tensor * op);
size_t ggml_metal_op_e8_extra_yrot       (const struct ggml_tensor * op);""",
        guard="ggml_metal_op_e8_extra_yrot",
    )

    metal_cpp = root / "ggml/src/ggml-metal/ggml-metal.cpp"
    replace_once(
        metal_cpp,
        """        case GGML_OP_MUL_MAT_ID:
            {
                res += ggml_metal_op_mul_mat_id_extra_tpe(tensor);
                res += ggml_metal_op_mul_mat_id_extra_ids(tensor);
            } break;""",
        """        case GGML_OP_MUL_MAT:
            {
                res += ggml_metal_op_e8_extra_yrot(tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                res += ggml_metal_op_mul_mat_id_extra_tpe(tensor);
                res += ggml_metal_op_mul_mat_id_extra_ids(tensor);
                res += ggml_metal_op_e8_extra_yrot(tensor);
            } break;""",
        guard="ggml_metal_op_e8_extra_yrot",
    )

    # 4. ggml-metal-ops.cpp: implement ggml_metal_op_e8_extra_yrot + dispatch prerot in mul_mv & mul_mv_id
    ops_cpp = root / "ggml/src/ggml-metal/ggml-metal-ops.cpp"
    replace_once(
        ops_cpp,
        """size_t ggml_metal_op_mul_mat_id_extra_ids(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    // one entry per (expert used, token) pair of ids plus one padding slot per expert
    // (see kernel_mul_mm_id_map0)
    return ggml_type_size(GGML_TYPE_I32)*(ne20*ne21 + ne02);
}""",
        """size_t ggml_metal_op_mul_mat_id_extra_ids(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    // one entry per (expert used, token) pair of ids plus one padding slot per expert
    // (see kernel_mul_mm_id_map0)
    return ggml_type_size(GGML_TYPE_I32)*(ne20*ne21 + ne02);
}

size_t ggml_metal_op_e8_extra_yrot(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) {
        return 0;
    }
    const ggml_type t0 = op->src[0]->type;
    if ((t0 != GGML_TYPE_E8G2 && t0 != GGML_TYPE_E8RM13) || op->src[1]->type != GGML_TYPE_F32) {
        return 0;
    }
    if (op->src[0]->ne[0] % 256 != 0) {
        return 0;
    }
    const size_t raw = (size_t) ggml_nelements(op->src[1]) * sizeof(ggml_fp16_t);
    return ((raw + 255) & ~size_t(255)) + 256;
}""",
        guard="size_t ggml_metal_op_e8_extra_yrot",
    )

    # Dispatch prerot in ggml_metal_op_mul_mat_mv
    replace_once(
        ops_cpp,
        """    ggml_metal_kargs_mul_mv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nr0  =*/ nr0,
        /*.r2   =*/ r2,
        /*.r3   =*/ r3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);""",
        """    const bool is_e8_prerot =
        (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) &&
        op->src[1]->type == GGML_TYPE_F32 && (ne00 % 256 == 0);

    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);
    uint64_t use_nb10 = nb10, use_nb11 = nb11, use_nb12 = nb12, use_nb13 = nb13;

    if (is_e8_prerot) {
        ggml_metal_buffer_id bid_yrot = bid_dst;
        bid_yrot.offs += (ggml_nbytes(op) + 255) & ~size_t(255);

        ggml_metal_kargs_e8_prerot pargs = {
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
        };
        auto pp = ggml_metal_library_get_pipeline_e8_prerot(lib);
        ggml_metal_encoder_set_pipeline(enc, pp);
        ggml_metal_encoder_set_bytes   (enc, &pargs, sizeof(pargs), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_yrot, 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, ne10 / 256, ne11, ne12 * ne13, 32, 1, 1);
        ggml_metal_op_concurrency_reset(ctx);

        bid_src1 = bid_yrot;
        use_nb10 = sizeof(ggml_fp16_t);
        use_nb11 = (uint64_t) ne10 * sizeof(ggml_fp16_t);
        use_nb12 = (uint64_t) ne11 * use_nb11;
        use_nb13 = (uint64_t) ne12 * use_nb12;
    }

    ggml_metal_kargs_mul_mv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ use_nb10,
        /*.nb11 =*/ use_nb11,
        /*.nb12 =*/ use_nb12,
        /*.nb13 =*/ use_nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nr0  =*/ nr0,
        /*.r2   =*/ r2,
        /*.r3   =*/ r3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);""",
        guard="const bool is_e8_prerot =",
    )

    # Dispatch prerot in ggml_metal_op_mul_mat_id (else / mul_mv_id branch)
    replace_once(
        ops_cpp,
        """        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ ne20,
            /*.nei1 =*/ ne21,
            /*.nbi1 =*/ nb21,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nb1  =*/ nb1,
            /*.nr0  =*/ nr0,
        };

        if (ggml_is_quantized(op->src[0]->type)) {
            GGML_ASSERT(ne00 >= nsg*nr0);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer(enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer(enc, bid_src2, 4);""",
        """        const bool is_e8_prerot =
            (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) &&
            op->src[1]->type == GGML_TYPE_F32 && (ne00 % 256 == 0);

        ggml_metal_buffer_id use_bid_src1 = bid_src1;
        uint64_t use_nb10 = nb10, use_nb11 = nb11, use_nb12 = nb12;

        if (is_e8_prerot) {
            ggml_metal_buffer_id bid_yrot = bid_dst;
            const size_t base_extra = ggml_nbytes(op) + ggml_metal_op_mul_mat_id_extra_tpe(op) + ggml_metal_op_mul_mat_id_extra_ids(op);
            bid_yrot.offs += (base_extra + 255) & ~size_t(255);

            ggml_metal_kargs_e8_prerot pargs = {
                /*.ne10 =*/ ne10,
                /*.ne11 =*/ ne11,
                /*.ne12 =*/ ne12,
                /*.nb11 =*/ nb11,
                /*.nb12 =*/ nb12,
                /*.nb13 =*/ nb13,
            };
            auto pp = ggml_metal_library_get_pipeline_e8_prerot(lib);
            ggml_metal_encoder_set_pipeline(enc, pp);
            ggml_metal_encoder_set_bytes   (enc, &pargs, sizeof(pargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_yrot, 2);
            ggml_metal_encoder_dispatch_threadgroups(enc, ne10 / 256, ne11, ne12 * ne13, 32, 1, 1);
            ggml_metal_op_concurrency_reset(ctx);

            use_bid_src1 = bid_yrot;
            use_nb10 = sizeof(ggml_fp16_t);
            use_nb11 = (uint64_t) ne10 * sizeof(ggml_fp16_t);
            use_nb12 = (uint64_t) ne11 * use_nb11;
        }

        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ ne20,
            /*.nei1 =*/ ne21,
            /*.nbi1 =*/ nb21,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ use_nb10,
            /*.nb11 =*/ use_nb11,
            /*.nb12 =*/ use_nb12,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nb1  =*/ nb1,
            /*.nr0  =*/ nr0,
        };

        if (ggml_is_quantized(op->src[0]->type)) {
            GGML_ASSERT(ne00 >= nsg*nr0);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid_src0,     1);
        ggml_metal_encoder_set_buffer(enc, use_bid_src1, 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst,      3);
        ggml_metal_encoder_set_buffer(enc, bid_src2,     4);""",
        guard="ggml_metal_buffer_id use_bid_src1 = bid_src1;",
    )

    # 5. Replace E8G2 & E8RM13 mul_mv kernels in mul_mv.metal with Zero-FWHT pre-rotated versions
    mul_mv = root / "ggml/src/ggml-metal/kernels/mul_mv.metal"
    txt = mul_mv.read_text(encoding="utf-8")
    if "kernel_e8_prerot_f32_f16" not in txt:
        start_anchor = "static inline void ggml_metal_e8g2_warp_fwht256_h4("
        end_anchor = "    kernel_mul_mv_e8rm13_f32_r1_impl<2, 4>(args, src0, src1, dst, tgpig, tiisg, sgitg);\n}"
        i0 = txt.index(start_anchor)
        i1 = txt.index(end_anchor, i0) + len(end_anchor)
        mul_mv.write_text(txt[:i0] + PREROT_AND_MV_BLOCK + txt[i1:], encoding="utf-8")
        print(f"[ok]   {mul_mv} (+kernel_e8_prerot_f32_f16 + Zero-FWHT E8G2/E8RM13 mul_mv & r1_4/r1_8)")
    else:
        print(f"[skip] {mul_mv} (already patched)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_all(args.llama_cpp_root)
    print("DONE: GeoTier v12.7 Pre-Rotated y_rot (Zero-FWHT!) Metal kernels patched.")


if __name__ == "__main__":
    main()
