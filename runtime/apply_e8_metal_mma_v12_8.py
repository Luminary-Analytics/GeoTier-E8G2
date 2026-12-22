#!/usr/bin/env python3
"""
GeoTier v12.8: Hardware Few-Row `simdgroup_matrix` Metal MMA (`mul_mv_mma`, n = 2..16)
for `GGML_TYPE_E8G2` & `GGML_TYPE_E8RM13` (using Pre-Rotated L2-Cached `y_rot`).

Why this is a massive leap on Apple Silicon (M1–M4 / M3 Ultra):
- Each 8D E8G2 / E8RM13 codebook entry (8 weights) maps 1-to-1 onto an 8x8
  `simdgroup_half8x8` K-tile!
- Lane `(fm, fn)` decodes just ONE `half2` (4 B) from the codebook, flips 2 sign bits,
  loads 2 pre-rotated `half`s from L2-cached `y_rot`, and runs hardware
  `simdgroup_multiply_accumulate(half8x8, half8x8 -> float8x8)` with ZERO FWHTs,
  ZERO shuffles, ZERO barriers inside the K-loop, and full NSG K-splitting across
  all 80 M3 Ultra GPU cores!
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


MMA_E8_KERNELS = r"""
// =================== GeoTier v12.8: Few-Row Hardware MMA for E8G2 & E8RM13 ===================
// Expects `src1` to be pre-rotated contiguous `half` `y_rot` (`1/16`-orthonormal FWHT).
// Each 256-weight block has 32 8D groups; each 8D group maps 1-to-1 to an 8x8 MMA K-step!

template<short NT, short RT>
kernel void kernel_mul_mv_mma_e8g2(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_e8g2 * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_e8g2 *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    device const half * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r = min(tile.i11 + 8*rt + tile.fn + e, args.ne11 - 1);
            y[rt][e] = (device const half *) (src1 + tile.offset1 + (uint64_t) r * args.nb11);
        }
    }

    constant ushort2 * cb_u2 = (constant ushort2 *) ggml_e8g2_cb_u16;
    const ushort sub_pair = ushort(tile.fn >> 1);
    const ushort m_lo_bit = ushort(1u << tile.fn);
    const ushort m_hi_bit = ushort(1u << (tile.fn + 1));

    float acc[RT][NT][2] = {};
    const int nb = args.ne00 / QK_E8G2;

    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const block_e8g2 * bx[NT];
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

        const int b_base = ib * QK_E8G2 + tile.fm;

        FOR_UNROLL (short g = 0; g < 32; ++g) {
            const int k_off = b_base + g * 8;
            simdgroup_half8x8 mb[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mb[rt].thread_elements()[0] = y[rt][0][k_off];
                mb[rt].thread_elements()[1] = y[rt][1][k_off];
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const ushort code = bx[t]->qs[g];
                const ushort idx4 = (code & 0xFFu) * 4u + sub_pair;
                const ushort sgn  = code >> 8;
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

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template<short NT, short RT>
kernel void kernel_mul_mv_mma_e8rm13(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_e8rm13 * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_e8rm13 *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    device const half * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r = min(tile.i11 + 8*rt + tile.fn + e, args.ne11 - 1);
            y[rt][e] = (device const half *) (src1 + tile.offset1 + (uint64_t) r * args.nb11);
        }
    }

    constant ushort2 * cb_u2 = (constant ushort2 *) ggml_e8rm13_cb_u16;
    const ushort sub_pair = ushort(tile.fn >> 1);
    const ushort m_lo_bit = ushort(1u << tile.fn);
    const ushort m_hi_bit = ushort(1u << (tile.fn + 1));

    float acc[RT][NT][2] = {};
    const int nb = args.ne00 / QK_E8RM13;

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

        const int b_base = ib * QK_E8RM13 + tile.fm;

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

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_e8g2_f32_nt1_rt1")]]   kernel mul_mv_mma_t kernel_mul_mv_mma_e8g2<1, 1>;
template [[host_name("kernel_mul_mv_mma_e8g2_f32_nt2_rt1")]]   kernel mul_mv_mma_t kernel_mul_mv_mma_e8g2<2, 1>;
template [[host_name("kernel_mul_mv_mma_e8g2_f32_nt4_rt1")]]   kernel mul_mv_mma_t kernel_mul_mv_mma_e8g2<4, 1>;
template [[host_name("kernel_mul_mv_mma_e8g2_f32_nt1_rt2")]]   kernel mul_mv_mma_t kernel_mul_mv_mma_e8g2<1, 2>;
template [[host_name("kernel_mul_mv_mma_e8g2_f32_nt2_rt2")]]   kernel mul_mv_mma_t kernel_mul_mv_mma_e8g2<2, 2>;
template [[host_name("kernel_mul_mv_mma_e8g2_f32_nt4_rt2")]]   kernel mul_mv_mma_t kernel_mul_mv_mma_e8g2<4, 2>;

template [[host_name("kernel_mul_mv_mma_e8rm13_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_e8rm13<1, 1>;
template [[host_name("kernel_mul_mv_mma_e8rm13_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_e8rm13<2, 1>;
template [[host_name("kernel_mul_mv_mma_e8rm13_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_e8rm13<4, 1>;
template [[host_name("kernel_mul_mv_mma_e8rm13_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_e8rm13<1, 2>;
template [[host_name("kernel_mul_mv_mma_e8rm13_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_e8rm13<2, 2>;
template [[host_name("kernel_mul_mv_mma_e8rm13_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_e8rm13<4, 2>;
"""


def patch_all(root: Path) -> None:
    # 1. mul_mv_mma.metal: include codebook headers & append E8G2/E8RM13 MMA kernels
    mma_metal = root / "ggml/src/ggml-metal/kernels/mul_mv_mma.metal"
    replace_once(
        mma_metal,
        '#include "common.h"\n#include "dequantize.h"',
        '#include "common.h"\n#include "dequantize.h"\n#include "e8g2_cb.h"\n#include "e8rm13_cb.h"',
        guard='#include "e8g2_cb.h"',
    )
    txt = mma_metal.read_text(encoding="utf-8")
    if "kernel_mul_mv_mma_e8g2" not in txt:
        mma_metal.write_text(txt.rstrip() + "\n" + MMA_E8_KERNELS.lstrip(), encoding="utf-8")
        print(f"[ok]   {mma_metal} (+kernel_mul_mv_mma_e8g2, +kernel_mul_mv_mma_e8rm13)")
    else:
        print(f"[skip] {mma_metal} (already patched)")

    # 2. ggml-metal-common.cpp: register E8G2 & E8RM13 in mul_mv_mma helpers
    common_cpp = root / "ggml/src/ggml-metal/ggml-metal-common.cpp"
    replace_once(
        common_cpp,
        """        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_F8_E4M3:
            return true;""",
        """        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_E8G2:
        case GGML_TYPE_E8RM13:
            return true;""",
        guard="case GGML_TYPE_E8G2:\n        case GGML_TYPE_E8RM13:\n            return true;",
    )
    replace_once(
        common_cpp,
        """    if (type == GGML_TYPE_F8_E4M3) {
        return 32;
    }""",
        """    if (type == GGML_TYPE_F8_E4M3) {
        return 32;
    }
    if (type == GGML_TYPE_E8G2 || type == GGML_TYPE_E8RM13) {
        return 256;
    }""",
        guard="if (type == GGML_TYPE_E8G2 || type == GGML_TYPE_E8RM13) {\n        return 256;",
    )

    # 3. ggml-metal-ops.cpp: pre-rotate y_rot inside ggml_metal_op_mul_mat_mma for E8G2/E8RM13
    ops_cpp = root / "ggml/src/ggml-metal/ggml-metal-ops.cpp"
    replace_once(
        ops_cpp,
        """    // the MMA store adds the residual when the table fuses the ADD after this mat-mul
    const int  n_fuse   = ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD);
    const bool fuse_add = n_fuse > 1;

    const ggml_tensor * dst = op;
    const ggml_tensor * res = dst;

    if (fuse_add) {
        dst = ctx->node(idx + n_fuse - 1);
        // the residual is the other operand of the ADD, by identity: it can itself be a MUL_MAT output
        res = dst->src[0] == op ? dst->src[1] : dst->src[0];
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_auto(lib, op, fuse_add);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ (int16_t) (ne12/ne02),
        /*.r3    =*/ (int16_t) (ne13/ne03),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),        3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res),        4);""",
        """    const bool is_e8_prerot =
        (op->src[0]->type == GGML_TYPE_E8G2 || op->src[0]->type == GGML_TYPE_E8RM13) &&
        op->src[1]->type == GGML_TYPE_F32 && (ne00 % 256 == 0);

    // the MMA store adds the residual when the table fuses the ADD after this mat-mul
    const int  n_fuse   = is_e8_prerot ? 1 : ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD);
    const bool fuse_add = n_fuse > 1;

    const ggml_tensor * dst = op;
    const ggml_tensor * res = dst;

    if (fuse_add) {
        dst = ctx->node(idx + n_fuse - 1);
        // the residual is the other operand of the ADD, by identity: it can itself be a MUL_MAT output
        res = dst->src[0] == op ? dst->src[1] : dst->src[0];
    }

    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_op   = ggml_metal_get_buffer_id(op);
    uint64_t use_nb10 = nb10, use_nb11 = nb11, use_nb12 = nb12, use_nb13 = nb13;

    if (is_e8_prerot) {
        ggml_metal_buffer_id bid_yrot = bid_op;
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

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_auto(lib, op, fuse_add);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ use_nb10,
        /*.nb11  =*/ use_nb11,
        /*.nb12  =*/ use_nb12,
        /*.nb13  =*/ use_nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ (int16_t) (ne12/ne02),
        /*.r3    =*/ (int16_t) (ne13/ne03),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1,                             2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),        3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res),        4);""",
        guard="ggml_metal_buffer_id bid_op   = ggml_metal_get_buffer_id(op);",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_all(args.llama_cpp_root)
    print("DONE: GeoTier v12.8 Metal few-row hardware MMA (mul_mv_mma) for E8G2 & E8RM13 patched.")


if __name__ == "__main__":
    main()
