#!/usr/bin/env python3
"""
GeoTier v12.9: Small-Batch Expert-Grouped Hardware `simdgroup_matrix` MMA (`MUL_MAT_ID`,
`ne21 = 2..16`) for `GGML_TYPE_E8RM13` on Apple Silicon Metal.

Why this is huge for 2.8T Kimi-336E-v2 DSpark verify passes (`ne21 = 4..16`):
- Previously, `MUL_MAT_ID` fell back to 1-token-at-a-time `mul_mv_id_e8rm13` for all
  `ne21 < 32`, re-reading every hot shared expert up to 16x from DRAM per verify pass!
- Meanwhile, 64x32 `mul_mm_id` wasted 30/32 columns and crushed occupancy with 20 KiB shmem.
- `kernel_mul_mv_mma_id_e8rm13` uses `kernel_mul_mm_id_map0` to group `(expert, token)` pairs,
  `kernel_e8_prerot_f32_f16` to pre-rotate `src1` once into L2-cached `half` `y_rot`, and runs
  high-occupancy 16x8 (`RT=1`, `ne21=2..8`) / 16x16 (`RT=2`, `ne21=9..16`) register-only
  `simdgroup_half8x8` MMA with `NSG=4` K-splitting and ZERO barriers inside the K-loop!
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


MMA_ID_E8RM13_KERNEL = r"""
// =================== GeoTier v12.9: Expert-Grouped Few-Row MMA for E8RM13 MUL_MAT_ID ===================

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

    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);
    const int   r0 = tgpig.y * (8 * NT);

    const uint64_t offset0 = (uint64_t) im * args.nb02;
    device const block_e8rm13 * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int r = min(r0 + 8 * t + fm, args.ne0 - 1);
        x[t] = (device const block_e8rm13 *) (src0 + offset0 + (uint64_t) r * args.nb01);
    }

    constant ushort2 * cb_u2 = (constant ushort2 *) ggml_e8rm13_cb_u16;
    const ushort sub_pair = ushort(fn >> 1);
    const ushort m_lo_bit = ushort(1u << fn);
    const ushort m_hi_bit = ushort(1u << (fn + 1));

    const int nb = args.ne00 / QK_E8RM13;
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


def patch_all(root: Path) -> None:
    # 1. Append kernel_mul_mv_mma_id_e8rm13 to mul_mv_mma.metal
    mma_metal = root / "ggml/src/ggml-metal/kernels/mul_mv_mma.metal"
    txt = mma_metal.read_text(encoding="utf-8")
    if "kernel_mul_mv_mma_id_e8rm13" not in txt:
        mma_metal.write_text(txt.rstrip() + "\n" + MMA_ID_E8RM13_KERNEL.lstrip(), encoding="utf-8")
        print(f"[ok]   {mma_metal} (+kernel_mul_mv_mma_id_e8rm13)")
    else:
        print(f"[skip] {mma_metal} (already patched)")

    # 2. ggml-metal-device.h & .cpp: add ggml_metal_library_get_pipeline_mul_mv_mma_id_e8rm13
    dev_h = root / "ggml/src/ggml-metal/ggml-metal-device.h"
    replace_once(
        dev_h,
        "struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_e8_prerot         (ggml_metal_library_t lib);",
        """struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_e8_prerot         (ggml_metal_library_t lib);
struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_id_e8rm13(ggml_metal_library_t lib, int nsg, int rt);""",
        guard="ggml_metal_library_get_pipeline_mul_mv_mma_id_e8rm13",
    )

    dev_cpp = root / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    replace_once(
        dev_cpp,
        """ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_e8_prerot(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_e8_prerot_f32_f16");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_e8_prerot_f32_f16", "kernel_e8_prerot_f32_f16", nullptr);
    }

    return res;
}""",
        """ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_e8_prerot(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_e8_prerot_f32_f16");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_e8_prerot_f32_f16", "kernel_e8_prerot_f32_f16", nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_id_e8rm13(ggml_metal_library_t lib, int nsg, int rt) {
    char base[128];
    char name[128];
    snprintf(base, sizeof(base), "kernel_mul_mv_mma_id_e8rm13_f32_nt2_rt%d", rt);
    snprintf(name, sizeof(name), "%s_nsg=%d", base, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, (int16_t) nsg, FC_MUL_MV_MMA + 0);
        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }
    res.nsg  = nsg;
    res.nr0  = 16; // 8 * NT (NT=2)
    res.nr1  = 8 * rt;
    res.smem = (size_t) nsg * 2 * (size_t) rt * 64 * sizeof(float);
    return res;
}""",
        guard="ggml_metal_library_get_pipeline_mul_mv_mma_id_e8rm13",
    )

    # 3. ggml-metal-ops.cpp: wire expert-grouped MMA into ggml_metal_op_mul_mat_id for E8RM13 ne21 in [2..16]
    ops_cpp = root / "ggml/src/ggml-metal/ggml-metal-ops.cpp"
    replace_once(
        ops_cpp,
        """    if (ggml_metal_op_mul_mat_id_use_mm(op, props_dev->has_simdgroup_mm)) {""",
        """    const bool use_e8rm13_mma_id = [&]() {
        if (op->src[0]->type != GGML_TYPE_E8RM13 || op->src[1]->type != GGML_TYPE_F32) return false;
        static const bool disable = getenv("GEOTIER_E8RM13_NO_MMA_ID") != nullptr;
        static const int min_n = []() {
            const char * e = getenv("GEOTIER_E8RM13_MMA_ID_MIN_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 2) : 2;
        }();
        static const int max_n = []() {
            const char * e = getenv("GEOTIER_E8RM13_MMA_ID_MAX_N");
            return e ? (atoi(e) > 0 ? atoi(e) : 16) : 16;
        }();
        return !disable && props_dev->has_simdgroup_mm &&
               ne00 >= 256 && (ne00 % 256 == 0) && ne02 <= 1024 &&
               ne21 >= min_n && ne21 <= max_n;
    }();

    if (use_e8rm13_mma_id) {
        ggml_metal_buffer_id bid_tpe = bid_dst;
        bid_tpe.offs += ggml_nbytes(op);

        ggml_metal_buffer_id bid_ids = bid_tpe;
        bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(op);

        ggml_metal_buffer_id bid_yrot = bid_dst;
        const size_t base_extra = ggml_nbytes(op) + ggml_metal_op_mul_mat_id_extra_tpe(op) + ggml_metal_op_mul_mat_id_extra_ids(op);
        bid_yrot.offs += (base_extra + 255) & ~size_t(255);

        {
            ggml_metal_kargs_mul_mm_id_map0 args = {
                ne10, ne11, nb11, nb12, ne21, ne20, nb21,
            };
            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map0(lib, ne02, ne20);
            GGML_ASSERT(ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  3);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, ne02, 1, 1);
        }
        {
            ggml_metal_kargs_mul_mm_id_zero args = { ne0, nb1, nb2, nb21 };
            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
            ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
        }
        {
            ggml_metal_kargs_e8_prerot pargs = { ne10, ne11, ne12, nb11, nb12, nb13 };
            auto pp = ggml_metal_library_get_pipeline_e8_prerot(lib);
            ggml_metal_encoder_set_pipeline(enc, pp);
            ggml_metal_encoder_set_bytes   (enc, &pargs, sizeof(pargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_yrot, 2);
            ggml_metal_encoder_dispatch_threadgroups(enc, ne10 / 256, ne11, ne12 * ne13, 32, 1, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);

        {
            const int rt = (ne21 > 8) ? 2 : 1;
            const int nb_blocks = ne00 / 256;
            const int nsg = (nb_blocks >= 4) ? 4 : ((nb_blocks >= 2) ? 2 : 1);
            auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_id_e8rm13(lib, nsg, rt);

            const uint64_t yrot_nb10 = sizeof(ggml_fp16_t);
            const uint64_t yrot_nb11 = (uint64_t) ne10 * sizeof(ggml_fp16_t);
            const uint64_t yrot_nb12 = (uint64_t) ne11 * yrot_nb11;
            const uint64_t yrot_nb13 = (uint64_t) ne12 * yrot_nb12;

            ggml_metal_kargs_mul_mm_id args = {
                /*.ne00  =*/ ne00,
                /*.ne02  =*/ ne02,
                /*.nb01  =*/ nb01,
                /*.nb02  =*/ nb02,
                /*.nb03  =*/ nb03,
                /*.ne11  =*/ ne11,
                /*.nb10  =*/ yrot_nb10,
                /*.nb11  =*/ yrot_nb11,
                /*.nb12  =*/ yrot_nb12,
                /*.nb13  =*/ yrot_nb13,
                /*.ne20  =*/ ne20,
                /*.ne0   =*/ ne0,
                /*.ne1   =*/ ne1,
                /*.r2    =*/ r2,
                /*.r3    =*/ r3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_yrot, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  3);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  4);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

            const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(op);
            ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles, (ne01 + 15) / 16, 1, 32, nsg, 1);
        }
    } else if (ggml_metal_op_mul_mat_id_use_mm(op, props_dev->has_simdgroup_mm)) {""",
        guard="const bool use_e8rm13_mma_id =",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_all(args.llama_cpp_root)
    print("DONE: GeoTier v12.9 small-batch expert-grouped MMA (MUL_MAT_ID) for E8RM13 patched.")


if __name__ == "__main__":
    main()
