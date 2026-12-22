#!/usr/bin/env python3
"""
GeoTier v12.11: Threadgroup 4 KB Codebook SRAM Staging + Pure-ALU GF(2) RM(1,3) Sign Mask!

Root cause proved by our M3 Ultra hardware Metal GPU flamegraph (v12.10):
- Q4_0 MUL_MAT achieved 582 GB/s at n=1 and 369 GB/s at n=8.
- E8G2 MUL_MAT achieved only 276 GB/s at n=1 (31.9 ms) and 172 GB/s at n=8 (51.3 ms).
- E8RM13 MUL_MAT_ID achieved only 284 GB/s at n=1 (36.1 ms) and 362 GB/s at n=8 (182.2 ms).
- Why? Every thread did random per-lane gathers into `constant ushort ggml_e8*_cb_u16[2048]`
  (and `constant uchar ggml_e8rm13_sign_mask[32]`). On Apple Silicon GPUs, the `constant`
  cache is optimized for UNIFORM broadcasts and serializes divergent per-lane gathers!

Fix:
1. Pure-ALU GF(2) linear code for `e8rm13_sign_mask_alu(s_lo, s_hi)` — 0 memory reads!
2. Stage the 4 KB FP16 codebook ONCE per threadgroup into 32-bank `threadgroup` SRAM
   (`4` coalesced `ushort4` loads per thread across `NSG=4` = 128 threads, 1 barrier)
   across ALL four E8 Metal kernels:
   - `kernel_mul_mv_e8g2_f32` / `kernel_mul_mv_id_e8g2_f32` (`NSG=4, N_R0=4, smem=4096`)
   - `kernel_mul_mv_e8rm13_f32` / `kernel_mul_mv_id_e8rm13_f32` (`NSG=4, N_R0=4, smem=4096`)
   - `kernel_mul_mv_mma_e8g2` / `kernel_mul_mv_mma_e8rm13` (`smem = max(smem, 4096)`)
   - `kernel_mul_mv_mma_id_e8rm13` (`s_cb` at `shmem[0..4095]`, `red` at `shmem + 4096`)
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


ALU_HELPER = """static inline ushort e8rm13_sign_mask_alu(ushort s_lo, ushort s_hi) {
    return ((s_lo & 1u) ? 0xe1u : 0u)
         ^ ((s_lo & 2u) ? 0xd2u : 0u)
         ^ ((s_lo & 4u) ? 0xb4u : 0u)
         ^ ((s_lo & 8u) ? 0x78u : 0u)
         ^ (s_hi        ? 0x03u : 0u);
}
"""


def patch_mul_mv(root: Path) -> None:
    p = root / "ggml/src/ggml-metal/kernels/mul_mv.metal"
    txt = p.read_text(encoding="utf-8")
    if "e8rm13_sign_mask_alu" in txt:
        print(f"[skip] {p} (already v12.11)")
        return

    # 1. Insert ALU helper right before kernel_mul_mv_e8g2_f32_impl
    anchor = "template<int nr0, typename args_t>\nvoid kernel_mul_mv_e8g2_f32_impl("
    assert txt.count(anchor) == 1, "mul_mv E8G2 impl anchor not found"
    txt = txt.replace(anchor, ALU_HELPER + "\n" + anchor, 1)

    # 2. E8G2 mul_mv_impl: stage 4 KB codebook into threadgroup SRAM BEFORE early return!
    old_e8g2 = """    (void) shmem;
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

    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8g2_cb_u16;"""

    new_e8g2 = """    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_E8G2;

    // Stage 4 KB FP16 codebook into 32-bank threadgroup SRAM (avoids constant-cache divergent stalls!)
    threadgroup ushort4 * cb_u4 = (threadgroup ushort4 *) shmem;
    {
        constant ushort4 * g_cb = (constant ushort4 *) ggml_e8g2_cb_u16;
        const int tid = sgitg * 32 + tiisg;
        const int nth = NSG * 32;
        for (int i = tid; i < 512; i += nth) {
            cb_u4[i] = g_cb[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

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
    }"""
    assert txt.count(old_e8g2) == 1, "old_e8g2 block not found"
    txt = txt.replace(old_e8g2, new_e8g2, 1)

    # Pass shmem into kernel_mul_mv_e8g2_f32
    old_e8g2_entry = """[[host_name("kernel_mul_mv_e8g2_f32")]]
kernel void kernel_mul_mv_e8g2_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8g2_f32_impl<N_R0_E8G2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}"""
    new_e8g2_entry = """[[host_name("kernel_mul_mv_e8g2_f32")]]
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
}"""
    assert txt.count(old_e8g2_entry) == 1, "old_e8g2_entry not found"
    txt = txt.replace(old_e8g2_entry, new_e8g2_entry, 1)

    # 3. E8RM13 mul_mv_impl: stage 4 KB codebook + ALU sign mask
    old_e8rm13 = """    (void) shmem;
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

    constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8rm13_cb_u16;"""

    new_e8rm13 = """    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_E8RM13;

    threadgroup ushort4 * cb_u4 = (threadgroup ushort4 *) shmem;
    {
        constant ushort4 * g_cb = (constant ushort4 *) ggml_e8rm13_cb_u16;
        const int tid = sgitg * 32 + tiisg;
        const int nth = NSG * 32;
        for (int i = tid; i < 512; i += nth) {
            cb_u4[i] = g_cb[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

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
    }"""
    assert txt.count(old_e8rm13) == 1, "old_e8rm13 block not found"
    txt = txt.replace(old_e8rm13, new_e8rm13, 1)

    old_e8rm13_entry = """[[host_name("kernel_mul_mv_e8rm13_f32")]]
kernel void kernel_mul_mv_e8rm13_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_e8rm13_f32_impl<N_R0_E8RM13, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}"""
    new_e8rm13_entry = """[[host_name("kernel_mul_mv_e8rm13_f32")]]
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
}"""
    assert txt.count(old_e8rm13_entry) == 1, "old_e8rm13_entry not found"
    txt = txt.replace(old_e8rm13_entry, new_e8rm13_entry, 1)

    # Replace sign_mask LUT lookups with pure ALU
    txt = txt.replace(
        "ggml_e8rm13_sign_mask[s_lo | (s_hi << 4)]",
        "e8rm13_sign_mask_alu(s_lo, s_hi)",
    )

    p.write_text(txt, encoding="utf-8")
    print(f"[ok]   {p} (4 KB threadgroup SRAM CB + ALU RM13)")


def patch_mul_mv_mma(root: Path) -> None:
    p = root / "ggml/src/ggml-metal/kernels/mul_mv_mma.metal"
    txt = p.read_text(encoding="utf-8")
    if "e8rm13_sign_mask_alu" in txt:
        print(f"[skip] {p} (already v12.11)")
        return

    # 1. Insert ALU helper before v12.8 MMA_E8_KERNELS
    anchor = "// =================== GeoTier v12.8: Few-Row Hardware MMA for E8G2 & E8RM13 ==================="
    assert txt.count(anchor) == 1, "v12.8 marker not found in mul_mv_mma.metal"
    txt = txt.replace(anchor, ALU_HELPER + "\n" + anchor, 1)

    # 2. kernel_mul_mv_mma_e8g2: stage 4 KB cb into shmem[0..4095], barrier before mul_mv_mma_store!
    old_mma_e8g2_cb = """    constant ushort2 * cb_u2 = (constant ushort2 *) ggml_e8g2_cb_u16;"""
    new_mma_e8g2_cb = """    threadgroup ushort2 * cb_u2 = (threadgroup ushort2 *) shmem;
    {
        constant ushort4 * g_cb = (constant ushort4 *) ggml_e8g2_cb_u16;
        threadgroup ushort4 * s_cb = (threadgroup ushort4 *) shmem;
        const int tid = sgitg * 32 + tiisg;
        const int nth = NSG * 32;
        for (int i = tid; i < 512; i += nth) {
            s_cb[i] = g_cb[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }"""
    assert txt.count(old_mma_e8g2_cb) == 1, "old_mma_e8g2_cb not found"
    txt = txt.replace(old_mma_e8g2_cb, new_mma_e8g2_cb, 1)

    # Barrier before mul_mv_mma_store so shmem can be safely reused for reduction!
    old_store_e8 = """    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);"""
    new_store_e8 = """    threadgroup_barrier(mem_flags::mem_threadgroup);
    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);"""
    assert txt.count(old_store_e8) >= 2, f"Expected >=2 mul_mv_mma_store in E8 kernels, got {txt.count(old_store_e8)}"
    # Only replace the last 2 occurrences (which belong to E8G2 & E8RM13 at the end of mul_mv_mma.metal)
    idx_v12_8 = txt.index(anchor)
    txt = txt[:idx_v12_8] + txt[idx_v12_8:].replace(old_store_e8, new_store_e8)

    # 3. kernel_mul_mv_mma_e8rm13: stage 4 KB cb into shmem[0..4095]
    # Note: there are 2 occurrences of `constant ushort2 * cb_u2 = (constant ushort2 *) ggml_e8rm13_cb_u16;`:
    # one in kernel_mul_mv_mma_e8rm13 and one in kernel_mul_mv_mma_id_e8rm13!
    old_mma_rm13_cb = """    constant ushort2 * cb_u2 = (constant ushort2 *) ggml_e8rm13_cb_u16;"""
    new_mma_rm13_cb = """    threadgroup ushort2 * cb_u2 = (threadgroup ushort2 *) shmem;
    {
        constant ushort4 * g_cb = (constant ushort4 *) ggml_e8rm13_cb_u16;
        threadgroup ushort4 * s_cb = (threadgroup ushort4 *) shmem;
        const int tid = sgitg * 32 + tiisg;
        const int nth = NSG * 32;
        for (int i = tid; i < 512; i += nth) {
            s_cb[i] = g_cb[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }"""
    assert txt.count(old_mma_rm13_cb) == 2, f"Expected 2 cb_u2 e8rm13 occurrences, got {txt.count(old_mma_rm13_cb)}"
    # Replace first occurrence (in kernel_mul_mv_mma_e8rm13)
    txt = txt.replace(old_mma_rm13_cb, new_mma_rm13_cb, 1)

    # 4. kernel_mul_mv_mma_id_e8rm13: stage 4 KB cb ONCE at top (after tile_idx check) into shmem[0..4095],
    #    use cb_u4 / cb_u2 from shmem, and put red at shmem + 4096!
    old_id_head = """    const int      r0      = tgpig.y * (8 * NT);
    const uint64_t offset0 = (uint64_t) im * args.nb02;
    const int      nb      = args.ne00 / QK_E8RM13;

    // Fast Path 1: cnt <= 4 (uniform across threadgroup -> zero divergence, zero shmem, zero barriers!)
    // 32 lanes process g = 0..31 in parallel instead of a 32-step serial loop.
    if (cnt <= 4) {
        constant ushort4 * cb_u4 = (constant ushort4 *) ggml_e8rm13_cb_u16;"""

    new_id_head = """    const int      r0      = tgpig.y * (8 * NT);
    const uint64_t offset0 = (uint64_t) im * args.nb02;
    const int      nb      = args.ne00 / QK_E8RM13;

    // Stage 4 KB E8RM13 codebook ONCE into 32-bank threadgroup SRAM (shmem[0..4095])
    threadgroup ushort4 * s_cb_u4 = (threadgroup ushort4 *) shmem;
    {
        constant ushort4 * g_cb = (constant ushort4 *) ggml_e8rm13_cb_u16;
        const int tid = sgitg * 32 + tiisg;
        const int nth = NSG * 32;
        for (int i = tid; i < 512; i += nth) {
            s_cb_u4[i] = g_cb[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fast Path 1: cnt <= 4 (uniform across threadgroup -> zero divergence!)
    // 32 lanes process g = 0..31 in parallel instead of a 32-step serial loop.
    if (cnt <= 4) {
        threadgroup ushort4 * cb_u4 = s_cb_u4;"""
    assert txt.count(old_id_head) == 1, "old_id_head not found"
    txt = txt.replace(old_id_head, new_id_head, 1)

    # Replace remaining cb_u2 and red in kernel_mul_mv_mma_id_e8rm13
    assert txt.count(old_mma_rm13_cb) == 1, "second cb_u2 in mma_id not found"
    txt = txt.replace(old_mma_rm13_cb, "    threadgroup ushort2 * cb_u2 = (threadgroup ushort2 *) shmem;", 1)

    old_id_red = "    threadgroup float * red = (threadgroup float *) shmem;"
    new_id_red = "    threadgroup float * red = (threadgroup float *) (shmem + 4096);"
    idx_v12_10 = txt.index("// =================== GeoTier v12.10:")
    assert txt[idx_v12_10:].count(old_id_red) == 1, "old_id_red not found in v12.10 block"
    txt = txt[:idx_v12_10] + txt[idx_v12_10:].replace(old_id_red, new_id_red, 1)

    # Replace ALL ggml_e8rm13_sign_mask LUT lookups with pure ALU
    txt = txt.replace(
        "ggml_e8rm13_sign_mask[s_lo | (s_hi << 4)]",
        "e8rm13_sign_mask_alu(s_lo, s_hi)",
    )

    p.write_text(txt, encoding="utf-8")
    print(f"[ok]   {p} (4 KB threadgroup SRAM CB + ALU RM13)")


def patch_host(root: Path) -> None:
    # 1. ggml-metal-impl.h: set N_SG_E8G2 = 4, N_SG_E8RM13 = 4 (128 threads/TG -> 32 B shmem/thread!)
    impl_h = root / "ggml/src/ggml-metal/ggml-metal-impl.h"
    replace_once(impl_h, "#define N_SG_E8G2 2", "#define N_SG_E8G2 4", guard="#define N_SG_E8G2 4")
    replace_once(impl_h, "#define N_SG_E8RM13 2", "#define N_SG_E8RM13 4", guard="#define N_SG_E8RM13 4")

    # 2. ggml-metal-device.cpp: set smem = 4096 for E8G2/E8RM13 mul_mv, mul_mv_id, mul_mv_mma, and +4096 for mul_mv_mma_id
    dev_cpp = root / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    replace_once(
        dev_cpp,
        """    res.nsg  = nsg;
    res.smem = ggml_metal_mul_mv_mma_smem(nsg, nt, rt, tsrc0 == GGML_TYPE_F8_E4M3);""",
        """    res.nsg  = nsg;
    res.smem = ggml_metal_mul_mv_mma_smem(nsg, nt, rt, tsrc0 == GGML_TYPE_F8_E4M3);
    if (tsrc0 == GGML_TYPE_E8G2 || tsrc0 == GGML_TYPE_E8RM13) {
        res.smem = std::max<size_t>(res.smem, 4096);
    }""",
        guard="res.smem = std::max<size_t>(res.smem, 4096);",
    )
    replace_once(
        dev_cpp,
        """                } else {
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
        """                } else {
                    nr0  = N_R0_E8G2;
                    smem = 4096;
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
                    nr0  = N_R0_E8RM13;
                    smem = 4096;
                }
            } break;""",
        guard="nr0  = N_R0_E8G2;\n                    smem = 4096;",
    )
    replace_once(
        dev_cpp,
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
                smem = 4096;
            } break;""",
        guard="nr0  = N_R0_E8G2;\n                smem = 4096;",
    )
    replace_once(
        dev_cpp,
        "    res.smem = (size_t) nsg * 2 * (size_t) rt * 64 * sizeof(float);",
        "    res.smem = 4096 + (size_t) nsg * 2 * (size_t) rt * 64 * sizeof(float);",
        guard="res.smem = 4096 + (size_t) nsg",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_mul_mv(args.llama_cpp_root)
    patch_mul_mv_mma(args.llama_cpp_root)
    patch_host(args.llama_cpp_root)
    print("DONE: GeoTier v12.11 4 KB threadgroup SRAM codebook + ALU RM(1,3) sign mask patched.")


if __name__ == "__main__":
    main()
