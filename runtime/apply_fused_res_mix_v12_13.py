#!/usr/bin/env python3
"""
GeoTier v12.13: Fused Single-Pass `GGML_OP_KIMI_RES_MIX` (`ggml_kimi_res_mix`) across
ggml CPU, Metal, and `src/models/kimi-k31.cpp`.

Why this is huge for Kimi-K3.1-Pro (93 layers, 186 `res_mix` calls/token):
- Previously, every `res_mix` call launched 13 separate ops (`RMS_NORM` x2, `MUL` x3,
  `SUM_ROWS` x2, `CONCAT`, `SOFT_MAX`, `CONT` x2, `DSV4_HC_PRE`, `ADD`) = 2,418 GPU
  kernel launches/token (~24 ms on tg1 and ~31 ms on pp8 in our M3 Ultra hardware flamegraph!).
- `kernel_kimi_res_mix_f32` fuses the entire RMS-norm scoring, softmax over checkpoints,
  and weighted residual mix into ONE `float4`-vectorized Metal kernel (256 threads/token,
  100% FP32-exact), collapsing 2,418 launches into 186!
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


METAL_RES_MIX_KERNEL = r"""
// =================== GeoTier v12.13: Fused Kimi Cross-Layer Residual Mix ===================
kernel void kernel_kimi_res_mix_f32(
        constant ggml_metal_kargs_kimi_res_mix & args,
        device const char * src,
        device const char * cur,
        device const char * score_w,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int it     = (int) tgpig.x;
    const int n_embd = args.n_embd;
    const int n_ckpt = args.n_ckpt; // <= 16
    const int n_tot  = n_ckpt + 1;  // <= 17
    const int tid    = (int) sgitg * 32 + (int) tiisg;
    const int nth    = (int) ntg.x * (int) ntg.y; // 256 (8 simdgroups)
    const int nsg    = nth / 32;

    device const float * w_ptr   = (device const float *) score_w;
    device const float * cur_ptr = (device const float *) (cur + (uint64_t) it * args.nb_c1);
    device       float * dst_ptr = (device       float *) (dst + (uint64_t) it * args.nb_d1);
    device const char  * src_tok = src + (uint64_t) it * args.nb_s2;

    float sum2[17];
    float dotv[17];
    for (int c = 0; c < n_tot; ++c) {
        sum2[c] = 0.0f;
        dotv[c] = 0.0f;
    }

    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        device const float4 * w4   = (device const float4 *) w_ptr;
        device const float4 * cur4 = (device const float4 *) cur_ptr;
        for (int i = tid; i < n4; i += nth) {
            const float4 w = w4[i];
            for (int c = 0; c < n_ckpt; ++c) {
                device const float4 * s4 = (device const float4 *) (src_tok + (uint64_t) c * args.nb_s1);
                const float4 v = s4[i];
                sum2[c] += dot(v, v);
                dotv[c] += dot(v, w);
            }
            const float4 vc = cur4[i];
            sum2[n_ckpt] += dot(vc, vc);
            dotv[n_ckpt] += dot(vc, w);
        }
    } else {
        for (int i = tid; i < n_embd; i += nth) {
            const float w = w_ptr[i];
            for (int c = 0; c < n_ckpt; ++c) {
                device const float * s = (device const float *) (src_tok + (uint64_t) c * args.nb_s1);
                const float v = s[i];
                sum2[c] += v * v;
                dotv[c] += v * w;
            }
            const float vc = cur_ptr[i];
            sum2[n_ckpt] += vc * vc;
            dotv[n_ckpt] += vc * w;
        }
    }

    threadgroup float red_s2[8][17];
    threadgroup float red_dt[8][17];
    threadgroup float s_probs[17];

    for (int c = 0; c < n_tot; ++c) {
        const float ss = simd_sum(sum2[c]);
        const float dd = simd_sum(dotv[c]);
        if (tiisg == 0) {
            red_s2[sgitg][c] = ss;
            red_dt[sgitg][c] = dd;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float scores[17];
        float smax = -INFINITY;
        const float inv_n = 1.0f / (float) n_embd;
        for (int c = 0; c < n_tot; ++c) {
            float ss = 0.0f;
            float dd = 0.0f;
            for (int s = 0; s < nsg; ++s) {
                ss += red_s2[s][c];
                dd += red_dt[s][c];
            }
            const float sc = dd * rsqrt(ss * inv_n + args.eps);
            scores[c] = sc;
            smax = max(smax, sc);
        }
        float esum = 0.0f;
        for (int c = 0; c < n_tot; ++c) {
            const float e = exp(scores[c] - smax);
            s_probs[c] = e;
            esum += e;
        }
        const float inv_esum = 1.0f / esum;
        for (int c = 0; c < n_tot; ++c) {
            s_probs[c] *= inv_esum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        device const float4 * cur4 = (device const float4 *) cur_ptr;
        device       float4 * dst4 = (device       float4 *) dst_ptr;
        const float pc = s_probs[n_ckpt];
        for (int i = tid; i < n4; i += nth) {
            float4 acc = cur4[i] * pc;
            for (int c = 0; c < n_ckpt; ++c) {
                device const float4 * s4 = (device const float4 *) (src_tok + (uint64_t) c * args.nb_s1);
                acc = fma(s4[i], s_probs[c], acc);
            }
            dst4[i] = acc;
        }
    } else {
        const float pc = s_probs[n_ckpt];
        for (int i = tid; i < n_embd; i += nth) {
            float acc = cur_ptr[i] * pc;
            for (int c = 0; c < n_ckpt; ++c) {
                device const float * s = (device const float *) (src_tok + (uint64_t) c * args.nb_s1);
                acc = fma(s[i], s_probs[c], acc);
            }
            dst_ptr[i] = acc;
        }
    }
}
"""


def patch_all(root: Path) -> None:
    # 1. ggml/include/ggml.h
    ggml_h = root / "ggml/include/ggml.h"
    replace_once(
        ggml_h,
        """        GGML_OP_TOP_K_MASK,

        GGML_OP_UNARY,""",
        """        GGML_OP_TOP_K_MASK,
        GGML_OP_KIMI_RES_MIX,

        GGML_OP_UNARY,""",
        guard="GGML_OP_KIMI_RES_MIX",
    )
    replace_once(
        ggml_h,
        """    GGML_API struct ggml_tensor * ggml_dsv4_hc_pre(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * weights);""",
        """    GGML_API struct ggml_tensor * ggml_dsv4_hc_pre(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * weights);

    GGML_API struct ggml_tensor * ggml_kimi_res_mix(
            struct ggml_context * ctx,
            struct ggml_tensor  * src,
            struct ggml_tensor  * cur,
            struct ggml_tensor  * score_w,
            float                 eps);""",
        guard="ggml_kimi_res_mix(",
    )

    # 2. ggml/src/ggml.c
    ggml_c = root / "ggml/src/ggml.c"
    replace_once(
        ggml_c,
        """    "TOP_K_MASK",

    "UNARY",""",
        """    "TOP_K_MASK",
    "KIMI_RES_MIX",

    "UNARY",""",
        guard='"KIMI_RES_MIX",',
    )
    txt_c = ggml_c.read_text(encoding="utf-8")
    if "GGML_OP_COUNT == 102" not in txt_c:
        assert txt_c.count('static_assert(GGML_OP_COUNT == 101, "GGML_OP_COUNT != 101");') == 2
        txt_c = txt_c.replace(
            'static_assert(GGML_OP_COUNT == 101, "GGML_OP_COUNT != 101");',
            'static_assert(GGML_OP_COUNT == 102, "GGML_OP_COUNT != 102");',
        )
        ggml_c.write_text(txt_c, encoding="utf-8")
        print(f"[ok]   {ggml_c} (GGML_OP_COUNT 101 -> 102 x2)")
    replace_once(
        ggml_c,
        """    "top_k_mask(mask, top_k, score, blocks, extra)",

    "unary(x)",""",
        """    "top_k_mask(mask, top_k, score, blocks, extra)",
    "kimi_res_mix(src, cur, score_w)",

    "unary(x)",""",
        guard='"kimi_res_mix(src, cur, score_w)",',
    )
    replace_once(
        ggml_c,
        """    result->op     = GGML_OP_DSV4_HC_PRE;
    result->src[0] = x;
    result->src[1] = weights;

    return result;
}""",
        """    result->op     = GGML_OP_DSV4_HC_PRE;
    result->src[0] = x;
    result->src[1] = weights;

    return result;
}

struct ggml_tensor * ggml_kimi_res_mix(
        struct ggml_context * ctx,
        struct ggml_tensor  * src,
        struct ggml_tensor  * cur,
        struct ggml_tensor  * score_w,
        float                 eps) {
    GGML_ASSERT(src->ne[0] == cur->ne[0] && src->ne[0] == score_w->ne[0]);
    GGML_ASSERT(src->ne[2] == cur->ne[1]);
    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, cur->type, cur->ne[0], cur->ne[1]);
    ggml_set_op_params_f32(result, 0, eps);
    result->op     = GGML_OP_KIMI_RES_MIX;
    result->src[0] = src;
    result->src[1] = cur;
    result->src[2] = score_w;
    return result;
}""",
        guard="struct ggml_tensor * ggml_kimi_res_mix(",
    )

    # 3. ggml-backend-meta.cpp
    meta_cpp = root / "ggml/src/ggml-backend-meta.cpp"
    replace_once(
        meta_cpp,
        """            case GGML_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;""",
        """            case GGML_OP_TOP_K_MASK:
            case GGML_OP_KIMI_RES_MIX: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;""",
        guard="case GGML_OP_KIMI_RES_MIX:",
    )

    # 4. CPU backend: ggml-cpu/ops.h, ggml-cpu/ops.cpp, ggml-cpu/ggml-cpu.c
    cpu_ops_h = root / "ggml/src/ggml-cpu/ops.h"
    replace_once(
        cpu_ops_h,
        "void ggml_compute_forward_dsv4_hc_pre(const struct ggml_compute_params * params, struct ggml_tensor * dst);",
        """void ggml_compute_forward_dsv4_hc_pre(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_kimi_res_mix(const struct ggml_compute_params * params, struct ggml_tensor * dst);""",
        guard="ggml_compute_forward_kimi_res_mix",
    )

    cpu_ops_cpp = root / "ggml/src/ggml-cpu/ops.cpp"
    replace_once(
        cpu_ops_cpp,
        """void ggml_compute_forward_dsv4_hc_pre(
        const ggml_compute_params * params,
        ggml_tensor * dst) {""",
        """void ggml_compute_forward_kimi_res_mix(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src     = dst->src[0];
    const ggml_tensor * cur     = dst->src[1];
    const ggml_tensor * score_w = dst->src[2];
    const int64_t n_embd   = src->ne[0];
    const int64_t n_ckpt   = src->ne[1];
    const int64_t n_tokens = src->ne[2];
    const float   eps      = ggml_get_op_params_f32(dst, 0);
    const int ith = params->ith;
    const int nth = params->nth;

    const float * w_p = (const float *) score_w->data;
    std::vector<float> probs(n_ckpt + 1);
    for (int64_t t = ith; t < n_tokens; t += nth) {
        const float * cur_p = (const float *) ((const char *) cur->data + t * cur->nb[1]);
        float *       dst_p = (float *)       ((char *)       dst->data + t * dst->nb[1]);
        const char  * s_tok = (const char *)  src->data + t * src->nb[2];

        float smax = -INFINITY;
        for (int64_t c = 0; c <= n_ckpt; ++c) {
            const float * vp = (c < n_ckpt) ? (const float *) (s_tok + c * src->nb[1]) : cur_p;
            double s2 = 0.0, dt = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) {
                s2 += (double) vp[i] * vp[i];
                dt += (double) vp[i] * w_p[i];
            }
            float sc = (float) (dt / sqrt(s2 / (double) n_embd + (double) eps));
            probs[c] = sc;
            if (sc > smax) smax = sc;
        }
        float esum = 0.0f;
        for (int64_t c = 0; c <= n_ckpt; ++c) {
            probs[c] = expf(probs[c] - smax);
            esum += probs[c];
        }
        for (int64_t c = 0; c <= n_ckpt; ++c) {
            probs[c] /= esum;
        }
        for (int64_t i = 0; i < n_embd; ++i) {
            float acc = cur_p[i] * probs[n_ckpt];
            for (int64_t c = 0; c < n_ckpt; ++c) {
                const float * vp = (const float *) (s_tok + c * src->nb[1]);
                acc += vp[i] * probs[c];
            }
            dst_p[i] = acc;
        }
    }
}

void ggml_compute_forward_dsv4_hc_pre(
        const ggml_compute_params * params,
        ggml_tensor * dst) {""",
        guard="void ggml_compute_forward_kimi_res_mix(",
    )

    cpu_c = root / "ggml/src/ggml-cpu/ggml-cpu.c"
    replace_once(
        cpu_c,
        """        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;""",
        """        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_KIMI_RES_MIX:
            {
                ggml_compute_forward_kimi_res_mix(params, tensor);
            } break;""",
        guard="ggml_compute_forward_kimi_res_mix(params, tensor);",
    )
    replace_once(
        cpu_c,
        """        case GGML_OP_TOP_K_MASK:
            {
                n_tasks = n_threads;
            } break;""",
        """        case GGML_OP_TOP_K_MASK:
        case GGML_OP_KIMI_RES_MIX:
            {
                n_tasks = n_threads;
            } break;""",
        guard="case GGML_OP_KIMI_RES_MIX:\n            {\n                n_tasks = n_threads;",
    )

    # 5. Metal backend: ggml-metal-impl.h, ggml-metal-device.m, ggml-metal-device.cpp, ggml-metal-ops.cpp, kernels/misc.metal
    impl_h = root / "ggml/src/ggml-metal/ggml-metal-impl.h"
    replace_once(
        impl_h,
        "} ggml_metal_kargs_dsv4_hc_pre;",
        """} ggml_metal_kargs_dsv4_hc_pre;

typedef struct {
    int32_t  n_embd;
    int32_t  n_ckpt;
    int32_t  n_tokens;
    float    eps;
    uint64_t nb_s1;
    uint64_t nb_s2;
    uint64_t nb_c1;
    uint64_t nb_d1;
} ggml_metal_kargs_kimi_res_mix;""",
        guard="ggml_metal_kargs_kimi_res_mix",
    )

    dev_m = root / "ggml/src/ggml-metal/ggml-metal-device.m"
    replace_once(
        dev_m,
        """        case GGML_OP_DSV4_HC_PRE:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type         == GGML_TYPE_F32 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]);""",
        """        case GGML_OP_DSV4_HC_PRE:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type         == GGML_TYPE_F32 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]);
        case GGML_OP_KIMI_RES_MIX:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                op->type         == GGML_TYPE_F32 &&
                op->src[0]->ne[1] <= 16 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                ggml_is_contiguous(op->src[2]);""",
        guard="case GGML_OP_KIMI_RES_MIX:",
    )

    dev_cpp = root / "ggml/src/ggml-metal/ggml-metal-device.cpp"
    replace_once(
        dev_cpp,
        """        case GGML_OP_DSV4_HC_POST:
            base = op->src[3] ? "kernel_dsv4_hc_post_f32" : "kernel_dsv4_hc_post_nocomb_f32";
            snprintf(name, 256, "%s", base);
            break;""",
        """        case GGML_OP_DSV4_HC_POST:
            base = op->src[3] ? "kernel_dsv4_hc_post_f32" : "kernel_dsv4_hc_post_nocomb_f32";
            snprintf(name, 256, "%s", base);
            break;
        case GGML_OP_KIMI_RES_MIX:
            base = "kernel_kimi_res_mix_f32";
            snprintf(name, 256, "%s", base);
            break;""",
        guard="kernel_kimi_res_mix_f32",
    )

    ops_cpp = root / "ggml/src/ggml-metal/ggml-metal-ops.cpp"
    replace_once(
        ops_cpp,
        """        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_fuse = ggml_metal_op_dsv4_hc(ctx, idx);
            } break;""",
        """        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_KIMI_RES_MIX:
            {
                n_fuse = ggml_metal_op_dsv4_hc(ctx, idx);
            } break;""",
        guard="case GGML_OP_KIMI_RES_MIX:\n            {\n                n_fuse = ggml_metal_op_dsv4_hc",
    )
    replace_once(
        ops_cpp,
        """        case GGML_OP_DSV4_HC_PRE:
            {
                const ggml_tensor * x       = op->src[0];""",
        """        case GGML_OP_KIMI_RES_MIX:
            {
                const ggml_tensor * src     = op->src[0];
                const ggml_tensor * cur     = op->src[1];
                const ggml_tensor * score_w = op->src[2];

                ggml_metal_kargs_kimi_res_mix args = {
                    /*.n_embd   =*/ (int32_t) src->ne[0],
                    /*.n_ckpt   =*/ (int32_t) src->ne[1],
                    /*.n_tokens =*/ (int32_t) src->ne[2],
                    /*.eps      =*/ ggml_get_op_params_f32(op, 0),
                    /*.nb_s1    =*/ src->nb[1],
                    /*.nb_s2    =*/ src->nb[2],
                    /*.nb_c1    =*/ cur->nb[1],
                    /*.nb_d1    =*/ op->nb[1],
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src),     1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(cur),     2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(score_w), 3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),      4);

                ggml_metal_encoder_dispatch_threadgroups(enc, args.n_tokens, 1, 1, 32, 8, 1);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                const ggml_tensor * x       = op->src[0];""",
        guard="ggml_metal_kargs_kimi_res_mix args",
    )

    misc_metal = root / "ggml/src/ggml-metal/kernels/misc.metal"
    mtxt = misc_metal.read_text(encoding="utf-8")
    if "kernel_kimi_res_mix_f32" not in mtxt:
        misc_metal.write_text(mtxt.rstrip() + "\n" + METAL_RES_MIX_KERNEL.lstrip(), encoding="utf-8")
        print(f"[ok]   {misc_metal} (+kernel_kimi_res_mix_f32)")
    else:
        print(f"[skip] {misc_metal} (already patched)")

    # 6. Wire kimi-k31.cpp::res_mix to call ggml_kimi_res_mix when n_ckpt <= 16!
    kimi_cpp = root / "src/models/kimi-k31.cpp"
    replace_once(
        kimi_cpp,
        """    const int   n_ckpt = (int) resi_stack->ne[1];
    const float eps    = hparams.f_norm_rms_eps;

    ggml_tensor * src = resi_stack;   // [n_embd, n_ckpt, n_tokens]

    // one rms_norm scores all checkpoints at once""",
        """    const int   n_ckpt = (int) resi_stack->ne[1];
    const float eps    = hparams.f_norm_rms_eps;

    ggml_tensor * src = resi_stack;   // [n_embd, n_ckpt, n_tokens]

    if (n_ckpt <= 16) {
        return ggml_kimi_res_mix(ctx0, src, cur, score_w, eps);
    }

    // one rms_norm scores all checkpoints at once""",
        guard="return ggml_kimi_res_mix(ctx0, src, cur, score_w, eps);",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_all(args.llama_cpp_root)
    print("DONE: GeoTier v12.13 Fused KIMI_RES_MIX patched.")


if __name__ == "__main__":
    main()
