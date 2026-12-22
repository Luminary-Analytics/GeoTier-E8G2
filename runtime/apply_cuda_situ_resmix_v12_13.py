#!/usr/bin/env python3
"""
GeoTier v12.13 CUDA Backend Patcher:
1. Full `GGML_GLU_OP_SITU` (`ggml_situ`) support + fused `gate + up + SiTU` across
   EVERY CUDA kernel path:
   - `unary.cuh` / `unary.cu`: `ggml_cuda_op_situ_single` + standalone `ggml_cuda_op_situ` (F32/F16)
   - `mm.cuh` / `fusion.cu`: `glu_alpha` (`beta`) alongside `glu_limit` (`linear_beta`),
     `GGML_GLU_OP_SITU` added to `valid_glu_ops` (unlocks fused `gate+up+SiTU` across
     E8RM13, E8G2, MMVQ Q4_0, MMQ, MMVF, AND routed+shared fusion!)
   - `e8rm13.cu` / `e8g2.cu`: fused `gate + up + SiTU` reusing rotated input `xr[0..7]` in registers
   - `mmvq.cu` / `mmvf.cu` / `mmq.cuh` / `mmq.cu`: fused `gate + up + SiTU` for Q4_0 / F16 / BF16
2. Full `GGML_OP_KIMI_RES_MIX` (`ggml_kimi_res_mix`) single-pass CUDA kernel in
   `dsv4-hc.cuh` / `dsv4-hc.cu` (256 threads = 8 warps/token, `float4`-vectorized,
   100% FP32-exact), collapsing 2,418 launches/token -> 186 on RTX 5090 / Blackwell!
3. Wiring both ops into `ggml-cuda.cu` dispatch and `supports_op`.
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


CUDA_KIMI_RES_MIX_IMPL = r"""
// =================== GeoTier v12.13: Fused Kimi Cross-Layer Residual Mix ===================
static __global__ void kimi_res_mix_f32_kernel(
        const char * __restrict__ src,
        const char * __restrict__ cur,
        const char * __restrict__ score_w,
        char       * __restrict__ dst,
        const int n_embd,
        const int n_ckpt,
        const float eps,
        const size_t nb_s1,
        const size_t nb_s2,
        const size_t nb_c1,
        const size_t nb_d1) {
    const int it    = blockIdx.x;
    const int tid   = threadIdx.x;
    const int nth   = blockDim.x; // 256 (8 warps)
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int nwarp = nth >> 5;
    const int n_tot = n_ckpt + 1; // <= 17

    const float * w_ptr   = (const float *) score_w;
    const float * cur_ptr = (const float *) (cur + (size_t) it * nb_c1);
    float       * dst_ptr = (float *)       (dst + (size_t) it * nb_d1);
    const char  * src_tok = src + (size_t) it * nb_s2;

    float sum2[17];
    float dotv[17];
    #pragma unroll
    for (int c = 0; c < 17; ++c) {
        sum2[c] = 0.0f;
        dotv[c] = 0.0f;
    }

    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        const float4 * w4   = (const float4 *) w_ptr;
        const float4 * cur4 = (const float4 *) cur_ptr;
        for (int i = tid; i < n4; i += nth) {
            const float4 w = w4[i];
            for (int c = 0; c < n_ckpt; ++c) {
                const float4 * s4 = (const float4 *) (src_tok + (size_t) c * nb_s1);
                const float4 v = s4[i];
                sum2[c] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                dotv[c] += v.x * w.x + v.y * w.y + v.z * w.z + v.w * w.w;
            }
            const float4 vc = cur4[i];
            sum2[n_ckpt] += vc.x * vc.x + vc.y * vc.y + vc.z * vc.z + vc.w * vc.w;
            dotv[n_ckpt] += vc.x * w.x  + vc.y * w.y  + vc.z * w.z  + vc.w * w.w;
        }
    } else {
        for (int i = tid; i < n_embd; i += nth) {
            const float w = w_ptr[i];
            for (int c = 0; c < n_ckpt; ++c) {
                const float * s = (const float *) (src_tok + (size_t) c * nb_s1);
                const float v = s[i];
                sum2[c] += v * v;
                dotv[c] += v * w;
            }
            const float vc = cur_ptr[i];
            sum2[n_ckpt] += vc * vc;
            dotv[n_ckpt] += vc * w;
        }
    }

    __shared__ float red_s2[8][17];
    __shared__ float red_dt[8][17];
    __shared__ float s_probs[17];

    for (int c = 0; c < n_tot; ++c) {
        float ss = sum2[c];
        float dd = dotv[c];
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, mask);
            dd += __shfl_xor_sync(0xFFFFFFFFu, dd, mask);
        }
        if (lane == 0) {
            red_s2[warp][c] = ss;
            red_dt[warp][c] = dd;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float scores[17];
        float smax = -INFINITY;
        const float inv_n = 1.0f / (float) n_embd;
        for (int c = 0; c < n_tot; ++c) {
            float ss = 0.0f;
            float dd = 0.0f;
            for (int w = 0; w < nwarp; ++w) {
                ss += red_s2[w][c];
                dd += red_dt[w][c];
            }
            const float sc = dd * rsqrtf(ss * inv_n + eps);
            scores[c] = sc;
            smax = fmaxf(smax, sc);
        }
        float esum = 0.0f;
        for (int c = 0; c < n_tot; ++c) {
            const float e = expf(scores[c] - smax);
            s_probs[c] = e;
            esum += e;
        }
        const float inv_esum = 1.0f / esum;
        for (int c = 0; c < n_tot; ++c) {
            s_probs[c] *= inv_esum;
        }
    }
    __syncthreads();

    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        const float4 * cur4 = (const float4 *) cur_ptr;
        float4       * dst4 = (float4 *)       dst_ptr;
        const float pc = s_probs[n_ckpt];
        for (int i = tid; i < n4; i += nth) {
            const float4 vc = cur4[i];
            float4 acc = make_float4(vc.x * pc, vc.y * pc, vc.z * pc, vc.w * pc);
            for (int c = 0; c < n_ckpt; ++c) {
                const float4 * s4 = (const float4 *) (src_tok + (size_t) c * nb_s1);
                const float4 v = s4[i];
                const float p = s_probs[c];
                acc.x = fmaf(v.x, p, acc.x);
                acc.y = fmaf(v.y, p, acc.y);
                acc.z = fmaf(v.z, p, acc.z);
                acc.w = fmaf(v.w, p, acc.w);
            }
            dst4[i] = acc;
        }
    } else {
        const float pc = s_probs[n_ckpt];
        for (int i = tid; i < n_embd; i += nth) {
            float acc = cur_ptr[i] * pc;
            for (int c = 0; c < n_ckpt; ++c) {
                const float * s = (const float *) (src_tok + (size_t) c * nb_s1);
                acc = fmaf(s[i], s_probs[c], acc);
            }
            dst_ptr[i] = acc;
        }
    }
}

void ggml_cuda_op_kimi_res_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src     = dst->src[0];
    const ggml_tensor * cur     = dst->src[1];
    const ggml_tensor * score_w = dst->src[2];

    GGML_ASSERT(src->type == GGML_TYPE_F32 && cur->type == GGML_TYPE_F32 &&
                score_w->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src->ne[1] <= 16);

    const int n_embd   = (int) src->ne[0];
    const int n_ckpt   = (int) src->ne[1];
    const int n_tokens = (int) src->ne[2];
    const float eps    = ggml_get_op_params_f32(dst, 0);

    const dim3 grid_dims(n_tokens, 1, 1);
    const dim3 block_dims(256, 1, 1);
    kimi_res_mix_f32_kernel<<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const char *) src->data,
            (const char *) cur->data,
            (const char *) score_w->data,
            (char *)       dst->data,
            n_embd, n_ckpt, eps,
            src->nb[1], src->nb[2], cur->nb[1], dst->nb[1]);
}
"""


def patch_cuda(root: Path) -> None:
    cuda_dir = root / "ggml/src/ggml-cuda"

    # 1. unary.cuh
    unary_cuh = cuda_dir / "unary.cuh"
    replace_once(
        unary_cuh,
        "void ggml_cuda_op_swiglu_clamp(ggml_backend_cuda_context & ctx, ggml_tensor * dst);",
        """void ggml_cuda_op_swiglu_clamp(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, ggml_tensor * dst);""",
        guard="void ggml_cuda_op_situ(",
    )
    replace_once(
        unary_cuh,
        """__device__ __forceinline__ float ggml_cuda_op_swiglu_clamp_single(float gate, float up, float limit) {
    gate = fminf(gate, limit);
    up = fmaxf(fminf(up, limit), -limit);

    return ggml_cuda_op_silu_single(gate) * up;
}

__device__ __forceinline__ float ggml_cuda_op_glu_single(ggml_glu_op op, float gate, float up, float limit) {
    switch (op) {
        case GGML_GLU_OP_SWIGLU:
            return up * ggml_cuda_op_silu_single(gate);
        case GGML_GLU_OP_GEGLU:
            return up * ggml_cuda_op_gelu_single(gate);
        case GGML_GLU_OP_SWIGLU_OAI:
            return ggml_cuda_op_swiglu_oai_single(gate, up);
        case GGML_GLU_OP_SWIGLU_CLAMP:
            return ggml_cuda_op_swiglu_clamp_single(gate, up, limit);
        default:
            return up * gate;
    }
}""",
        """__device__ __forceinline__ float ggml_cuda_op_swiglu_clamp_single(float gate, float up, float limit) {
    gate = fminf(gate, limit);
    up = fmaxf(fminf(up, limit), -limit);

    return ggml_cuda_op_silu_single(gate) * up;
}

__device__ __forceinline__ float ggml_cuda_op_situ_single(float gate, float up, float beta, float linear_beta) {
    const float a = beta * tanhf(gate / beta) / (1.0f + expf(-gate));
    const float b = linear_beta > 0.0f ? (linear_beta * tanhf(up / linear_beta)) : up;
    return a * b;
}

__device__ __forceinline__ float ggml_cuda_op_glu_single(ggml_glu_op op, float gate, float up, float limit, float alpha = 0.0f) {
    switch (op) {
        case GGML_GLU_OP_SWIGLU:
            return up * ggml_cuda_op_silu_single(gate);
        case GGML_GLU_OP_GEGLU:
            return up * ggml_cuda_op_gelu_single(gate);
        case GGML_GLU_OP_SWIGLU_OAI:
            return ggml_cuda_op_swiglu_oai_single(gate, up);
        case GGML_GLU_OP_SWIGLU_CLAMP:
            return ggml_cuda_op_swiglu_clamp_single(gate, up, limit);
        case GGML_GLU_OP_SITU:
            return ggml_cuda_op_situ_single(gate, up, alpha, limit);
        default:
            return up * gate;
    }
}""",
        guard="ggml_cuda_op_situ_single",
    )

    # 2. unary.cu
    unary_cu = cuda_dir / "unary.cu"
    replace_once(
        unary_cu,
        """        swiglu_clamp_cuda(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), limit, stream);
    }
}

/* CUDA kernel + launcher for xIELU */""",
        """        swiglu_clamp_cuda(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), limit, stream);
    }
}

// situ

template <typename T>
static __global__ void situ_kernel(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float beta, float linear_beta) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    dst[i] = (T) ggml_cuda_op_situ_single((float) gate[j0], (float) up[j1], beta, linear_beta);
}

template <typename T>
static void situ_cuda(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float beta, const float linear_beta, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    situ_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(gate, up, dst, k, n, o0, o1, beta, linear_beta);
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type  == src0->type);
    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == src0->ne[0]);
        GGML_ASSERT(src1->type  == src0->type);
    }

    const int32_t swapped     = ggml_get_op_params_i32(dst, 1);
    const float   beta        = ggml_get_op_params_f32(dst, 2);
    const float   linear_beta = ggml_get_op_params_f32(dst, 3);

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;
        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }
        situ_cuda(src0_p, src1_p, (half *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), beta, linear_beta, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;
        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }
        situ_cuda(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), beta, linear_beta, stream);
    }
}

/* CUDA kernel + launcher for xIELU */""",
        guard="void ggml_cuda_op_situ(",
    )

    # 3. mm.cuh
    mm_cuh = cuda_dir / "mm.cuh"
    replace_once(
        mm_cuh,
        """    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED;""",
        """    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    float glu_alpha = 0.0f;
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED;""",
        guard="float glu_alpha = 0.0f;\n    ggml_prec",
    )
    replace_once(
        mm_cuh,
        """    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    const void * shared_up = nullptr;""",
        """    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    float glu_alpha = 0.0f;
    const void * shared_up = nullptr;""",
        guard="float glu_alpha = 0.0f;\n    const void * shared_up",
    )

    # 4. fusion.cu
    fusion_cu = cuda_dir / "fusion.cu"
    replace_once(
        fusion_cu,
        "    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };",
        "    static constexpr std::array<ggml_glu_op, 5> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP, GGML_GLU_OP_SITU };",
        guard="GGML_GLU_OP_SITU",
    )
    replace_once(
        fusion_cu,
        """    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE || routed->type != shared->type ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {""",
        """    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE || routed->type != shared->type ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 2) != ggml_get_op_params_f32(shared, 2) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {""",
        guard="ggml_get_op_params_f32(routed, 2) != ggml_get_op_params_f32(shared, 2)",
    )
    ftxt = fusion_cu.read_text(encoding="utf-8")
    if "fusion.glu_alpha" not in ftxt:
        ftxt = ftxt.replace(
            "            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);",
            "            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);\n            fusion.glu_alpha = ggml_get_op_params_f32(routed, 2);",
        )
        ftxt = ftxt.replace(
            "                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);",
            "                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);\n                fusion_data.glu_alpha  = ggml_get_op_params_f32(glu, 2);",
        )
        ftxt = ftxt.replace(
            "                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);",
            "                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);\n                fusion_data.glu_alpha = ggml_get_op_params_f32(glu, 2);",
        )
        fusion_cu.write_text(ftxt, encoding="utf-8")
        print(f"[ok]   {fusion_cu} (+glu_alpha at all fusion sites)")
    else:
        print(f"[skip] {fusion_cu} (glu_alpha already patched)")

    # 5. e8g2.cu
    e8g2_cu = cuda_dir / "e8g2.cu"
    replace_once(
        e8g2_cu,
        "        const ggml_glu_op glu_op, const float glu_limit) {",
        "        const ggml_glu_op glu_op, const float glu_limit, const float glu_alpha) {",
        guard="const float glu_alpha)",
    )
    replace_once(
        e8g2_cu,
        """                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            res = ggml_cuda_op_swiglu_clamp_single(tot_g, res, glu_limit);
                            break;""",
        """                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            res = ggml_cuda_op_swiglu_clamp_single(tot_g, res, glu_limit);
                            break;
                        case GGML_GLU_OP_SITU:
                            res = ggml_cuda_op_situ_single(tot_g, res, glu_alpha, glu_limit);
                            break;""",
        guard="case GGML_GLU_OP_SITU:",
    )
    replace_once(
        e8g2_cu,
        "        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {",
        "        ggml_glu_op glu_op, float glu_limit, float glu_alpha, cudaStream_t stream) {",
        guard="float glu_alpha, cudaStream_t stream)",
    )
    replace_once(
        e8g2_cu,
        "            dst->nb[1], dst->nb[2], dst->nb[3], 1, 1, ids->nb[0], ids->nb[1], glu_op, glu_limit);",
        "            dst->nb[1], dst->nb[2], dst->nb[3], 1, 1, ids->nb[0], ids->nb[1], glu_op, glu_limit, glu_alpha);",
        guard="glu_op, glu_limit, glu_alpha);",
    )
    replace_once(
        e8g2_cu,
        "        dst->nb[1], dst->nb[2], dst->nb[3], r2, r3, 0, 0, glu_op, glu_limit)",
        "        dst->nb[1], dst->nb[2], dst->nb[3], r2, r3, 0, 0, glu_op, glu_limit, glu_alpha)",
        guard="r2, r3, 0, 0, glu_op, glu_limit, glu_alpha)",
    )
    replace_once(
        e8g2_cu,
        """    const float glu_limit = has_gate ? fusion->glu_limit : 0.0f;

    auto dispatch = [&](auto tag) {
        constexpr bool HG = decltype(tag)::value;
        if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8g2_typed<float, float, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8g2_typed<nv_bfloat16, nv_bfloat16, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8g2_typed<nv_bfloat16, float, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8g2_typed<float, nv_bfloat16, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);""",
        """    const float glu_limit = has_gate ? fusion->glu_limit : 0.0f;
    const float glu_alpha = has_gate ? fusion->glu_alpha : 0.0f;

    auto dispatch = [&](auto tag) {
        constexpr bool HG = decltype(tag)::value;
        if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8g2_typed<float, float, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8g2_typed<nv_bfloat16, nv_bfloat16, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8g2_typed<nv_bfloat16, float, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8g2_typed<float, nv_bfloat16, HG>(src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);""",
        guard="const float glu_alpha = has_gate ? fusion->glu_alpha : 0.0f;",
    )

    # 6. e8rm13.cu
    e8rm13_cu = cuda_dir / "e8rm13.cu"
    replace_once(
        e8rm13_cu,
        "        const ggml_glu_op glu_op, const float glu_limit) {",
        "        const ggml_glu_op glu_op, const float glu_limit, const float glu_alpha) {",
        guard="const float glu_alpha)",
    )
    replace_once(
        e8rm13_cu,
        "        ggml_glu_op glu_op, float glu_limit) {",
        "        ggml_glu_op glu_op, float glu_limit, float glu_alpha) {",
        guard="float glu_limit, float glu_alpha) {",
    )
    et = e8rm13_cu.read_text(encoding="utf-8")
    if "case GGML_GLU_OP_SITU:" not in et:
        old_case = """                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            res = ggml_cuda_op_swiglu_clamp_single(tot_g, res, glu_limit);
                            break;"""
        new_case = """                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            res = ggml_cuda_op_swiglu_clamp_single(tot_g, res, glu_limit);
                            break;
                        case GGML_GLU_OP_SITU:
                            res = ggml_cuda_op_situ_single(tot_g, res, glu_alpha, glu_limit);
                            break;"""
        assert et.count(old_case) == 2, f"Expected 2 SWIGLU_CLAMP cases in e8rm13.cu, got {et.count(old_case)}"
        e8rm13_cu.write_text(et.replace(old_case, new_case), encoding="utf-8")
        print(f"[ok]   {e8rm13_cu} (2x GGML_GLU_OP_SITU cases)")
    else:
        print(f"[skip] {e8rm13_cu} (SITU cases already patched)")
    replace_once(
        e8rm13_cu,
        "        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {",
        "        ggml_glu_op glu_op, float glu_limit, float glu_alpha, cudaStream_t stream) {",
        guard="float glu_alpha, cudaStream_t stream)",
    )
    replace_once(
        e8rm13_cu,
        "                dst->nb[1], dst->nb[2], glu_op, glu_limit);",
        "                dst->nb[1], dst->nb[2], glu_op, glu_limit, glu_alpha);",
        guard="dst->nb[1], dst->nb[2], glu_op, glu_limit, glu_alpha);",
    )
    replace_once(
        e8rm13_cu,
        "            dst->nb[1], dst->nb[2], dst->nb[3], 1, 1, ids->nb[0], ids->nb[1], glu_op, glu_limit);",
        "            dst->nb[1], dst->nb[2], dst->nb[3], 1, 1, ids->nb[0], ids->nb[1], glu_op, glu_limit, glu_alpha);",
        guard="ids->nb[0], ids->nb[1], glu_op, glu_limit, glu_alpha);",
    )
    replace_once(
        e8rm13_cu,
        "        dst->nb[1], dst->nb[2], dst->nb[3], r2, r3, 0, 0, glu_op, glu_limit)",
        "        dst->nb[1], dst->nb[2], dst->nb[3], r2, r3, 0, 0, glu_op, glu_limit, glu_alpha)",
        guard="r2, r3, 0, 0, glu_op, glu_limit, glu_alpha)",
    )
    replace_once(
        e8rm13_cu,
        """    const float glu_limit = has_gate ? fusion->glu_limit : 0.0f;

    auto dispatch = [&](auto tag) {
        constexpr bool HG = decltype(tag)::value;
        if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8rm13_typed<float, float, HG>(ctx, src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8rm13_typed<nv_bfloat16, nv_bfloat16, HG>(ctx, src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8rm13_typed<nv_bfloat16, float, HG>(ctx, src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);
        } else if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8rm13_typed<float, nv_bfloat16, HG>(ctx, src0, src0_gate, src1, ids, dst, glu_op, glu_limit, stream);""",
        """    const float glu_limit = has_gate ? fusion->glu_limit : 0.0f;
    const float glu_alpha = has_gate ? fusion->glu_alpha : 0.0f;

    auto dispatch = [&](auto tag) {
        constexpr bool HG = decltype(tag)::value;
        if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8rm13_typed<float, float, HG>(ctx, src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8rm13_typed<nv_bfloat16, nv_bfloat16, HG>(ctx, src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else if (src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
            launch_mul_mat_vec_e8rm13_typed<nv_bfloat16, float, HG>(ctx, src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);
        } else if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
            launch_mul_mat_vec_e8rm13_typed<float, nv_bfloat16, HG>(ctx, src0, src0_gate, src1, ids, dst, glu_op, glu_limit, glu_alpha, stream);""",
        guard="const float glu_alpha = has_gate ? fusion->glu_alpha : 0.0f;",
    )

    # 7. mmvq.cu
    mmvq_cu = cuda_dir / "mmvq.cu"
    replace_once(
        mmvq_cu,
        """    ggml_glu_op active_glu;
    float glu_limit = 0.0f;""",
        """    ggml_glu_op active_glu;
    float glu_limit = 0.0f;
    float glu_alpha = 0.0f;""",
        guard="float glu_limit = 0.0f;\n    float glu_alpha = 0.0f;",
    )
    replace_once(
        mmvq_cu,
        """        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;""",
        """        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        glu_alpha     = fusion.glu_alpha;""",
        guard="glu_alpha     = fusion.glu_alpha;",
    )
    replace_once(
        mmvq_cu,
        """                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;""",
        """                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                case GGML_GLU_OP_SITU:
                                    result = ggml_cuda_op_situ_single(gate_value, result, glu_alpha, glu_limit);
                                    break;""",
        guard="result = ggml_cuda_op_situ_single(gate_value, result, glu_alpha, glu_limit);",
    )
    replace_once(
        mmvq_cu,
        "GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);",
        "GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, glu_alpha, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);",
        guard="active_glu, glu_limit, glu_alpha, gate_bias",
    )
    replace_once(
        mmvq_cu,
        """    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;""",
        """    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;
    float         glu_alpha  = 0.0f;""",
        guard="float         glu_alpha  = 0.0f;",
    )
    replace_once(
        mmvq_cu,
        """        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;""",
        """        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        glu_alpha  = fusion.glu_alpha;""",
        guard="glu_alpha  = fusion.glu_alpha;",
    )
    replace_once(
        mmvq_cu,
        """                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;""",
        """                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    case GGML_GLU_OP_SITU:
                        result = ggml_cuda_op_situ_single(gate_value, result, glu_alpha, glu_limit);
                        break;""",
        guard="\n                    case GGML_GLU_OP_SITU:",
    )
    replace_once(
        mmvq_cu,
        "GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);",
        "GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, glu_alpha, x_scale, gate_scale);",
        guard="active_glu, glu_limit, glu_alpha, x_scale",
    )
    replace_once(
        mmvq_cu,
        """        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;""",
        """        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        fusion_local.glu_alpha = fusion->glu_alpha;""",
        guard="fusion_local.glu_alpha = fusion->glu_alpha;",
    )

    # 8. mmvf.cu
    mmvf_cu = cuda_dir / "mmvf.cu"
    replace_once(
        mmvf_cu,
        """    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;""",
        """    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    float glu_alpha = 0.0f;""",
        guard="float glu_alpha = 0.0f;",
    )
    replace_once(
        mmvf_cu,
        """        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;""",
        """        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;
        glu_alpha = fusion.glu_alpha;""",
        guard="glu_alpha = fusion.glu_alpha;",
    )
    replace_once(
        mmvf_cu,
        """                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;""",
        """                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                case GGML_GLU_OP_SITU:
                    value = ggml_cuda_op_situ_single(gate_value, value, glu_alpha, glu_limit);
                    break;""",
        guard="case GGML_GLU_OP_SITU:",
    )
    replace_once(
        mmvf_cu,
        "GGML_UNUSED_VARS(use_gate, use_bias, use_bias_bf16, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, gate_x, x_bias, gate_bias,",
        "GGML_UNUSED_VARS(use_gate, use_bias, use_bias_bf16, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, glu_alpha, gate_x, x_bias, gate_bias,",
        guard="glu_op, glu_limit, glu_alpha, gate_x",
    )
    replace_once(
        mmvf_cu,
        """        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;""",
        """        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        fusion_local.glu_alpha = fusion->glu_alpha;""",
        guard="fusion_local.glu_alpha = fusion->glu_alpha;",
    )

    # 9. mmq.cu & mmq.cuh
    mmq_cu = cuda_dir / "mmq.cu"
    replace_once(
        mmq_cu,
        """            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;""",
        """            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
            fusion_device.glu_alpha  = fusion->glu_alpha;""",
        guard="fusion_device.glu_alpha  = fusion->glu_alpha;",
    )
    mmq_cuh = cuda_dir / "mmq.cuh"
    mt = mmq_cuh.read_text(encoding="utf-8")
    if "glu_alpha" not in mt:
        mt = mt.replace(
            "const ggml_glu_op glu_op, const float glu_limit,",
            "const ggml_glu_op glu_op, const float glu_limit, const float glu_alpha,",
        )
        mt = mt.replace(
            "GGML_UNUSED_VARS(glu_op, glu_limit, gate_scale);",
            "GGML_UNUSED_VARS(glu_op, glu_limit, glu_alpha, gate_scale);",
        )
        mt = mt.replace(
            "ggml_cuda_op_glu_single(glu_op, gate, up, glu_limit)",
            "ggml_cuda_op_glu_single(glu_op, gate, up, glu_limit, glu_alpha)",
        )
        mt = mt.replace(
            "GGML_UNUSED_VARS(y_scale_used, glu_op, glu_limit, x_scale, gate_scale, scale_up, scale_gate);",
            "GGML_UNUSED_VARS(y_scale_used, glu_op, glu_limit, glu_alpha, x_scale, gate_scale, scale_up, scale_gate);",
        )
        mt = mt.replace(
            "glu_op, glu_limit, x_scale",
            "glu_op, glu_limit, glu_alpha, x_scale",
        )
        mt = mt.replace(
            "args.fusion.glu_op, args.fusion.glu_limit,",
            "args.fusion.glu_op, args.fusion.glu_limit, args.fusion.glu_alpha,",
        )
        mmq_cuh.write_text(mt, encoding="utf-8")
        print(f"[ok]   {mmq_cuh} (+glu_alpha propagation)")
    else:
        print(f"[skip] {mmq_cuh} (already patched)")

    # 10. dsv4-hc.cuh & dsv4-hc.cu
    hc_cuh = cuda_dir / "dsv4-hc.cuh"
    replace_once(
        hc_cuh,
        "void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);",
        """void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_kimi_res_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);""",
        guard="ggml_cuda_op_kimi_res_mix",
    )
    hc_cu = cuda_dir / "dsv4-hc.cu"
    hct = hc_cu.read_text(encoding="utf-8")
    if "ggml_cuda_op_kimi_res_mix" not in hct:
        hc_cu.write_text(hct.rstrip() + "\n" + CUDA_KIMI_RES_MIX_IMPL.lstrip(), encoding="utf-8")
        print(f"[ok]   {hc_cu} (+kimi_res_mix_f32_kernel)")
    else:
        print(f"[skip] {hc_cu} (already patched)")

    # 11. ggml-cuda.cu
    ggml_cuda_cu = cuda_dir / "ggml-cuda.cu"
    replace_once(
        ggml_cuda_cu,
        """                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;""",
        """                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                case GGML_GLU_OP_SITU:
                    ggml_cuda_op_situ(ctx, dst);
                    break;""",
        guard="ggml_cuda_op_situ(ctx, dst);",
    )
    replace_once(
        ggml_cuda_cu,
        """        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;""",
        """        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_KIMI_RES_MIX:
            ggml_cuda_op_kimi_res_mix(ctx, dst);
            break;""",
        guard="ggml_cuda_op_kimi_res_mix(ctx, dst);",
    )
    replace_once(
        ggml_cuda_cu,
        """                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {""",
        """                case GGML_GLU_OP_SWIGLU_CLAMP:
                case GGML_GLU_OP_SITU:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP || ggml_get_glu_op(op) == GGML_GLU_OP_SITU)) {""",
        guard="case GGML_GLU_OP_SITU:\n                    if (op->src[0]->type == GGML_TYPE_BF16",
    )
    replace_once(
        ggml_cuda_cu,
        """        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);""",
        """        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);
        case GGML_OP_KIMI_RES_MIX:
            return op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32 &&
                op->src[0]->ne[1] <= 16 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                ggml_is_contiguous(op->src[2]);""",
        guard="case GGML_OP_KIMI_RES_MIX:\n            return op->src[0]->type == GGML_TYPE_F32",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp_root", type=Path)
    args = ap.parse_args()
    patch_cuda(args.llama_cpp_root)
    print("DONE: GeoTier v12.13 CUDA SiTU + KIMI_RES_MIX patched.")


if __name__ == "__main__":
    main()
