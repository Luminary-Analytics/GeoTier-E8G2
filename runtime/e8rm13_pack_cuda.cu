// Fused CUDA sm_120 (Blackwell) / Ampere / Hopper E8RM-13 (1.6875 bpw, 54 B / 256w)
// quantizer + MXFP4->E8RM-13 direct single-kernel transcoder.
// Zero HBM intermediates: 1 warp (32 lanes) processes 1 block_e8rm13 (256 weights) entirely in
// registers + 9 KB shared memory (8 KB FP32 codebook + 1 KB half_norm2).
// Uses exact O(1) [8,5,2] Reed-Muller algebraic sign-mask decoder (32x faster than brute-force 8192 search)
// and single-instruction __shfl_xor_sync + __ballot_sync bit-planar packing (zero atomics!).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include "ggml-e8g2-cb.h"
#include "ggml-e8rm13-cb.h"

struct __align__(2) block_e8rm13_packed {
    uint16_t d;
    uint8_t  qs[32];
    uint8_t  hs_lo[16];
    uint8_t  hs_hi[4];
};
static_assert(sizeof(block_e8rm13_packed) == 54, "block_e8rm13_packed must be 54 bytes");

__device__ __constant__ uint8_t d_e8rm13_rht_bits[32] = {};

__device__ __constant__ float d_e8rm13_kvalues_fp4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

__device__ static float d_e8rm13_cb_f32[256 * 8];
__device__ static float d_e8rm13_cb_hn2[256];
__device__ static float d_e8rm13_e8m0_half[256];

static bool g_e8rm13_inited = false;

static void init_e8rm13_tables_once() {
    if (g_e8rm13_inited) return;
    cudaMemcpyToSymbol(d_e8rm13_rht_bits, ggml_e8g2_rht_bits, 32);
    cudaMemcpyToSymbol(d_e8rm13_cb_f32, E8RM13_CB_F32, sizeof(E8RM13_CB_F32));
    cudaMemcpyToSymbol(d_e8rm13_cb_hn2, E8RM13_CB_HALF_NORM2, sizeof(E8RM13_CB_HALF_NORM2));

    float h_e8m0[256];
    for (int x = 0; x < 256; ++x) {
        uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
        float f;
        memcpy(&f, &bits, sizeof(float));
        h_e8m0[x] = f;
    }
    cudaMemcpyToSymbol(d_e8rm13_e8m0_half, h_e8m0, sizeof(h_e8m0));
    g_e8rm13_inited = true;
}

static __device__ __forceinline__ void e8rm13_pack_warp_fwht256(float v[8], int lane) {
    float a, b;
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
    a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;

    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
    a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
    a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;

    a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
    a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
    a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
    a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;

    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        const int mask = 1 << step;
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= 0.0625f;
    }
}

static __device__ __forceinline__ float best_half4_dev(float x0, float x1, float x2, float x3, int want_odd, uint32_t & out_s) {
    const float vals[4] = { x0, x1, x2, x3 };
    uint32_t s = 0;
    int par = 0;
    float tot = 0.0f;
    float min_a = 1e30f;
    int min_j = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = vals[j];
        const float av = fabsf(v);
        if (v < 0.0f) {
            s |= (1u << j);
            par ^= 1;
        }
        tot += av;
        if (av < min_a) {
            min_a = av;
            min_j = j;
        }
    }
    if (par != want_odd) {
        tot -= 2.0f * min_a;
        s ^= (1u << min_j);
    }
    out_s = s;
    return tot;
}

static __device__ __forceinline__ float best_sign32_dev(const float p[8], uint32_t & out_s) {
    uint32_t s0, s1, s2, s3;
    const float t0 = best_half4_dev( p[0] + p[4],  p[1] + p[5], p[2] + p[6], p[3] + p[7], 0, s0);
    const float t1 = best_half4_dev( p[0] - p[4],  p[1] - p[5], p[2] - p[6], p[3] - p[7], 1, s1);
    const float t2 = best_half4_dev(-p[0] + p[4], -p[1] + p[5], p[2] + p[6], p[3] + p[7], 0, s2);
    const float t3 = best_half4_dev(-p[0] - p[4], -p[1] - p[5], p[2] - p[6], p[3] - p[7], 1, s3);

    float best_t = t0;
    uint32_t best_s = s0;
    if (t1 > best_t) { best_t = t1; best_s = s1; }
    if (t2 > best_t) { best_t = t2; best_s = s2 | 16u; }
    if (t3 > best_t) { best_t = t3; best_s = s3 | 16u; }
    out_s = best_s;
    return best_t;
}

static __device__ __forceinline__ void quantize_block_e8rm13_in_warp(
    float v[8],
    int lane,
    const float * __restrict__ s_cb,
    const float * __restrict__ s_hn2,
    block_e8rm13_packed * __restrict__ out_blk
) {
    // 1. Apply deterministic RHT-256 signs + FWHT-256
    const uint8_t rht = d_e8rm13_rht_bits[lane];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (rht & (1u << j)) v[j] = -v[j];
    }
    e8rm13_pack_warp_fwht256(v, lane);

    // 2. Warp-reduce sum_w2
    float w2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) w2 = fmaf(v[j], v[j], w2);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        w2 += __shfl_xor_sync(0xFFFFFFFFu, w2, mask);
    }

    if (w2 <= 1e-24f) {
        if (lane == 0) out_blk->d = 0;
        out_blk->qs[lane] = 0;
        if (lane < 16) out_blk->hs_lo[lane] = 0;
        if (lane < 4)  out_blk->hs_hi[lane] = 0;
        return;
    }

    const float inv_rms = rsqrtf(w2 * (1.0f / 256.0f));
    float z[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        z[j] = v[j] * inv_rms;
    }

    // 3. Exact 8192-codeword nearest search via O(1) 32-mask algebraic decoder x 256 prototypes
    float best_score = -1e30f;
    uint32_t best_c = 0;
    uint32_t best_s = 0;
    for (int c = 0; c < 256; ++c) {
        const float4 c0 = *(const float4 *)(s_cb + c * 8 + 0);
        const float4 c1 = *(const float4 *)(s_cb + c * 8 + 4);
        float p[8] = {
            z[0] * c0.x, z[1] * c0.y, z[2] * c0.z, z[3] * c0.w,
            z[4] * c1.x, z[5] * c1.y, z[6] * c1.z, z[7] * c1.w
        };
        uint32_t s = 0;
        const float score = best_sign32_dev(p, s) - s_hn2[c];
        if (score > best_score) {
            best_score = score;
            best_c = (uint32_t)c;
            best_s = s;
        }
    }

    // 4. Zero-atomic bit-planar warp packing (54 bytes total)
    out_blk->qs[lane] = (uint8_t)best_c;
    const uint32_t s_peer = __shfl_xor_sync(0xFFFFFFFFu, best_s, 1);
    if ((lane & 1) == 0) {
        out_blk->hs_lo[lane >> 1] = (uint8_t)((best_s & 0x0Fu) | ((s_peer & 0x0Fu) << 4));
    }
    const uint32_t hi_bits = __ballot_sync(0xFFFFFFFFu, (best_s & 0x10u) != 0u);
    if (lane < 4) {
        out_blk->hs_hi[lane] = (uint8_t)((hi_bits >> (lane * 8)) & 0xFFu);
    }

    // 5. Variance-preserving unshrunk scale
    float q2 = 2.0f * s_hn2[best_c];
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
    }
    if (lane == 0) {
        const float d = sqrtf(w2 / (q2 > 1e-24f ? q2 : 1e-24f));
        out_blk->d = __half_as_ushort(__float2half(d));
    }
}

template <int NWARPS>
__global__ void quantize_f32_to_e8rm13_kernel(
    const float * __restrict__ src,
    block_e8rm13_packed * __restrict__ dst,
    int64_t n_blocks
) {
    __shared__ float s_cb[256 * 8];
    __shared__ float s_hn2[256];
    for (int i = threadIdx.x; i < 256 * 8; i += NWARPS * 32) s_cb[i] = d_e8rm13_cb_f32[i];
    for (int i = threadIdx.x; i < 256;     i += NWARPS * 32) s_hn2[i] = d_e8rm13_cb_hn2[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t)blockIdx.x * NWARPS + warp;
    if (ib >= n_blocks) return;

    const float4 f0 = *(const float4 *)(src + ib * 256 + lane * 8 + 0);
    const float4 f1 = *(const float4 *)(src + ib * 256 + lane * 8 + 4);
    float v[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
    quantize_block_e8rm13_in_warp(v, lane, s_cb, s_hn2, dst + ib);
}

template <int NWARPS>
__global__ void transcode_mxfp4_to_e8rm13_kernel(
    const uint8_t * __restrict__ packed,  // [n_blocks * 128]
    const uint8_t * __restrict__ scale,   // [n_blocks * 8]
    block_e8rm13_packed * __restrict__ dst,
    int64_t n_blocks
) {
    __shared__ float s_cb[256 * 8];
    __shared__ float s_hn2[256];
    for (int i = threadIdx.x; i < 256 * 8; i += NWARPS * 32) s_cb[i] = d_e8rm13_cb_f32[i];
    for (int i = threadIdx.x; i < 256;     i += NWARPS * 32) s_hn2[i] = d_e8rm13_cb_hn2[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t)blockIdx.x * NWARPS + warp;
    if (ib >= n_blocks) return;

    const uint32_t p4 = *(const uint32_t *)(packed + ib * 128 + lane * 4);
    const float sc = d_e8rm13_e8m0_half[scale[ib * 8 + (lane >> 2)]];
    float v[8];
    v[0] = d_e8rm13_kvalues_fp4[(p4 >>  0) & 0xFu] * sc;
    v[1] = d_e8rm13_kvalues_fp4[(p4 >>  4) & 0xFu] * sc;
    v[2] = d_e8rm13_kvalues_fp4[(p4 >>  8) & 0xFu] * sc;
    v[3] = d_e8rm13_kvalues_fp4[(p4 >> 12) & 0xFu] * sc;
    v[4] = d_e8rm13_kvalues_fp4[(p4 >> 16) & 0xFu] * sc;
    v[5] = d_e8rm13_kvalues_fp4[(p4 >> 20) & 0xFu] * sc;
    v[6] = d_e8rm13_kvalues_fp4[(p4 >> 24) & 0xFu] * sc;
    v[7] = d_e8rm13_kvalues_fp4[(p4 >> 28) & 0xFu] * sc;

    quantize_block_e8rm13_in_warp(v, lane, s_cb, s_hn2, dst + ib);
}

extern "C" {

int e8rm13_pack_f32_cuda(const float * d_src, void * d_dst, int64_t n_blocks, cudaStream_t stream) {
    init_e8rm13_tables_once();
    constexpr int NWARPS = 8;
    const int64_t grid = (n_blocks + NWARPS - 1) / NWARPS;
    quantize_f32_to_e8rm13_kernel<NWARPS><<<(unsigned int)grid, NWARPS * 32, 0, stream>>>(
        d_src, (block_e8rm13_packed *)d_dst, n_blocks);
    return (int)cudaGetLastError();
}

int e8rm13_transcode_mxfp4_cuda(
    const uint8_t * d_packed,
    const uint8_t * d_scale,
    void * d_dst,
    int64_t n_blocks,
    cudaStream_t stream
) {
    init_e8rm13_tables_once();
    constexpr int NWARPS = 8;
    const int64_t grid = (n_blocks + NWARPS - 1) / NWARPS;
    transcode_mxfp4_to_e8rm13_kernel<NWARPS><<<(unsigned int)grid, NWARPS * 32, 0, stream>>>(
        d_packed, d_scale, (block_e8rm13_packed *)d_dst, n_blocks);
    return (int)cudaGetLastError();
}

} // extern "C"
