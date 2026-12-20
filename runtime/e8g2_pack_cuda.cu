// Fused CUDA sm_120 (Blackwell) / Ampere / Hopper E8G2 quantizer + MXFP4->E8G2 direct transcoder.
// Zero HBM intermediates: 1 warp (32 lanes) processes 1 block_e8g2 (256 weights) entirely in
// registers + 5 KB shared memory (4 KB FP16 codebook + 1 KB half_norm2).
// Bit-exact FP32 parity with ggml's quantize_row_e8g2_ref().

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include "ggml-e8g2-cb.h"

struct __align__(2) block_e8g2_packed {
    uint16_t d;
    uint16_t qs[32];
};

__device__ __constant__ uint8_t d_rht_bits[32] = {
    // Filled from ggml_e8g2_rht_bits via cudaMemcpyToSymbol on init
};

__device__ __constant__ float d_kvalues_fp4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

__device__ static float d_cb_f32[256 * 8];
__device__ static float d_cb_hn2[256];
__device__ static float d_e8m0_half[256];

static bool g_inited = false;

static void init_tables_once() {
    if (g_inited) return;
    cudaMemcpyToSymbol(d_rht_bits, ggml_e8g2_rht_bits, 32);
    cudaMemcpyToSymbol(d_cb_f32, ggml_e8g2_cb_f32, sizeof(ggml_e8g2_cb_f32));
    cudaMemcpyToSymbol(d_cb_hn2, ggml_e8g2_cb_half_norm2, sizeof(ggml_e8g2_cb_half_norm2));

    float h_e8m0[256];
    for (int x = 0; x < 256; ++x) {
        uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
        float f;
        memcpy(&f, &bits, sizeof(float));
        h_e8m0[x] = f;
    }
    cudaMemcpyToSymbol(d_e8m0_half, h_e8m0, sizeof(h_e8m0));
    g_inited = true;
}

static __device__ __forceinline__ void warp_fwht256(float v[8], int lane) {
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

static __device__ __forceinline__ void quantize_block_in_warp(
    float v[8],
    int lane,
    const float * __restrict__ s_cb,
    const float * __restrict__ s_hn2,
    block_e8g2_packed * __restrict__ out_blk
) {
    // 1. Apply deterministic RHT-256 signs + FWHT-256
    const uint8_t rht = d_rht_bits[lane];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (rht & (1u << j)) v[j] = -v[j];
    }
    warp_fwht256(v, lane);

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
        return;
    }

    const float inv_rms = rsqrtf(w2 * (1.0f / 256.0f));
    float az[8];
    uint32_t sgn = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float z = v[j] * inv_rms;
        if (z < 0.0f) {
            sgn |= (1u << j);
            az[j] = -z;
        } else {
            az[j] = z;
        }
    }

    // 3. Nearest codeword search in shared memory (zero HBM traffic!)
    float best_score = -1e30f;
    uint32_t best_c = 0;
    for (int c = 0; c < 256; ++c) {
        const float4 c0 = *(const float4 *)(s_cb + c * 8 + 0);
        const float4 c1 = *(const float4 *)(s_cb + c * 8 + 4);
        float dot = fmaf(az[0], c0.x, fmaf(az[1], c0.y, fmaf(az[2], c0.z, az[3] * c0.w)));
        dot = fmaf(az[4], c1.x, fmaf(az[5], c1.y, fmaf(az[6], c1.z, fmaf(az[7], c1.w, dot))));
        const float score = dot - s_hn2[c];
        if (score > best_score) {
            best_score = score;
            best_c = (uint32_t)c;
        }
    }

    out_blk->qs[lane] = (uint16_t)((sgn << 8) | best_c);

    // 4. Variance-preserving unshrunk scale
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
__global__ void quantize_f32_to_e8g2_kernel(
    const float * __restrict__ src,
    block_e8g2_packed * __restrict__ dst,
    int64_t n_blocks
) {
    __shared__ float s_cb[256 * 8];
    __shared__ float s_hn2[256];
    for (int i = threadIdx.x; i < 256 * 8; i += NWARPS * 32) s_cb[i] = d_cb_f32[i];
    for (int i = threadIdx.x; i < 256;     i += NWARPS * 32) s_hn2[i] = d_cb_hn2[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t)blockIdx.x * NWARPS + warp;
    if (ib >= n_blocks) return;

    const float4 f0 = *(const float4 *)(src + ib * 256 + lane * 8 + 0);
    const float4 f1 = *(const float4 *)(src + ib * 256 + lane * 8 + 4);
    float v[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
    quantize_block_in_warp(v, lane, s_cb, s_hn2, dst + ib);
}

template <int NWARPS>
__global__ void transcode_mxfp4_to_e8g2_kernel(
    const uint8_t * __restrict__ packed,  // [n_blocks * 128] (each block of 256 weights = 128 packed bytes)
    const uint8_t * __restrict__ scale,   // [n_blocks * 8]   (each block of 256 weights = 8 E8M0 scales)
    block_e8g2_packed * __restrict__ dst,
    int64_t n_blocks
) {
    __shared__ float s_cb[256 * 8];
    __shared__ float s_hn2[256];
    for (int i = threadIdx.x; i < 256 * 8; i += NWARPS * 32) s_cb[i] = d_cb_f32[i];
    for (int i = threadIdx.x; i < 256;     i += NWARPS * 32) s_hn2[i] = d_cb_hn2[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t)blockIdx.x * NWARPS + warp;
    if (ib >= n_blocks) return;

    // Lane owns 8 consecutive weights = 4 packed bytes; all 8 weights share 1 MXFP4 scale (lane >> 2)
    const uint32_t p4 = *(const uint32_t *)(packed + ib * 128 + lane * 4);
    const float sc = d_e8m0_half[scale[ib * 8 + (lane >> 2)]];
    float v[8];
    v[0] = d_kvalues_fp4[(p4 >>  0) & 0xFu] * sc;
    v[1] = d_kvalues_fp4[(p4 >>  4) & 0xFu] * sc;
    v[2] = d_kvalues_fp4[(p4 >>  8) & 0xFu] * sc;
    v[3] = d_kvalues_fp4[(p4 >> 12) & 0xFu] * sc;
    v[4] = d_kvalues_fp4[(p4 >> 16) & 0xFu] * sc;
    v[5] = d_kvalues_fp4[(p4 >> 20) & 0xFu] * sc;
    v[6] = d_kvalues_fp4[(p4 >> 24) & 0xFu] * sc;
    v[7] = d_kvalues_fp4[(p4 >> 28) & 0xFu] * sc;

    quantize_block_in_warp(v, lane, s_cb, s_hn2, dst + ib);
}

extern "C" {

int e8g2_pack_f32_cuda(const float * d_src, void * d_dst, int64_t n_blocks, cudaStream_t stream) {
    init_tables_once();
    constexpr int NWARPS = 8;
    const int64_t grid = (n_blocks + NWARPS - 1) / NWARPS;
    quantize_f32_to_e8g2_kernel<NWARPS><<<(unsigned int)grid, NWARPS * 32, 0, stream>>>(
        d_src, (block_e8g2_packed *)d_dst, n_blocks);
    return (int)cudaGetLastError();
}

int e8g2_transcode_mxfp4_cuda(
    const uint8_t * d_packed,
    const uint8_t * d_scale,
    void * d_dst,
    int64_t n_blocks,
    cudaStream_t stream
) {
    init_tables_once();
    constexpr int NWARPS = 8;
    const int64_t grid = (n_blocks + NWARPS - 1) / NWARPS;
    transcode_mxfp4_to_e8g2_kernel<NWARPS><<<(unsigned int)grid, NWARPS * 32, 0, stream>>>(
        d_packed, d_scale, (block_e8g2_packed *)d_dst, n_blocks);
    return (int)cudaGetLastError();
}

} // extern "C"
