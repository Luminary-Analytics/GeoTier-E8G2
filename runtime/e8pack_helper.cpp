#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

extern "C" {
void quantize_row_e8g2_ref(const float * x, void * y, int64_t k);
void quantize_row_e8rm13_ref(const float * x, void * y, int64_t k);
void dequantize_row_e8g2(const void * x, float * y, int64_t k);
void dequantize_row_e8rm13(const void * x, float * y, int64_t k);
void dequantize_row_q4_K(const void * x, float * y, int64_t k);
void dequantize_row_q6_K(const void * x, float * y, int64_t k);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline void convert_bf16_row(const uint16_t * src, float * dst, int64_t k) {
    for (int64_t i = 0; i < k; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

extern "C" {

// Pack contiguous BF16 matrix [n_rows, k] (k % 256 == 0) into E8G2 (66 B/256) and/or E8RM13 (54 B/256).
void pack_bf16_rows_mt(
    const uint16_t * bf16,
    uint8_t * out_e8g2,
    uint8_t * out_e8rm13,
    int64_t n_rows,
    int64_t k,
    int n_threads
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_rows) n_threads = static_cast<int>(n_rows);
    const int64_t blocks_per_row = k / 256;
    const int64_t row_bytes_g2   = blocks_per_row * 66;
    const int64_t row_bytes_rm13 = blocks_per_row * 54;

    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const int64_t r0 = (n_rows * t) / n_threads;
        const int64_t r1 = (n_rows * (t + 1)) / n_threads;
        threads.emplace_back([=]() {
            std::vector<float> buf(static_cast<size_t>(k));
            for (int64_t r = r0; r < r1; ++r) {
                convert_bf16_row(bf16 + r * k, buf.data(), k);
                if (out_e8g2) {
                    quantize_row_e8g2_ref(buf.data(), out_e8g2 + r * row_bytes_g2, k);
                }
                if (out_e8rm13) {
                    quantize_row_e8rm13_ref(buf.data(), out_e8rm13 + r * row_bytes_rm13, k);
                }
            }
        });
    }
    for (auto & th : threads) th.join();
}

// Pack fused HF gate_up_proj BF16 [n_exp, 2*n_ff, n_embd] into separate gate [n_exp, n_ff, n_embd]
// and up [n_exp, n_ff, n_embd] tensors in E8G2 and/or E8RM13 without copying BF16.
void pack_bf16_gate_up_mt(
    const uint16_t * bf16,
    uint8_t * gate_e8g2,
    uint8_t * up_e8g2,
    uint8_t * gate_e8rm13,
    uint8_t * up_e8rm13,
    int64_t n_exp,
    int64_t n_ff,
    int64_t n_embd,
    int n_threads
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_exp) n_threads = static_cast<int>(n_exp);
    const int64_t blocks_per_row = n_embd / 256;
    const int64_t row_bytes_g2   = blocks_per_row * 66;
    const int64_t row_bytes_rm13 = blocks_per_row * 54;

    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const int64_t e0 = (n_exp * t) / n_threads;
        const int64_t e1 = (n_exp * (t + 1)) / n_threads;
        threads.emplace_back([=]() {
            std::vector<float> buf(static_cast<size_t>(n_embd));
            for (int64_t e = e0; e < e1; ++e) {
                const uint16_t * exp_base = bf16 + e * (2 * n_ff) * n_embd;
                for (int64_t r = 0; r < n_ff; ++r) {
                    const int64_t out_row = e * n_ff + r;
                    // Gate half: rows [0 .. n_ff-1]
                    convert_bf16_row(exp_base + r * n_embd, buf.data(), n_embd);
                    if (gate_e8g2)   quantize_row_e8g2_ref(buf.data(), gate_e8g2 + out_row * row_bytes_g2, n_embd);
                    if (gate_e8rm13) quantize_row_e8rm13_ref(buf.data(), gate_e8rm13 + out_row * row_bytes_rm13, n_embd);
                    // Up half: rows [n_ff .. 2*n_ff-1]
                    convert_bf16_row(exp_base + (n_ff + r) * n_embd, buf.data(), n_embd);
                    if (up_e8g2)     quantize_row_e8g2_ref(buf.data(), up_e8g2 + out_row * row_bytes_g2, n_embd);
                    if (up_e8rm13)   quantize_row_e8rm13_ref(buf.data(), up_e8rm13 + out_row * row_bytes_rm13, n_embd);
                }
            }
        });
    }
    for (auto & th : threads) th.join();
}

// Verify cosine similarity & relative RMSE between BF16 reference and quantized buffer.
// qtype: 12=Q4_K, 14=Q6_K, 44=E8G2, 46=E8RM13
void verify_bf16_vs_quant(
    const uint16_t * bf16,
    const uint8_t * qbuf,
    int qtype,
    int64_t n_elems,
    double * out_cos,
    double * out_rel_rmse
) {
    std::vector<float> ref(static_cast<size_t>(n_elems));
    std::vector<float> rec(static_cast<size_t>(n_elems));
    convert_bf16_row(bf16, ref.data(), n_elems);
    if (qtype == 12)      dequantize_row_q4_K(qbuf, rec.data(), n_elems);
    else if (qtype == 14) dequantize_row_q6_K(qbuf, rec.data(), n_elems);
    else if (qtype == 44) dequantize_row_e8g2(qbuf, rec.data(), n_elems);
    else if (qtype == 46) dequantize_row_e8rm13(qbuf, rec.data(), n_elems);

    double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0;
    for (int64_t i = 0; i < n_elems; ++i) {
        double a = ref[i], b = rec[i];
        dot  += a * b;
        na   += a * a;
        nb   += b * b;
        double d = a - b;
        err2 += d * d;
    }
    *out_cos      = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    *out_rel_rmse = (na > 0.0) ? std::sqrt(err2 / na) : 0.0;
}

} // extern "C"
