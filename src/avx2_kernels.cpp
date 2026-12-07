#include "mneme_kv/avx2_kernels.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#endif

namespace mneme_kv {

// ---------------------------------------------------------------------------
// SpinThreadPool (hybrid low-latency spin -> zero-CPU sleep barrier)
// ---------------------------------------------------------------------------
SpinThreadPool::SpinThreadPool(int32_t num_threads) {
    if (num_threads <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        num_threads = (hc >= 4) ? static_cast<int32_t>(std::min<unsigned>(hc / 2, 16)) : 1;
        if (num_threads < 1) num_threads = 1;
    }
    n_threads_ = num_threads;
    for (int32_t t = 1; t < n_threads_; ++t) {
        workers_.emplace_back([this, t] {
#ifdef _WIN32
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
            uint64_t my_gen = 0;
            while (true) {
                int spins = 0;
                while (gen_.load(std::memory_order_acquire) == my_gen) {
                    if (stop_.load(std::memory_order_relaxed)) return;
                    if (++spins < 250) {
                        _mm_pause();
                    } else {
                        std::unique_lock<std::mutex> lk(wake_mtx_);
                        wake_cv_.wait(lk, [&] {
                            return stop_.load(std::memory_order_acquire) ||
                                   gen_.load(std::memory_order_acquire) != my_gen;
                        });
                        break;
                    }
                }
                my_gen = gen_.load(std::memory_order_acquire);
                if (stop_.load(std::memory_order_acquire)) return;
                int32_t act = cur_active_;
                if (t < act) {
                    int32_t s = (cur_total_ * t) / act;
                    int32_t e = (cur_total_ * (t + 1)) / act;
                    if (s < e) (*cur_fn_)(s, e);
                }
                done_cnt_.fetch_add(1, std::memory_order_release);
            }
        });
    }
}

SpinThreadPool::~SpinThreadPool() {
    {
        std::lock_guard<std::mutex> lk(wake_mtx_);
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
    }
    wake_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void SpinThreadPool::parallel_for(int32_t total_items, const std::function<void(int32_t, int32_t)>& fn) {
    if (n_threads_ <= 1 || total_items <= 1) {
        if (total_items > 0) fn(0, total_items);
        return;
    }
    int32_t act = std::min(n_threads_, total_items);
    cur_total_  = total_items;
    cur_active_ = act;
    cur_fn_     = &fn;
    done_cnt_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(wake_mtx_);
        gen_.fetch_add(1, std::memory_order_release);
    }
    wake_cv_.notify_all();
    int32_t e0 = total_items / act;
    if (e0 > 0) fn(0, e0);
    while (done_cnt_.load(std::memory_order_acquire) < n_threads_ - 1) {
        _mm_pause();
    }
}

// ---------------------------------------------------------------------------
// IEEE-754 fp32 <-> fp16 conversions
// ---------------------------------------------------------------------------
uint16_t fp32_to_fp16_scalar(float f) {
    __m128 v = _mm_set_ss(f);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_extract_epi16(h, 0));
}

float fp16_to_fp32_scalar(uint16_t h) {
    __m128i vh = _mm_cvtsi32_si128(static_cast<int>(h));
    __m128 vf = _mm_cvtph_ps(vh);
    return _mm_cvtss_f32(vf);
}

void fp32_to_fp16_vec(const float* src, uint16_t* dst, int32_t n) {
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vf = _mm256_loadu_ps(src + i);
        __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), vh);
    }
    for (; i < n; ++i) dst[i] = fp32_to_fp16_scalar(src[i]);
}

void fp16_to_fp32_vec(const uint16_t* src, float* dst, int32_t n) {
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256 vf = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(dst + i, vf);
    }
    for (; i < n; ++i) dst[i] = fp16_to_fp32_scalar(src[i]);
}

// ---------------------------------------------------------------------------
// Quantization Helpers (Q4_0 / Q8_0 SpecQ + Group-32 Q8_0 KV Pages)
// ---------------------------------------------------------------------------
void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int32_t cols) {
    const int32_t nb = cols / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const float* p = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
        float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = scale;
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::lround(p[i] * inv_s));
            dst[b].qs[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

void quantize_matrix_q4_0(const float* src, BlockQ4_0* dst, int32_t rows, int32_t cols) {
    const int32_t nb = cols / 32;
    for (int32_t r = 0; r < rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        BlockQ4_0* out = dst + static_cast<size_t>(r) * nb;
        for (int32_t b = 0; b < nb; ++b) {
            const float* p = row + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            float scale = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
            float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            out[b].scale = scale;
            for (int i = 0; i < 16; ++i) {
                int lo = std::clamp(static_cast<int>(std::lround(p[i] * inv_s)), -7, 7) + 8;
                int hi = std::clamp(static_cast<int>(std::lround(p[i + 16] * inv_s)), -7, 7) + 8;
                out[b].qs[i] = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
            }
        }
    }
}

void quantize_matrix_q8_0(const float* src, BlockQ8_0* dst, int32_t rows, int32_t cols) {
    const int32_t nb = cols / 32;
    for (int32_t r = 0; r < rows; ++r) {
        quantize_row_q8_0(src + static_cast<size_t>(r) * cols, dst + static_cast<size_t>(r) * nb, cols);
    }
}

void quantize_vec_fp32_to_q8kv(const float* src_fp32, BlockQ8KV* dst, int32_t head_dim) {
    const int32_t nb = head_dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const float* p = src_fp32 + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
        float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        uint16_t s16 = fp32_to_fp16_scalar(scale);
        float s_eff = fp16_to_fp32_scalar(s16);
        float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
        dst[b].scale_fp16 = s16;
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::lround(p[i] * inv_s));
            dst[b].qs[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

void quantize_vec_fp16_to_q8kv(const uint16_t* src_fp16, BlockQ8KV* dst, int32_t head_dim) {
    float tmp[512];
    if (head_dim <= 512) {
        fp16_to_fp32_vec(src_fp16, tmp, head_dim);
        quantize_vec_fp32_to_q8kv(tmp, dst, head_dim);
    } else {
        std::vector<float> buf(head_dim);
        fp16_to_fp32_vec(src_fp16, buf.data(), head_dim);
        quantize_vec_fp32_to_q8kv(buf.data(), dst, head_dim);
    }
}

void dequantize_vec_q8kv_to_fp16(const BlockQ8KV* src, uint16_t* dst_fp16, int32_t head_dim) {
    const int32_t nb = head_dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        float sc = fp16_to_fp32_scalar(src[b].scale_fp16);
        for (int i = 0; i < 32; ++i) {
            dst_fp16[b * 32 + i] = fp32_to_fp16_scalar(static_cast<float>(src[b].qs[i]) * sc);
        }
    }
}

void quantize_vec_fp32_to_q4kv(const float* src_fp32, BlockQ4KV* dst, int32_t head_dim) {
    const int32_t nb = head_dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const float* p = src_fp32 + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
        float scale = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
        uint16_t s16 = fp32_to_fp16_scalar(scale);
        float s_eff = fp16_to_fp32_scalar(s16);
        float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
        dst[b].scale_fp16 = s16;
        for (int i = 0; i < 16; ++i) {
            int lo = std::clamp(static_cast<int>(std::lround(p[i] * inv_s)), -7, 7) + 8;
            int hi = std::clamp(static_cast<int>(std::lround(p[i + 16] * inv_s)), -7, 7) + 8;
            dst[b].qs[i] = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
        }
    }
}

void quantize_vec_fp16_to_q4kv(const uint16_t* src_fp16, BlockQ4KV* dst, int32_t head_dim) {
    float tmp[512];
    if (head_dim <= 512) {
        fp16_to_fp32_vec(src_fp16, tmp, head_dim);
        quantize_vec_fp32_to_q4kv(tmp, dst, head_dim);
    } else {
        std::vector<float> buf(head_dim);
        fp16_to_fp32_vec(src_fp16, buf.data(), head_dim);
        quantize_vec_fp32_to_q4kv(buf.data(), dst, head_dim);
    }
}

// ---------------------------------------------------------------------------
// AVX2 Low-Level Dot & Norm Kernels
// ---------------------------------------------------------------------------
static inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float avx2_dot_fp32(const float* a, const float* b, int32_t n) {
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float res = hsum256(acc);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

static inline float avx2_dot_q4_q8(const BlockQ4_0* wb, const BlockQ8_0* xb, int32_t n_blocks) {
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    const __m256i offset8  = _mm256_set1_epi8(8);
    const __m256i ones16   = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();

    for (int32_t b = 0; b < n_blocks; ++b) {
        __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb[b].qs));
        __m128i lo = _mm_and_si128(packed, low_mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), low_mask);
        __m256i w32 = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), offset8);
        __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[b].qs));

        __m256i w_abs = _mm256_sign_epi8(w32, w32);
        __m256i x_sgn = _mm256_sign_epi8(x32, w32);
        __m256i prod16 = _mm256_maddubs_epi16(w_abs, x_sgn);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        __m256 sc = _mm256_set1_ps(wb[b].scale * xb[b].scale);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), sc, acc);
    }
    return hsum256(acc);
}

static inline float avx2_dot_q8_q8(const BlockQ8_0* wb, const BlockQ8_0* xb, int32_t n_blocks) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int32_t b = 0; b < n_blocks; ++b) {
        __m256i w32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb[b].qs));
        __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[b].qs));
        __m256i w_abs = _mm256_sign_epi8(w32, w32);
        __m256i x_sgn = _mm256_sign_epi8(x32, w32);
        __m256i prod16 = _mm256_maddubs_epi16(w_abs, x_sgn);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        __m256 sc = _mm256_set1_ps(wb[b].scale * xb[b].scale);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), sc, acc);
    }
    return hsum256(acc);
}

static inline float avx2_dot_q8kv_q8(const BlockQ8KV* kb, const BlockQ8_0* qb, int32_t n_blocks) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int32_t b = 0; b < n_blocks; ++b) {
        __m256i k32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kb[b].qs));
        __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[b].qs));
        __m256i k_abs = _mm256_sign_epi8(k32, k32);
        __m256i q_sgn = _mm256_sign_epi8(q32, k32);
        __m256i prod16 = _mm256_maddubs_epi16(k_abs, q_sgn);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        float ks = fp16_to_fp32_scalar(kb[b].scale_fp16);
        __m256 sc = _mm256_set1_ps(ks * qb[b].scale);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), sc, acc);
    }
    return hsum256(acc);
}

void rms_norm_avx2(const float* x, const float* weight, float eps, float* out, int32_t n) {
    float sum_sq = avx2_dot_fp32(x, x, n);
    float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    __m256 v_inv = _mm256_set1_ps(inv_rms);
    int32_t i = 0;
    if (weight) {
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw));
        }
        for (; i < n; ++i) out[i] = x[i] * inv_rms * weight[i];
    } else {
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), v_inv));
        }
        for (; i < n; ++i) out[i] = x[i] * inv_rms;
    }
}

void apply_rope_inplace(float* q, int32_t num_heads, int32_t head_dim, int32_t pos, float rope_theta) {
    const int32_t half = head_dim / 2;
    std::vector<float> cos_v(half), sin_v(half);
    for (int32_t i = 0; i < half; ++i) {
        double freq = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * i) / head_dim);
        double ang = static_cast<double>(pos) * freq;
        cos_v[i] = static_cast<float>(std::cos(ang));
        sin_v[i] = static_cast<float>(std::sin(ang));
    }
    for (int32_t h = 0; h < num_heads; ++h) {
        float* qh = q + static_cast<size_t>(h) * head_dim;
        for (int32_t i = 0; i < half; ++i) {
            float x1 = qh[i];
            float x2 = qh[i + half];
            qh[i]        = x1 * cos_v[i] - x2 * sin_v[i];
            qh[i + half] = x2 * cos_v[i] + x1 * sin_v[i];
        }
    }
}

void matvec_specq(
    SpinThreadPool& pool,
    const float* x_norm,
    const void* w_data,
    int32_t wq_type,
    const float* bias,
    float* out,
    int32_t out_dim,
    int32_t in_dim
) {
    if (wq_type == MNEME_KV_WQ_FP32) {
        const float* W = static_cast<const float*>(w_data);
        pool.parallel_for(out_dim, [&](int32_t r0, int32_t r1) {
            for (int32_t r = r0; r < r1; ++r) {
                float v = avx2_dot_fp32(W + static_cast<size_t>(r) * in_dim, x_norm, in_dim);
                out[r] = bias ? (v + bias[r]) : v;
            }
        });
    } else if (wq_type == MNEME_KV_WQ_Q4_0) {
        const int32_t nb = in_dim / 32;
        std::vector<BlockQ8_0> xq8(nb);
        quantize_row_q8_0(x_norm, xq8.data(), in_dim);
        const BlockQ4_0* W = static_cast<const BlockQ4_0*>(w_data);
        pool.parallel_for(out_dim, [&](int32_t r0, int32_t r1) {
            for (int32_t r = r0; r < r1; ++r) {
                float v = avx2_dot_q4_q8(W + static_cast<size_t>(r) * nb, xq8.data(), nb);
                out[r] = bias ? (v + bias[r]) : v;
            }
        });
    } else if (wq_type == MNEME_KV_WQ_Q8_0) {
        const int32_t nb = in_dim / 32;
        std::vector<BlockQ8_0> xq8(nb);
        quantize_row_q8_0(x_norm, xq8.data(), in_dim);
        const BlockQ8_0* W = static_cast<const BlockQ8_0*>(w_data);
        pool.parallel_for(out_dim, [&](int32_t r0, int32_t r1) {
            for (int32_t r = r0; r < r1; ++r) {
                float v = avx2_dot_q8_q8(W + static_cast<size_t>(r) * nb, xq8.data(), nb);
                out[r] = bias ? (v + bias[r]) : v;
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Quest Bounding-Box Dot Products (Classic alpha=1.0 & BasinKV alpha-weighted)
// ---------------------------------------------------------------------------
float quest_box_upper_dot_avx2(
    const float* q_fp32,
    const uint16_t* k_min_fp16,
    const uint16_t* k_max_fp16,
    int32_t head_dim
) {
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= head_dim; i += 8) {
        __m256 vq  = _mm256_loadu_ps(q_fp32 + i);
        __m256 vlo = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_min_fp16 + i)));
        __m256 vhi = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_max_fp16 + i)));
        __m256 p1  = _mm256_mul_ps(vq, vlo);
        __m256 p2  = _mm256_mul_ps(vq, vhi);
        acc = _mm256_add_ps(acc, _mm256_max_ps(p1, p2));
    }
    float res = hsum256(acc);
    for (; i < head_dim; ++i) {
        float qv = q_fp32[i];
        float a = qv * fp16_to_fp32_scalar(k_min_fp16[i]);
        float b = qv * fp16_to_fp32_scalar(k_max_fp16[i]);
        res += (a > b) ? a : b;
    }
    return res;
}

float quest_box_alpha_dot_avx2(
    const float* q_fp32,
    const uint16_t* k_min_fp16,
    const uint16_t* k_max_fp16,
    int32_t head_dim,
    float alpha
) {
    if (alpha >= 0.999f) {
        return quest_box_upper_dot_avx2(q_fp32, k_min_fp16, k_max_fp16, head_dim);
    }
    const __m256 v_half   = _mm256_set1_ps(0.5f);
    const __m256 v_ahalf  = _mm256_set1_ps(0.5f * alpha);
    const __m256 v_sign   = _mm256_set1_ps(-0.0f);
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= head_dim; i += 8) {
        __m256 vq   = _mm256_loadu_ps(q_fp32 + i);
        __m256 vlo  = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_min_fp16 + i)));
        __m256 vhi  = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_max_fp16 + i)));
        __m256 vmid = _mm256_mul_ps(_mm256_add_ps(vlo, vhi), v_half);
        __m256 vrad = _mm256_mul_ps(_mm256_sub_ps(vhi, vlo), v_ahalf);
        __m256 vabs = _mm256_andnot_ps(v_sign, vq);
        acc = _mm256_fmadd_ps(vq, vmid, acc);
        acc = _mm256_fmadd_ps(vabs, vrad, acc);
    }
    float res = hsum256(acc);
    for (; i < head_dim; ++i) {
        float qv = q_fp32[i];
        float lo = fp16_to_fp32_scalar(k_min_fp16[i]);
        float hi = fp16_to_fp32_scalar(k_max_fp16[i]);
        res += qv * (0.5f * (lo + hi)) + std::fabs(qv) * (0.5f * alpha * (hi - lo));
    }
    return res;
}

void quest_box_alpha_dot_group_avx2(
    const float* q_group_fp32,
    int32_t n_q,
    const uint16_t* k_min_fp16,
    const uint16_t* k_max_fp16,
    int32_t head_dim,
    float alpha,
    float inv_sqrt_d,
    float* out_scores
) {
    if (head_dim > 512 || n_q <= 1) {
        for (int32_t q = 0; q < n_q; ++q) {
            out_scores[q] = quest_box_alpha_dot_avx2(q_group_fp32 + static_cast<size_t>(q) * head_dim, k_min_fp16, k_max_fp16, head_dim, alpha) * inv_sqrt_d;
        }
        return;
    }
    if (alpha >= 0.999f) {
        float lo_f[512], hi_f[512];
        fp16_to_fp32_vec(k_min_fp16, lo_f, head_dim);
        fp16_to_fp32_vec(k_max_fp16, hi_f, head_dim);
        for (int32_t q = 0; q < n_q; ++q) {
            const float* qp = q_group_fp32 + static_cast<size_t>(q) * head_dim;
            __m256 acc = _mm256_setzero_ps();
            int32_t i = 0;
            for (; i + 8 <= head_dim; i += 8) {
                __m256 vq = _mm256_loadu_ps(qp + i);
                __m256 p1 = _mm256_mul_ps(vq, _mm256_loadu_ps(lo_f + i));
                __m256 p2 = _mm256_mul_ps(vq, _mm256_loadu_ps(hi_f + i));
                acc = _mm256_add_ps(acc, _mm256_max_ps(p1, p2));
            }
            float res = hsum256(acc);
            for (; i < head_dim; ++i) {
                float a = qp[i] * lo_f[i], b = qp[i] * hi_f[i];
                res += (a > b) ? a : b;
            }
            out_scores[q] = res * inv_sqrt_d;
        }
        return;
    }
    // Precompute mid[d] & alpha*rad[d] ONCE from k_min/k_max, then score all `n_q` GQA heads from L1!
    float mid_f[512], rad_f[512];
    const __m256 v_half  = _mm256_set1_ps(0.5f);
    const __m256 v_ahalf = _mm256_set1_ps(0.5f * alpha);
    int32_t i = 0;
    for (; i + 8 <= head_dim; i += 8) {
        __m256 vlo = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_min_fp16 + i)));
        __m256 vhi = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_max_fp16 + i)));
        _mm256_storeu_ps(mid_f + i, _mm256_mul_ps(_mm256_add_ps(vlo, vhi), v_half));
        _mm256_storeu_ps(rad_f + i, _mm256_mul_ps(_mm256_sub_ps(vhi, vlo), v_ahalf));
    }
    for (; i < head_dim; ++i) {
        float lo = fp16_to_fp32_scalar(k_min_fp16[i]);
        float hi = fp16_to_fp32_scalar(k_max_fp16[i]);
        mid_f[i] = 0.5f * (lo + hi);
        rad_f[i] = 0.5f * alpha * (hi - lo);
    }
    const __m256 v_sign = _mm256_set1_ps(-0.0f);
    for (int32_t q = 0; q < n_q; ++q) {
        const float* qp = q_group_fp32 + static_cast<size_t>(q) * head_dim;
        __m256 acc = _mm256_setzero_ps();
        int32_t j = 0;
        for (; j + 8 <= head_dim; j += 8) {
            __m256 vq   = _mm256_loadu_ps(qp + j);
            __m256 vabs = _mm256_andnot_ps(v_sign, vq);
            acc = _mm256_fmadd_ps(vq, _mm256_loadu_ps(mid_f + j), acc);
            acc = _mm256_fmadd_ps(vabs, _mm256_loadu_ps(rad_f + j), acc);
        }
        float res = hsum256(acc);
        for (; j < head_dim; ++j) res += qp[j] * mid_f[j] + std::fabs(qp[j]) * rad_f[j];
        out_scores[q] = res * inv_sqrt_d;
    }
}

// ---------------------------------------------------------------------------
// Exact Online-Softmax Sparse GQA Attention (FP16 & Q8_0 KV + Sparse-V Skip)
// ---------------------------------------------------------------------------
static constexpr float SPARSE_V_LOGIT_CUTOFF = -13.8f; // exp(-13.8) ≈ 1e-6 (below FP16 precision!)

static inline float avx2_dot_fp32_fp16(const float* q, const uint16_t* k16, int32_t d) {
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 vq = _mm256_loadu_ps(q + i);
        __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k16 + i)));
        acc = _mm256_fmadd_ps(vq, vk, acc);
    }
    float res = hsum256(acc);
    for (; i < d; ++i) res += q[i] * fp16_to_fp32_scalar(k16[i]);
    return res;
}

static inline void avx2_scale_and_axpy_fp16(float* o, float scale_o, const uint16_t* v16, float w, int32_t d) {
    __m256 vs = _mm256_set1_ps(scale_o);
    __m256 vw = _mm256_set1_ps(w);
    int32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 vo = _mm256_mul_ps(_mm256_loadu_ps(o + i), vs);
        __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v16 + i)));
        _mm256_storeu_ps(o + i, _mm256_fmadd_ps(vv, vw, vo));
    }
    for (; i < d; ++i) o[i] = o[i] * scale_o + fp16_to_fp32_scalar(v16[i]) * w;
}

static inline void avx2_axpy_fp16(float* o, const uint16_t* v16, float w, int32_t d) {
    __m256 vw = _mm256_set1_ps(w);
    int32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 vo = _mm256_loadu_ps(o + i);
        __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v16 + i)));
        _mm256_storeu_ps(o + i, _mm256_fmadd_ps(vv, vw, vo));
    }
    for (; i < d; ++i) o[i] += fp16_to_fp32_scalar(v16[i]) * w;
}

static inline void avx2_scale_and_axpy_q8kv(float* o, float scale_o, const BlockQ8KV* vb, float w, int32_t n_blocks) {
    const __m256 vs = _mm256_set1_ps(scale_o);
    for (int32_t b = 0; b < n_blocks; ++b) {
        const float ws = w * fp16_to_fp32_scalar(vb[b].scale_fp16);
        const __m256 vws = _mm256_set1_ps(ws);
        const int8_t* qs = vb[b].qs;
        float* ob = o + b * 32;
        for (int g = 0; g < 4; ++g) {
            __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + g * 8));
            __m256  vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            __m256  vo = _mm256_mul_ps(_mm256_loadu_ps(ob + g * 8), vs);
            _mm256_storeu_ps(ob + g * 8, _mm256_fmadd_ps(vf, vws, vo));
        }
    }
}

static inline void avx2_axpy_q8kv(float* o, const BlockQ8KV* vb, float w, int32_t n_blocks) {
    for (int32_t b = 0; b < n_blocks; ++b) {
        const float ws = w * fp16_to_fp32_scalar(vb[b].scale_fp16);
        const __m256 vws = _mm256_set1_ps(ws);
        const int8_t* qs = vb[b].qs;
        float* ob = o + b * 32;
        for (int g = 0; g < 4; ++g) {
            __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + g * 8));
            __m256  vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            __m256  vo = _mm256_loadu_ps(ob + g * 8);
            _mm256_storeu_ps(ob + g * 8, _mm256_fmadd_ps(vf, vws, vo));
        }
    }
}

void sparse_gqa_attend_q_head_avx2_ex(
    const float* q_ptr,
    int32_t local_kv_idx,
    int32_t head_group_size,
    int32_t page_tokens,
    int32_t head_dim,
    float kq_scale,
    const PageSpan* pages,
    int32_t num_pages,
    const uint16_t* batch_k16,
    const uint16_t* batch_v16,
    int32_t num_kv_heads,
    int32_t kv_head_idx,
    int32_t intra_tokens,
    float* o_ptr
) {
    const float scale_f = (kq_scale > 0.0f) ? kq_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const size_t kv_plane_elems = static_cast<size_t>(head_group_size) * page_tokens * head_dim;
    const size_t head_stride    = static_cast<size_t>(page_tokens) * head_dim;

    std::memset(o_ptr, 0, static_cast<size_t>(head_dim) * sizeof(float));
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;

    for (int32_t pi = 0; pi < num_pages; ++pi) {
        const uint16_t* base = static_cast<const uint16_t*>(pages[pi].chunk_base);
        const uint16_t* k_head = base + static_cast<size_t>(local_kv_idx) * head_stride;
        const uint16_t* v_head = base + kv_plane_elems + static_cast<size_t>(local_kv_idx) * head_stride;
        const int32_t ntok = pages[pi].valid_tokens;

        for (int32_t t = 0; t < ntok; ++t) {
            float score = avx2_dot_fp32_fp16(q_ptr, k_head + static_cast<size_t>(t) * head_dim, head_dim) * scale_f;
            if (score > m) {
                float scale = (l > 0.0f) ? std::exp(m - score) : 0.0f;
                m = score;
                l = l * scale + 1.0f;
                avx2_scale_and_axpy_fp16(o_ptr, scale, v_head + static_cast<size_t>(t) * head_dim, 1.0f, head_dim);
            } else {
                float diff = score - m;
                if (diff > SPARSE_V_LOGIT_CUTOFF) {
                    float w = std::exp(diff);
                    l += w;
                    avx2_axpy_fp16(o_ptr, v_head + static_cast<size_t>(t) * head_dim, w, head_dim);
                }
            }
        }
    }

    if (batch_k16 && batch_v16 && intra_tokens > 0) {
        const size_t tok_stride = static_cast<size_t>(num_kv_heads) * head_dim;
        const size_t head_off   = static_cast<size_t>(kv_head_idx) * head_dim;
        for (int32_t t = 0; t < intra_tokens; ++t) {
            const uint16_t* kp = batch_k16 + static_cast<size_t>(t) * tok_stride + head_off;
            const uint16_t* vp = batch_v16 + static_cast<size_t>(t) * tok_stride + head_off;
            float score = avx2_dot_fp32_fp16(q_ptr, kp, head_dim) * scale_f;
            if (score > m) {
                float scale = (l > 0.0f) ? std::exp(m - score) : 0.0f;
                m = score;
                l = l * scale + 1.0f;
                avx2_scale_and_axpy_fp16(o_ptr, scale, vp, 1.0f, head_dim);
            } else {
                float diff = score - m;
                if (diff > SPARSE_V_LOGIT_CUTOFF) {
                    float w = std::exp(diff);
                    l += w;
                    avx2_axpy_fp16(o_ptr, vp, w, head_dim);
                }
            }
        }
    }

    if (l > 0.0f) {
        float inv_l = 1.0f / l;
        __m256 vi = _mm256_set1_ps(inv_l);
        int32_t i = 0;
        for (; i + 8 <= head_dim; i += 8) {
            _mm256_storeu_ps(o_ptr + i, _mm256_mul_ps(_mm256_loadu_ps(o_ptr + i), vi));
        }
        for (; i < head_dim; ++i) o_ptr[i] *= inv_l;
    }
}

void sparse_gqa_attend_q_head_q8_avx2_ex(
    const float* q_ptr,
    int32_t local_kv_idx,
    int32_t head_group_size,
    int32_t page_tokens,
    int32_t head_dim,
    float kq_scale,
    const PageSpan* pages,
    int32_t num_pages,
    const uint16_t* batch_k16,
    const uint16_t* batch_v16,
    int32_t num_kv_heads,
    int32_t kv_head_idx,
    int32_t intra_tokens,
    float* o_ptr
) {
    const float scale_f = (kq_scale > 0.0f) ? kq_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int32_t nb = head_dim / 32;
    const size_t kv_plane_blocks = static_cast<size_t>(head_group_size) * page_tokens * nb;
    const size_t head_stride_blk = static_cast<size_t>(page_tokens) * nb;

    BlockQ8_0 q8_stack[16];
    std::vector<BlockQ8_0> q8_heap;
    BlockQ8_0* q8 = q8_stack;
    if (nb > 16) {
        q8_heap.resize(nb);
        q8 = q8_heap.data();
    }
    quantize_row_q8_0(q_ptr, q8, head_dim);

    std::memset(o_ptr, 0, static_cast<size_t>(head_dim) * sizeof(float));
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;

    for (int32_t pi = 0; pi < num_pages; ++pi) {
        const BlockQ8KV* base = static_cast<const BlockQ8KV*>(pages[pi].chunk_base);
        const BlockQ8KV* k_head = base + static_cast<size_t>(local_kv_idx) * head_stride_blk;
        const BlockQ8KV* v_head = base + kv_plane_blocks + static_cast<size_t>(local_kv_idx) * head_stride_blk;
        const int32_t ntok = pages[pi].valid_tokens;

        for (int32_t t = 0; t < ntok; ++t) {
            float score = avx2_dot_q8kv_q8(k_head + static_cast<size_t>(t) * nb, q8, nb) * scale_f;
            if (score > m) {
                float scale = (l > 0.0f) ? std::exp(m - score) : 0.0f;
                m = score;
                l = l * scale + 1.0f;
                avx2_scale_and_axpy_q8kv(o_ptr, scale, v_head + static_cast<size_t>(t) * nb, 1.0f, nb);
            } else {
                float diff = score - m;
                if (diff > SPARSE_V_LOGIT_CUTOFF) {
                    float w = std::exp(diff);
                    l += w;
                    avx2_axpy_q8kv(o_ptr, v_head + static_cast<size_t>(t) * nb, w, nb);
                }
            }
        }
    }

    if (batch_k16 && batch_v16 && intra_tokens > 0) {
        const size_t tok_stride = static_cast<size_t>(num_kv_heads) * head_dim;
        const size_t head_off   = static_cast<size_t>(kv_head_idx) * head_dim;
        for (int32_t t = 0; t < intra_tokens; ++t) {
            const uint16_t* kp = batch_k16 + static_cast<size_t>(t) * tok_stride + head_off;
            const uint16_t* vp = batch_v16 + static_cast<size_t>(t) * tok_stride + head_off;
            float score = avx2_dot_fp32_fp16(q_ptr, kp, head_dim) * scale_f;
            if (score > m) {
                float scale = (l > 0.0f) ? std::exp(m - score) : 0.0f;
                m = score;
                l = l * scale + 1.0f;
                avx2_scale_and_axpy_fp16(o_ptr, scale, vp, 1.0f, head_dim);
            } else {
                float diff = score - m;
                if (diff > SPARSE_V_LOGIT_CUTOFF) {
                    float w = std::exp(diff);
                    l += w;
                    avx2_axpy_fp16(o_ptr, vp, w, head_dim);
                }
            }
        }
    }

    if (l > 0.0f) {
        float inv_l = 1.0f / l;
        __m256 vi = _mm256_set1_ps(inv_l);
        int32_t i = 0;
        for (; i + 8 <= head_dim; i += 8) {
            _mm256_storeu_ps(o_ptr + i, _mm256_mul_ps(_mm256_loadu_ps(o_ptr + i), vi));
        }
        for (; i < head_dim; ++i) o_ptr[i] *= inv_l;
    }
}

void sparse_gqa_attend_q_head_avx2(
    const float* q_ptr,
    int32_t local_kv_idx,
    int32_t head_group_size,
    int32_t page_tokens,
    int32_t head_dim,
    const PageSpan* pages,
    int32_t num_pages,
    float* o_ptr
) {
    sparse_gqa_attend_q_head_avx2_ex(
        q_ptr, local_kv_idx, head_group_size, page_tokens, head_dim,
        0.0f, pages, num_pages,
        nullptr, nullptr, 0, 0, 0, o_ptr
    );
}

// ---------------------------------------------------------------------------
// v2.1 GQA + Token-Tiled Multi-Query AVX2 Attention (FP16 / Q8_0 / K8V4)
// ---------------------------------------------------------------------------
static inline void avx2_scale_and_axpy_fp32(float* o, float scale_o, const float* vf, float w, int32_t d) {
    const __m256 vs = _mm256_set1_ps(scale_o);
    const __m256 vw = _mm256_set1_ps(w);
    int32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 vo = _mm256_mul_ps(_mm256_loadu_ps(o + i), vs);
        _mm256_storeu_ps(o + i, _mm256_fmadd_ps(_mm256_loadu_ps(vf + i), vw, vo));
    }
    for (; i < d; ++i) o[i] = o[i] * scale_o + vf[i] * w;
}

static inline void avx2_axpy_fp32(float* o, const float* vf, float w, int32_t d) {
    const __m256 vw = _mm256_set1_ps(w);
    int32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 vo = _mm256_loadu_ps(o + i);
        _mm256_storeu_ps(o + i, _mm256_fmadd_ps(_mm256_loadu_ps(vf + i), vw, vo));
    }
    for (; i < d; ++i) o[i] += vf[i] * w;
}

static inline void avx2_dequant_q8kv_fp32(const BlockQ8KV* vb, float* dst, int32_t nb) {
    for (int32_t b = 0; b < nb; ++b) {
        const __m256 vsc = _mm256_set1_ps(fp16_to_fp32_scalar(vb[b].scale_fp16));
        const int8_t* qs = vb[b].qs;
        float* out = dst + b * 32;
        for (int g = 0; g < 4; ++g) {
            __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + g * 8));
            _mm256_storeu_ps(out + g * 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), vsc));
        }
    }
}

static inline void avx2_dequant_q4kv_fp32(const BlockQ4KV* vb, float* dst, int32_t nb) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8   = _mm_set1_epi8(8);
    for (int32_t b = 0; b < nb; ++b) {
        const __m256 vsc = _mm256_set1_ps(fp16_to_fp32_scalar(vb[b].scale_fp16));
        __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vb[b].qs));
        __m128i lo = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), bias8);
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), bias8);
        float* out = dst + b * 32;
        _mm256_storeu_ps(out +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vsc));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vsc));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vsc));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vsc));
    }
}

void sparse_gqa_attend_group_avx2(
    const float* const* q_ptrs,
    float* const*       o_ptrs,
    const int32_t*      intra_toks,
    int32_t             n_q,
    int32_t             kv_quant_mode,
    int32_t             local_kv_idx,
    int32_t             head_group_size,
    int32_t             page_tokens,
    int32_t             head_dim,
    float               kq_scale,
    const PageSpan*     pages,
    int32_t             num_pages,
    const uint16_t*     batch_k16,
    const uint16_t*     batch_v16,
    int32_t             num_kv_heads,
    int32_t             kv_head_idx
) {
    if (n_q <= 0) return;
    constexpr int32_t MAX_GQ = 32;
    if (n_q > MAX_GQ || head_dim > 512) {
        // Safe fallback for oversized configurations
        for (int32_t q = 0; q < n_q; ++q) {
            int32_t itok = intra_toks ? intra_toks[q] : 0;
            if (kv_quant_mode == MNEME_KV_QUANT_FP16) {
                sparse_gqa_attend_q_head_avx2_ex(q_ptrs[q], local_kv_idx, head_group_size, page_tokens, head_dim,
                    kq_scale, pages, num_pages, batch_k16, batch_v16, num_kv_heads, kv_head_idx, itok, o_ptrs[q]);
            } else {
                sparse_gqa_attend_q_head_q8_avx2_ex(q_ptrs[q], local_kv_idx, head_group_size, page_tokens, head_dim,
                    kq_scale, pages, num_pages, batch_k16, batch_v16, num_kv_heads, kv_head_idx, itok, o_ptrs[q]);
            }
        }
        return;
    }

    const float   scale_f = (kq_scale > 0.0f) ? kq_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int32_t nb      = head_dim / 32;
    const bool    use_q8k = (kv_quant_mode == MNEME_KV_QUANT_Q8_0 || kv_quant_mode == MNEME_KV_QUANT_K8V4);
    const bool    use_q4v = (kv_quant_mode == MNEME_KV_QUANT_K8V4);

    float m[MAX_GQ];
    float l[MAX_GQ];
    BlockQ8_0 q8_all[MAX_GQ * 16]; // up to 32 queries * 16 blocks (head_dim <= 512)
    for (int32_t q = 0; q < n_q; ++q) {
        std::memset(o_ptrs[q], 0, static_cast<size_t>(head_dim) * sizeof(float));
        m[q] = -std::numeric_limits<float>::infinity();
        l[q] = 0.0f;
        if (use_q8k) {
            BlockQ8_0* qb = q8_all + static_cast<size_t>(q) * nb;
            quantize_row_q8_0(q_ptrs[q], qb, head_dim);
            for (int32_t b = 0; b < nb; ++b) qb[b].scale *= scale_f;
        }
    }

    float   kf[512];
    float   vf[512];
    float   scores[MAX_GQ];
    int32_t act_q[MAX_GQ];
    float   act_so[MAX_GQ];
    float   act_w[MAX_GQ];
    uint8_t act_rescale[MAX_GQ];

    auto apply_group_step = [&](auto&& dequant_v_fn) {
        int32_t n_act = 0;
        for (int32_t q = 0; q < n_q; ++q) {
            float sc = scores[q];
            if (sc > m[q]) {
                float scale = (l[q] > 0.0f) ? std::exp(m[q] - sc) : 0.0f;
                m[q] = sc;
                l[q] = l[q] * scale + 1.0f;
                act_q[n_act]       = q;
                act_so[n_act]      = scale;
                act_w[n_act]       = 1.0f;
                act_rescale[n_act] = 1;
                n_act++;
            } else {
                float diff = sc - m[q];
                if (diff > SPARSE_V_LOGIT_CUTOFF) {
                    float w = std::exp(diff);
                    l[q] += w;
                    act_q[n_act]       = q;
                    act_so[n_act]      = 1.0f;
                    act_w[n_act]       = w;
                    act_rescale[n_act] = 0;
                    n_act++;
                }
            }
        }
        if (n_act > 0) {
            dequant_v_fn();
            for (int32_t a = 0; a < n_act; ++a) {
                int32_t q = act_q[a];
                if (act_rescale[a]) {
                    avx2_scale_and_axpy_fp32(o_ptrs[q], act_so[a], vf, act_w[a], head_dim);
                } else {
                    avx2_axpy_fp32(o_ptrs[q], vf, act_w[a], head_dim);
                }
            }
        }
    };

    // ---- 1. Prior paged KV (all n_q queries attend to the exact same causal pages) ----
    if (!use_q8k) {
        const size_t kv_plane_elems = static_cast<size_t>(head_group_size) * page_tokens * head_dim;
        const size_t head_stride    = static_cast<size_t>(page_tokens) * head_dim;
        for (int32_t pi = 0; pi < num_pages; ++pi) {
            const uint16_t* base   = static_cast<const uint16_t*>(pages[pi].chunk_base);
            const uint16_t* k_head = base + static_cast<size_t>(local_kv_idx) * head_stride;
            const uint16_t* v_head = base + kv_plane_elems + static_cast<size_t>(local_kv_idx) * head_stride;
            const int32_t   ntok   = pages[pi].valid_tokens;
            for (int32_t t = 0; t < ntok; ++t) {
                fp16_to_fp32_vec(k_head + static_cast<size_t>(t) * head_dim, kf, head_dim);
                for (int32_t q = 0; q < n_q; ++q) {
                    scores[q] = avx2_dot_fp32(q_ptrs[q], kf, head_dim) * scale_f;
                }
                const uint16_t* v_tok = v_head + static_cast<size_t>(t) * head_dim;
                apply_group_step([&]() { fp16_to_fp32_vec(v_tok, vf, head_dim); });
            }
        }
    } else {
        const __m256i ones16 = _mm256_set1_epi16(1);
        const size_t k_head_stride_blk = static_cast<size_t>(page_tokens) * nb;
        const size_t k_plane_bytes     = static_cast<size_t>(head_group_size) * k_head_stride_blk * sizeof(BlockQ8KV);
        const size_t v_head_stride_blk = static_cast<size_t>(page_tokens) * nb;
        __m256i k32_arr[16];
        __m256i kabs_arr[16];
        float   ks_arr[16];

        for (int32_t pi = 0; pi < num_pages; ++pi) {
            const uint8_t*   raw    = static_cast<const uint8_t*>(pages[pi].chunk_base);
            const BlockQ8KV* k_head = reinterpret_cast<const BlockQ8KV*>(raw) + static_cast<size_t>(local_kv_idx) * k_head_stride_blk;
            const uint8_t*   v_base = raw + k_plane_bytes;
            const int32_t    ntok   = pages[pi].valid_tokens;

            for (int32_t t = 0; t < ntok; ++t) {
                const BlockQ8KV* k_tok = k_head + static_cast<size_t>(t) * nb;
                for (int32_t b = 0; b < nb; ++b) {
                    __m256i k32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_tok[b].qs));
                    k32_arr[b]  = k32;
                    kabs_arr[b] = _mm256_sign_epi8(k32, k32);
                    ks_arr[b]   = fp16_to_fp32_scalar(k_tok[b].scale_fp16);
                }
                for (int32_t q = 0; q < n_q; ++q) {
                    const BlockQ8_0* qb = q8_all + static_cast<size_t>(q) * nb;
                    __m256 acc = _mm256_setzero_ps();
                    for (int32_t b = 0; b < nb; ++b) {
                        __m256i q32    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[b].qs));
                        __m256i q_sgn  = _mm256_sign_epi8(q32, k32_arr[b]);
                        __m256i prod16 = _mm256_maddubs_epi16(kabs_arr[b], q_sgn);
                        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
                        __m256  sc     = _mm256_set1_ps(ks_arr[b] * qb[b].scale);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), sc, acc);
                    }
                    scores[q] = hsum256(acc);
                }
                if (!use_q4v) {
                    const BlockQ8KV* v_tok = reinterpret_cast<const BlockQ8KV*>(v_base) +
                                             static_cast<size_t>(local_kv_idx) * v_head_stride_blk + static_cast<size_t>(t) * nb;
                    apply_group_step([&]() { avx2_dequant_q8kv_fp32(v_tok, vf, nb); });
                } else {
                    const BlockQ4KV* v_tok = reinterpret_cast<const BlockQ4KV*>(v_base) +
                                             static_cast<size_t>(local_kv_idx) * v_head_stride_blk + static_cast<size_t>(t) * nb;
                    apply_group_step([&]() { avx2_dequant_q4kv_fp32(v_tok, vf, nb); });
                }
            }
        }
    }

    // ---- 2. Intra-batch causal tokens (shared prefix tiled + small causal triangle) ----
    if (batch_k16 && batch_v16 && intra_toks) {
        int32_t min_intra = intra_toks[0];
        int32_t max_intra = intra_toks[0];
        for (int32_t q = 1; q < n_q; ++q) {
            if (intra_toks[q] < min_intra) min_intra = intra_toks[q];
            if (intra_toks[q] > max_intra) max_intra = intra_toks[q];
        }
        const size_t tok_stride = static_cast<size_t>(num_kv_heads) * head_dim;
        const size_t head_off   = static_cast<size_t>(kv_head_idx) * head_dim;

        // Shared intra-batch tokens [0 .. min_intra - 1]
        for (int32_t t = 0; t < min_intra; ++t) {
            const uint16_t* kp = batch_k16 + static_cast<size_t>(t) * tok_stride + head_off;
            const uint16_t* vp = batch_v16 + static_cast<size_t>(t) * tok_stride + head_off;
            fp16_to_fp32_vec(kp, kf, head_dim);
            for (int32_t q = 0; q < n_q; ++q) {
                scores[q] = avx2_dot_fp32(q_ptrs[q], kf, head_dim) * scale_f;
            }
            apply_group_step([&]() { fp16_to_fp32_vec(vp, vf, head_dim); });
        }

        // Remaining causal triangle [min_intra .. max_intra - 1]
        for (int32_t t = min_intra; t < max_intra; ++t) {
            const uint16_t* kp = batch_k16 + static_cast<size_t>(t) * tok_stride + head_off;
            const uint16_t* vp = batch_v16 + static_cast<size_t>(t) * tok_stride + head_off;
            fp16_to_fp32_vec(kp, kf, head_dim);
            int32_t n_act = 0;
            for (int32_t q = 0; q < n_q; ++q) {
                if (t >= intra_toks[q]) continue;
                float sc = avx2_dot_fp32(q_ptrs[q], kf, head_dim) * scale_f;
                if (sc > m[q]) {
                    float scale = (l[q] > 0.0f) ? std::exp(m[q] - sc) : 0.0f;
                    m[q] = sc;
                    l[q] = l[q] * scale + 1.0f;
                    act_q[n_act] = q; act_so[n_act] = scale; act_w[n_act] = 1.0f; act_rescale[n_act] = 1;
                    n_act++;
                } else {
                    float diff = sc - m[q];
                    if (diff > SPARSE_V_LOGIT_CUTOFF) {
                        float w = std::exp(diff);
                        l[q] += w;
                        act_q[n_act] = q; act_so[n_act] = 1.0f; act_w[n_act] = w; act_rescale[n_act] = 0;
                        n_act++;
                    }
                }
            }
            if (n_act > 0) {
                fp16_to_fp32_vec(vp, vf, head_dim);
                for (int32_t a = 0; a < n_act; ++a) {
                    int32_t q = act_q[a];
                    if (act_rescale[a]) {
                        avx2_scale_and_axpy_fp32(o_ptrs[q], act_so[a], vf, act_w[a], head_dim);
                    } else {
                        avx2_axpy_fp32(o_ptrs[q], vf, act_w[a], head_dim);
                    }
                }
            }
        }
    }

    // ---- 3. Final normalization ----
    for (int32_t q = 0; q < n_q; ++q) {
        if (l[q] > 0.0f) {
            float inv_l = 1.0f / l[q];
            __m256 vi = _mm256_set1_ps(inv_l);
            float* op = o_ptrs[q];
            int32_t i = 0;
            for (; i + 8 <= head_dim; i += 8) {
                _mm256_storeu_ps(op + i, _mm256_mul_ps(_mm256_loadu_ps(op + i), vi));
            }
            for (; i < head_dim; ++i) op[i] *= inv_l;
        }
    }
}

} // namespace mneme_kv
