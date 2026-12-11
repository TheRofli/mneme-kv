#include "mnemo_kv/avx2_kernels.hpp"
#include <immintrin.h>
#ifdef _MSC_VER
  #include <intrin.h>
#endif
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

namespace mnemo_kv {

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
// AVX2 Low-Level Dot, Fast Exp & Norm Kernels (v3.0)
// ---------------------------------------------------------------------------
static inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// 4-way parallel horizontal sum: returns [sum(v0), sum(v1), sum(v2), sum(v3)] in 5 instructions!
static inline __m128 hsum256x4(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m256 t0 = _mm256_hadd_ps(v0, v1);
    __m256 t1 = _mm256_hadd_ps(v2, v3);
    __m256 s  = _mm256_hadd_ps(t0, t1);
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

// 8-wide AVX2 minimax polynomial exp(x) with Cody-Waite range reduction (max rel err < 3e-7)
static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 v_lo    = _mm256_set1_ps(-87.3f);
    const __m256 v_hi    = _mm256_set1_ps(88.3f);
    const __m256 log2e   = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi  = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo  = _mm256_set1_ps(1.428606765330187e-6f);
    const __m256 c5      = _mm256_set1_ps(0.008365969f);
    const __m256 c4      = _mm256_set1_ps(0.0416598916f);
    const __m256 c3      = _mm256_set1_ps(0.166665524f);
    const __m256 c2      = _mm256_set1_ps(0.500000000f);
    const __m256 c1      = _mm256_set1_ps(1.0f);

    x = _mm256_max_ps(_mm256_min_ps(x, v_hi), v_lo);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r         = _mm256_fnmadd_ps(fx, ln2_lo, r);

    __m256 p = _mm256_fmadd_ps(c5, r, c4);
    p        = _mm256_fmadd_ps(p, r, c3);
    p        = _mm256_fmadd_ps(p, r, c2);
    p        = _mm256_fmadd_ps(p, r, c1);
    p        = _mm256_fmadd_ps(p, r, c1);

    __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2n));
}

static inline float fast_exp_scalar(float x) {
    if (x <= -87.3f) return 0.0f;
    if (x >= 88.3f) return std::exp(88.3f);
    __m256 vx = _mm256_set1_ps(x);
    return _mm_cvtss_f32(_mm256_castps256_ps128(fast_exp_avx2(vx)));
}

static inline int ctz32(uint32_t x) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(x);
#endif
}

void quantize_row_q8_0_scaled(const float* src, BlockQ8_0* dst, int32_t cols, float scale_mul) {
    const int32_t nb = cols / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int32_t b = 0; b < nb; ++b) {
        const float* p = src + b * 32;
        __m256 vm0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + 0));
        __m256 vm1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + 8));
        __m256 vm2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + 16));
        __m256 vm3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + 24));
        __m256 vm  = _mm256_max_ps(_mm256_max_ps(vm0, vm1), _mm256_max_ps(vm2, vm3));
        __m128 m4  = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = scale * scale_mul;
        if (inv_s == 0.0f) {
            std::memset(dst[b].qs, 0, 32);
        } else {
            __m256 vi = _mm256_set1_ps(inv_s);
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p +  0), vi));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p +  8), vi));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 16), vi));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 24), vi));
            __m128i s0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i s1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i s2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            __m128i s3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs +  0), _mm_packs_epi16(s0, s1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), _mm_packs_epi16(s2, s3));
        }
    }
}

// v3.0 Offset-Binary 7-bit Query Quantization ([-64..+64]) + exact bias term `128 * sum(q) * scale`:
// Allows `vpmaddubsw(k_i8 ^ 0x80, q_i7)` with ZERO `_mm256_sign_epi8`, ZERO int16 overflow (255*64*2=32640 < 32767),
// and HALF the live YMM registers (eliminating register spills on x86-64 AVX2)!
void quantize_row_q7_bias_scaled(const float* src, BlockQ8_0* dst, float* bias_out, int32_t cols, float scale_mul) {
    const int32_t nb = cols / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_p64     = _mm256_set1_ps(64.0f);
    const __m256 v_n64     = _mm256_set1_ps(-64.0f);
    for (int32_t b = 0; b < nb; ++b) {
        const float* p = src + b * 32;
        __m256 x0 = _mm256_loadu_ps(p +  0);
        __m256 x1 = _mm256_loadu_ps(p +  8);
        __m256 x2 = _mm256_loadu_ps(p + 16);
        __m256 x3 = _mm256_loadu_ps(p + 24);
        __m256 vm = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1)),
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3))
        );
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax  = _mm_cvtss_f32(m4);
        float scale = (amax > 1e-12f) ? (amax / 64.0f) : 0.0f;
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = scale * scale_mul;
        if (inv_s == 0.0f) {
            std::memset(dst[b].qs, 0, 32);
            bias_out[b] = 0.0f;
        } else {
            __m256 vi  = _mm256_set1_ps(inv_s);
            __m256i i0 = _mm256_cvtps_epi32(_mm256_max_ps(v_n64, _mm256_min_ps(v_p64, _mm256_mul_ps(x0, vi))));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_max_ps(v_n64, _mm256_min_ps(v_p64, _mm256_mul_ps(x1, vi))));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_max_ps(v_n64, _mm256_min_ps(v_p64, _mm256_mul_ps(x2, vi))));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_max_ps(v_n64, _mm256_min_ps(v_p64, _mm256_mul_ps(x3, vi))));

            __m256i sum8 = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
            __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
            sum4 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, _MM_SHUFFLE(1, 0, 3, 2)));
            sum4 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, _MM_SHUFFLE(2, 3, 0, 1)));
            bias_out[b] = 128.0f * static_cast<float>(_mm_cvtsi128_si32(sum4)) * dst[b].scale;

            __m128i s0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i s1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i s2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            __m128i s3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs +  0), _mm_packs_epi16(s0, s1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), _mm_packs_epi16(s2, s3));
        }
    }
}

void quantize_row_q8_0_abs_scaled(const float* src, BlockQ8_0* dst, int32_t cols, float scale_mul) {
    const int32_t nb = cols / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int32_t b = 0; b < nb; ++b) {
        const float* p = src + b * 32;
        __m256 a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p +  0));
        __m256 a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p +  8));
        __m256 a2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + 16));
        __m256 a3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + 24));
        __m256 vm = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = scale * scale_mul;
        if (inv_s == 0.0f) {
            std::memset(dst[b].qs, 0, 32);
        } else {
            __m256 vi = _mm256_set1_ps(inv_s);
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(a0, vi));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(a1, vi));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(a2, vi));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(a3, vi));
            __m128i s0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i s1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i s2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            __m128i s3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs +  0), _mm_packs_epi16(s0, s1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), _mm_packs_epi16(s2, s3));
        }
    }
}

void quantize_mid_rad_fp16_to_q8kv(
    const uint16_t* k_min_fp16,
    const uint16_t* k_max_fp16,
    BlockQ8KV* dst_mid,
    BlockQ8KV* dst_rad,
    int32_t head_dim
) {
    const int32_t nb = head_dim / 32;
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);

    for (int32_t b = 0; b < nb; ++b) {
        const uint16_t* lo_p = k_min_fp16 + b * 32;
        const uint16_t* hi_p = k_max_fp16 + b * 32;
        __m256 mid[4], rad[4];
        __m256 vmax_m = v_zero;
        __m256 vmax_r = v_zero;
        for (int g = 0; g < 4; ++g) {
            __m256 vlo = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lo_p + g * 8)));
            __m256 vhi = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hi_p + g * 8)));
            mid[g] = _mm256_mul_ps(_mm256_add_ps(vlo, vhi), v_half);
            rad[g] = _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_sub_ps(vhi, vlo), v_half));
            vmax_m = _mm256_max_ps(vmax_m, _mm256_andnot_ps(sign_mask, mid[g]));
            vmax_r = _mm256_max_ps(vmax_r, rad[g]);
        }
        auto hmax = [](__m256 v) {
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            return _mm_cvtss_f32(m4);
        };
        float am = hmax(vmax_m);
        float sm = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
        uint16_t sm16 = fp32_to_fp16_scalar(sm);
        float sm_eff = fp16_to_fp32_scalar(sm16);
        float inv_sm = (sm_eff > 0.0f) ? (1.0f / sm_eff) : 0.0f;
        dst_mid[b].scale_fp16 = sm16;
        if (inv_sm == 0.0f) {
            std::memset(dst_mid[b].qs, 0, 32);
        } else {
            __m256 vi = _mm256_set1_ps(inv_sm);
            __m256 v127 = _mm256_set1_ps(127.0f);
            __m256 vn127 = _mm256_set1_ps(-127.0f);
            __m128i s[4];
            for (int g = 0; g < 4; ++g) {
                __m256 clamped = _mm256_max_ps(vn127, _mm256_min_ps(v127, _mm256_mul_ps(mid[g], vi)));
                __m256i iv = _mm256_cvtps_epi32(clamped);
                s[g] = _mm_packs_epi32(_mm256_castsi256_si128(iv), _mm256_extracti128_si256(iv, 1));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_mid[b].qs +  0), _mm_packs_epi16(s[0], s[1]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_mid[b].qs + 16), _mm_packs_epi16(s[2], s[3]));
        }

        float ar = hmax(vmax_r);
        float sr = (ar > 1e-12f) ? (ar / 127.0f) : 0.0f;
        uint16_t sr16 = fp32_to_fp16_scalar(sr);
        float sr_eff = fp16_to_fp32_scalar(sr16);
        float inv_sr = (sr_eff > 0.0f) ? (1.0f / sr_eff) : 0.0f;
        dst_rad[b].scale_fp16 = sr16;
        if (inv_sr == 0.0f) {
            std::memset(dst_rad[b].qs, 0, 32);
        } else {
            __m256 vi = _mm256_set1_ps(inv_sr);
            __m256 v127 = _mm256_set1_ps(127.0f);
            __m128i s[4];
            for (int g = 0; g < 4; ++g) {
                __m256 clamped = _mm256_max_ps(v_zero, _mm256_min_ps(v127, _mm256_mul_ps(rad[g], vi)));
                __m256i iv = _mm256_cvtps_epi32(clamped);
                s[g] = _mm_packs_epi32(_mm256_castsi256_si128(iv), _mm256_extracti128_si256(iv, 1));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rad[b].qs +  0), _mm_packs_epi16(s[0], s[1]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rad[b].qs + 16), _mm_packs_epi16(s[2], s[3]));
        }
    }
}

void quest_score_q8_pages_avx2(
    const BlockQ8_0* q_q7,
    const float*     q_bias,
    const BlockQ8_0* qabs_q8,
    int32_t n_q,
    int32_t nb,
    const BlockQ8KV* k_mid_q8,
    const BlockQ8KV* k_rad_q8,
    int32_t num_pages,
    float* logits_out,
    float* max_out
) {
    for (int32_t q = 0; q < n_q; ++q) {
        max_out[q] = -std::numeric_limits<float>::infinity();
    }
    if (n_q <= 0 || num_pages <= 0 || nb <= 0) return;

    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i v_x80  = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i um_arr[16], kr_arr[16];
    float   ms_arr[16], rs_arr[16];

    for (int32_t p = 0; p < num_pages; ++p) {
        const BlockQ8KV* mp = k_mid_q8 + static_cast<size_t>(p) * nb;
        const BlockQ8KV* rp = k_rad_q8 + static_cast<size_t>(p) * nb;
        if (p + 2 < num_pages) {
            _mm_prefetch(reinterpret_cast<const char*>(mp + 2 * nb), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rp + 2 * nb), _MM_HINT_T0);
        }
        for (int32_t b = 0; b < nb; ++b) {
            um_arr[b] = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mp[b].qs)), v_x80);
            ms_arr[b] = fp16_to_fp32_scalar(mp[b].scale_fp16);
            kr_arr[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs));
            rs_arr[b] = fp16_to_fp32_scalar(rp[b].scale_fp16);
        }

        int32_t q = 0;
        for (; q + 4 <= n_q; q += 4) {
            const BlockQ8_0* q0 = q_q7    + static_cast<size_t>(q + 0) * nb;
            const BlockQ8_0* q1 = q_q7    + static_cast<size_t>(q + 1) * nb;
            const BlockQ8_0* q2 = q_q7    + static_cast<size_t>(q + 2) * nb;
            const BlockQ8_0* q3 = q_q7    + static_cast<size_t>(q + 3) * nb;
            const float*     b0 = q_bias  + static_cast<size_t>(q + 0) * nb;
            const float*     b1 = q_bias  + static_cast<size_t>(q + 1) * nb;
            const float*     b2 = q_bias  + static_cast<size_t>(q + 2) * nb;
            const float*     b3 = q_bias  + static_cast<size_t>(q + 3) * nb;
            const BlockQ8_0* a0 = qabs_q8 + static_cast<size_t>(q + 0) * nb;
            const BlockQ8_0* a1 = qabs_q8 + static_cast<size_t>(q + 1) * nb;
            const BlockQ8_0* a2 = qabs_q8 + static_cast<size_t>(q + 2) * nb;
            const BlockQ8_0* a3 = qabs_q8 + static_cast<size_t>(q + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            float  sub0 = 0.0f, sub1 = 0.0f, sub2 = 0.0f, sub3 = 0.0f;

            for (int32_t b = 0; b < nb; ++b) {
                const __m256i um = um_arr[b];
                const __m256i kr = kr_arr[b];
                const float   ms = ms_arr[b];
                const float   rs = rs_arr[b];

                sub0 += ms * b0[b];
                sub1 += ms * b1[b];
                sub2 += ms * b2[b];
                sub3 += ms * b3[b];

                // Q0 (ZERO vpsignb!)
                {
                    __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0[b].qs))), ones16);
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms * q0[b].scale), acc0);
                    __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[b].qs))), ones16);
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs * a0[b].scale), acc0);
                }
                // Q1
                {
                    __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1[b].qs))), ones16);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms * q1[b].scale), acc1);
                    __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[b].qs))), ones16);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs * a1[b].scale), acc1);
                }
                // Q2
                {
                    __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2[b].qs))), ones16);
                    acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms * q2[b].scale), acc2);
                    __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a2[b].qs))), ones16);
                    acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs * a2[b].scale), acc2);
                }
                // Q3
                {
                    __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3[b].qs))), ones16);
                    acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms * q3[b].scale), acc3);
                    __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a3[b].qs))), ones16);
                    acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs * a3[b].scale), acc3);
                }
            }

            alignas(16) float sc[4];
            __m128 vsub = _mm_set_ps(sub3, sub2, sub1, sub0);
            _mm_store_ps(sc, _mm_sub_ps(hsum256x4(acc0, acc1, acc2, acc3), vsub));
            for (int k = 0; k < 4; ++k) {
                float u = sc[k];
                logits_out[static_cast<size_t>(q + k) * num_pages + p] = u;
                if (u > max_out[q + k]) max_out[q + k] = u;
            }
        }
        for (; q < n_q; ++q) {
            const BlockQ8_0* qb = q_q7    + static_cast<size_t>(q) * nb;
            const float*     bb = q_bias  + static_cast<size_t>(q) * nb;
            const BlockQ8_0* ab = qabs_q8 + static_cast<size_t>(q) * nb;
            __m256 acc = _mm256_setzero_ps();
            float sub  = 0.0f;
            for (int32_t b = 0; b < nb; ++b) {
                sub += ms_arr[b] * bb[b];
                __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um_arr[b], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[b].qs))), ones16);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms_arr[b] * qb[b].scale), acc);
                __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr_arr[b], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[b].qs))), ones16);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs_arr[b] * ab[b].scale), acc);
            }
            float u = hsum256(acc) - sub;
            logits_out[static_cast<size_t>(q) * num_pages + p] = u;
            if (u > max_out[q]) max_out[q] = u;
        }
    }
}

void quest_score_q8_page_list_avx2(
    const BlockQ8_0* q_q7,
    const float*     q_bias,
    const BlockQ8_0* qabs_q8,
    int32_t n_q,
    int32_t nb,
    const BlockQ8KV* k_mid_q8,
    const BlockQ8KV* k_rad_q8,
    const int32_t*   cand_pages,
    int32_t          num_cands,
    float* logits_out,
    float* max_out
) {
    for (int32_t q = 0; q < n_q; ++q) {
        max_out[q] = -std::numeric_limits<float>::infinity();
    }
    if (n_q <= 0 || num_cands <= 0 || nb <= 0 || !cand_pages) return;

    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i v_x80  = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i um_arr[16], kr_arr[16];
    float   ms_arr[16], rs_arr[16];

    for (int32_t ci = 0; ci < num_cands; ++ci) {
        const int32_t p = cand_pages[ci];
        const BlockQ8KV* mp = k_mid_q8 + static_cast<size_t>(p) * nb;
        const BlockQ8KV* rp = k_rad_q8 + static_cast<size_t>(p) * nb;
        if (ci + 2 < num_cands) {
            const int32_t pn = cand_pages[ci + 2];
            _mm_prefetch(reinterpret_cast<const char*>(k_mid_q8 + static_cast<size_t>(pn) * nb), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(k_rad_q8 + static_cast<size_t>(pn) * nb), _MM_HINT_T0);
        }
        for (int32_t b = 0; b < nb; ++b) {
            um_arr[b] = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mp[b].qs)), v_x80);
            ms_arr[b] = fp16_to_fp32_scalar(mp[b].scale_fp16);
            kr_arr[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[b].qs));
            rs_arr[b] = fp16_to_fp32_scalar(rp[b].scale_fp16);
        }

        int32_t q = 0;
        for (; q + 4 <= n_q; q += 4) {
            const BlockQ8_0* q0 = q_q7    + static_cast<size_t>(q + 0) * nb;
            const BlockQ8_0* q1 = q_q7    + static_cast<size_t>(q + 1) * nb;
            const BlockQ8_0* q2 = q_q7    + static_cast<size_t>(q + 2) * nb;
            const BlockQ8_0* q3 = q_q7    + static_cast<size_t>(q + 3) * nb;
            const float*     b0 = q_bias  + static_cast<size_t>(q + 0) * nb;
            const float*     b1 = q_bias  + static_cast<size_t>(q + 1) * nb;
            const float*     b2 = q_bias  + static_cast<size_t>(q + 2) * nb;
            const float*     b3 = q_bias  + static_cast<size_t>(q + 3) * nb;
            const BlockQ8_0* a0 = qabs_q8 + static_cast<size_t>(q + 0) * nb;
            const BlockQ8_0* a1 = qabs_q8 + static_cast<size_t>(q + 1) * nb;
            const BlockQ8_0* a2 = qabs_q8 + static_cast<size_t>(q + 2) * nb;
            const BlockQ8_0* a3 = qabs_q8 + static_cast<size_t>(q + 3) * nb;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            float  sub0 = 0.0f, sub1 = 0.0f, sub2 = 0.0f, sub3 = 0.0f;

            for (int32_t b = 0; b < nb; ++b) {
                const __m256i um = um_arr[b];
                const __m256i kr = kr_arr[b];
                const float   ms = ms_arr[b];
                const float   rs = rs_arr[b];

                sub0 += ms * b0[b];
                sub1 += ms * b1[b];
                sub2 += ms * b2[b];
                sub3 += ms * b3[b];

                {
                    __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0[b].qs))), ones16);
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms * q0[b].scale), acc0);
                    __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[b].qs))), ones16);
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs * a0[b].scale), acc0);
                }
                {
                    __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1[b].qs))), ones16);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms * q1[b].scale), acc1);
                    __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[b].qs))), ones16);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs * a1[b].scale), acc1);
                }
                {
                    __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2[b].qs))), ones16);
                    acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms * q2[b].scale), acc2);
                    __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a2[b].qs))), ones16);
                    acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs * a2[b].scale), acc2);
                }
                {
                    __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3[b].qs))), ones16);
                    acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms * q3[b].scale), acc3);
                    __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a3[b].qs))), ones16);
                    acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs * a3[b].scale), acc3);
                }
            }

            alignas(16) float sc[4];
            __m128 vsub = _mm_set_ps(sub3, sub2, sub1, sub0);
            _mm_store_ps(sc, _mm_sub_ps(hsum256x4(acc0, acc1, acc2, acc3), vsub));
            for (int k = 0; k < 4; ++k) {
                float u = sc[k];
                logits_out[static_cast<size_t>(q + k) * num_cands + ci] = u;
                if (u > max_out[q + k]) max_out[q + k] = u;
            }
        }
        for (; q < n_q; ++q) {
            const BlockQ8_0* qb = q_q7    + static_cast<size_t>(q) * nb;
            const float*     bb = q_bias  + static_cast<size_t>(q) * nb;
            const BlockQ8_0* ab = qabs_q8 + static_cast<size_t>(q) * nb;
            __m256 acc = _mm256_setzero_ps();
            float sub  = 0.0f;
            for (int32_t b = 0; b < nb; ++b) {
                sub += ms_arr[b] * bb[b];
                __m256i pm = _mm256_madd_epi16(_mm256_maddubs_epi16(um_arr[b], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[b].qs))), ones16);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(ms_arr[b] * qb[b].scale), acc);
                __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(kr_arr[b], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[b].qs))), ones16);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), _mm256_set1_ps(rs_arr[b] * ab[b].scale), acc);
            }
            float u = hsum256(acc) - sub;
            logits_out[static_cast<size_t>(q) * num_cands + ci] = u;
            if (u > max_out[q]) max_out[q] = u;
        }
    }
}

void query_cosine_stats_avx2(
    const float* q_cur,
    const float* q_prev,
    int32_t num_q_heads,
    int32_t head_dim,
    float* out_mean_cos,
    float* out_min_cos
) {
    if (!q_cur || !q_prev || num_q_heads <= 0 || head_dim <= 0) {
        if (out_mean_cos) *out_mean_cos = 0.0f;
        if (out_min_cos)  *out_min_cos  = 0.0f;
        return;
    }
    float cos_sum = 0.0f;
    float cos_min = 1.0f;
    for (int32_t h = 0; h < num_q_heads; ++h) {
        const float* a = q_cur  + static_cast<size_t>(h) * head_dim;
        const float* b = q_prev + static_cast<size_t>(h) * head_dim;
        __m256 v_dot = _mm256_setzero_ps();
        __m256 v_na  = _mm256_setzero_ps();
        __m256 v_nb  = _mm256_setzero_ps();
        int32_t i = 0;
        for (; i + 8 <= head_dim; i += 8) {
            __m256 va = _mm256_loadu_ps(a + i);
            __m256 vb = _mm256_loadu_ps(b + i);
            v_dot = _mm256_fmadd_ps(va, vb, v_dot);
            v_na  = _mm256_fmadd_ps(va, va, v_na);
            v_nb  = _mm256_fmadd_ps(vb, vb, v_nb);
        }
        float dot = hsum256(v_dot);
        float na  = hsum256(v_na);
        float nb  = hsum256(v_nb);
        for (; i < head_dim; ++i) {
            dot += a[i] * b[i];
            na  += a[i] * a[i];
            nb  += b[i] * b[i];
        }
        float denom = std::sqrt(na * nb);
        float c = (denom > 1e-12f) ? (dot / denom) : 0.0f;
        cos_sum += c;
        if (c < cos_min) cos_min = c;
    }
    if (out_mean_cos) *out_mean_cos = cos_sum / static_cast<float>(num_q_heads);
    if (out_min_cos)  *out_min_cos  = cos_min;
}

float query_cosine_similarity_avx2(
    const float* q_cur,
    const float* q_prev,
    int32_t num_q_heads,
    int32_t head_dim
) {
    float mean_c = 0.0f;
    query_cosine_stats_avx2(q_cur, q_prev, num_q_heads, head_dim, &mean_c, nullptr);
    return mean_c;
}

void quest_softmax_accum_avx2(
    const float* logits,
    const float* max_ls,
    int32_t n_q,
    int32_t num_pages,
    float* dst_scores
) {
    const __m256 v_cut = _mm256_set1_ps(-20.0f);
    // Small stack buffer for typical <= 4096 pages (128K ctx), heap fallback for > 128K
    alignas(32) float exp_stack[4096];
    std::vector<float> exp_heap;
    float* exp_buf = exp_stack;
    if (num_pages > 4096) {
        exp_heap.resize(static_cast<size_t>(num_pages));
        exp_buf = exp_heap.data();
    }

    for (int32_t q = 0; q < n_q; ++q) {
        const float* row = logits + static_cast<size_t>(q) * num_pages;
        const float ml   = max_ls[q];
        const __m256 v_ml = _mm256_set1_ps(ml);
        __m256 v_sum = _mm256_setzero_ps();

        int32_t p = 0;
        for (; p + 8 <= num_pages; p += 8) {
            __m256 vd = _mm256_sub_ps(_mm256_loadu_ps(row + p), v_ml);
            __m256 vm = _mm256_cmp_ps(vd, v_cut, _CMP_GT_OQ);
            __m256 ve = _mm256_and_ps(fast_exp_avx2(vd), vm);
            _mm256_storeu_ps(exp_buf + p, ve);
            v_sum = _mm256_add_ps(v_sum, ve);
        }
        float sum_e = hsum256(v_sum);
        for (; p < num_pages; ++p) {
            float diff = row[p] - ml;
            float ev = (diff > -20.0f) ? fast_exp_scalar(diff) : 0.0f;
            exp_buf[p] = ev;
            sum_e += ev;
        }
        if (sum_e <= 0.0f) continue;
        const float inv_s = 1.0f / sum_e;
        const __m256 v_inv = _mm256_set1_ps(inv_s);
        int32_t j = 0;
        for (; j + 8 <= num_pages; j += 8) {
            __m256 cur = _mm256_loadu_ps(dst_scores + j);
            __m256 ev  = _mm256_loadu_ps(exp_buf + j);
            _mm256_storeu_ps(dst_scores + j, _mm256_fmadd_ps(ev, v_inv, cur));
        }
        for (; j < num_pages; ++j) {
            dst_scores[j] += exp_buf[j] * inv_s;
        }
    }
}

void quest_softmax_probs_accum_avx2(
    float* logits_io,
    const float* max_ls,
    int32_t n_q,
    int32_t num_pages,
    float* dst_scores,
    int32_t* out_top1_idx,
    float*   out_top1_prob,
    int32_t* out_top2_idx,
    float*   out_top2_prob
) {
    const __m256 v_cut = _mm256_set1_ps(-20.0f);
    for (int32_t q = 0; q < n_q; ++q) {
        float* row = logits_io + static_cast<size_t>(q) * num_pages;
        const float ml   = max_ls[q];
        const __m256 v_ml = _mm256_set1_ps(ml);
        __m256 v_sum = _mm256_setzero_ps();

        // Pass 1: exp(logit - max_l) in-place into row[] + track top-2 raw exp peaks
        int32_t p = 0;
        for (; p + 8 <= num_pages; p += 8) {
            __m256 vd = _mm256_sub_ps(_mm256_loadu_ps(row + p), v_ml);
            __m256 vm = _mm256_cmp_ps(vd, v_cut, _CMP_GT_OQ);
            __m256 ve = _mm256_and_ps(fast_exp_avx2(vd), vm);
            _mm256_storeu_ps(row + p, ve);
            v_sum = _mm256_add_ps(v_sum, ve);
        }
        float sum_e = hsum256(v_sum);
        for (; p < num_pages; ++p) {
            float diff = row[p] - ml;
            float ev = (diff > -20.0f) ? fast_exp_scalar(diff) : 0.0f;
            row[p] = ev;
            sum_e += ev;
        }

        int32_t t1_idx = -1, t2_idx = -1;
        float   t1_val = -1.0f, t2_val = -1.0f;
        if (sum_e <= 0.0f) {
            if (out_top1_idx)  out_top1_idx[q]  = -1;
            if (out_top1_prob) out_top1_prob[q] = 0.0f;
            if (out_top2_idx)  out_top2_idx[q]  = -1;
            if (out_top2_prob) out_top2_prob[q] = 0.0f;
            continue;
        }

        // Pass 2: normalize row[j] *= inv_s IN-PLACE, accumulate into dst_scores[j], and extract top-2 anchors
        const float inv_s = 1.0f / sum_e;
        const __m256 v_inv = _mm256_set1_ps(inv_s);
        int32_t j = 0;
        for (; j + 8 <= num_pages; j += 8) {
            __m256 prob = _mm256_mul_ps(_mm256_loadu_ps(row + j), v_inv);
            _mm256_storeu_ps(row + j, prob);
            __m256 cur = _mm256_loadu_ps(dst_scores + j);
            _mm256_storeu_ps(dst_scores + j, _mm256_add_ps(cur, prob));
            // Quick SIMD gate: skip scalar top-2 check if all 8 probs <= current t2_val
            if (out_top1_idx && _mm256_movemask_ps(_mm256_cmp_ps(prob, _mm256_set1_ps(t2_val), _CMP_GT_OQ)) != 0) {
                alignas(32) float pv[8];
                _mm256_store_ps(pv, prob);
                for (int k = 0; k < 8; ++k) {
                    if (pv[k] > t1_val) {
                        t2_val = t1_val; t2_idx = t1_idx;
                        t1_val = pv[k];  t1_idx = j + k;
                    } else if (pv[k] > t2_val) {
                        t2_val = pv[k];  t2_idx = j + k;
                    }
                }
            }
        }
        for (; j < num_pages; ++j) {
            float pv = row[j] * inv_s;
            row[j] = pv;
            dst_scores[j] += pv;
            if (out_top1_idx) {
                if (pv > t1_val) {
                    t2_val = t1_val; t2_idx = t1_idx;
                    t1_val = pv;     t1_idx = j;
                } else if (pv > t2_val) {
                    t2_val = pv;     t2_idx = j;
                }
            }
        }
        if (out_top1_idx)  out_top1_idx[q]  = t1_idx;
        if (out_top1_prob) out_top1_prob[q] = (t1_idx >= 0) ? t1_val : 0.0f;
        if (out_top2_idx)  out_top2_idx[q]  = t2_idx;
        if (out_top2_prob) out_top2_prob[q] = (t2_idx >= 0) ? t2_val : 0.0f;
    }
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
    if (wq_type == MNEMO_KV_WQ_FP32) {
        const float* W = static_cast<const float*>(w_data);
        pool.parallel_for(out_dim, [&](int32_t r0, int32_t r1) {
            for (int32_t r = r0; r < r1; ++r) {
                float v = avx2_dot_fp32(W + static_cast<size_t>(r) * in_dim, x_norm, in_dim);
                out[r] = bias ? (v + bias[r]) : v;
            }
        });
    } else if (wq_type == MNEMO_KV_WQ_Q4_0) {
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
    } else if (wq_type == MNEMO_KV_WQ_Q8_0) {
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
static constexpr float SPARSE_V_LOGIT_CUTOFF = -12.5f; // exp(-12.5) ≈ 3.7e-6 (250x below FP16 precision!)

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

static inline void avx2_scale_fp32(float* o, float scale_o, int32_t d) {
    const __m256 vs = _mm256_set1_ps(scale_o);
    int32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(o + i), vs));
    }
    for (; i < d; ++i) o[i] *= scale_o;
}

static inline void avx2_axpy_2q_fp32(
    float* o0, float w0, float* o1, float w1, const float* vf, int32_t d
) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    int32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 vv = _mm256_loadu_ps(vf + i);
        _mm256_storeu_ps(o0 + i, _mm256_fmadd_ps(vv, vw0, _mm256_loadu_ps(o0 + i)));
        _mm256_storeu_ps(o1 + i, _mm256_fmadd_ps(vv, vw1, _mm256_loadu_ps(o1 + i)));
    }
    for (; i < d; ++i) {
        float v = vf[i];
        o0[i] += v * w0;
        o1[i] += v * w1;
    }
}

static inline void avx2_axpy_4q_fp32(
    float* o0, float w0, float* o1, float w1,
    float* o2, float w2, float* o3, float w3,
    const float* vf, int32_t d
) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    int32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 vv = _mm256_loadu_ps(vf + i);
        _mm256_storeu_ps(o0 + i, _mm256_fmadd_ps(vv, vw0, _mm256_loadu_ps(o0 + i)));
        _mm256_storeu_ps(o1 + i, _mm256_fmadd_ps(vv, vw1, _mm256_loadu_ps(o1 + i)));
        _mm256_storeu_ps(o2 + i, _mm256_fmadd_ps(vv, vw2, _mm256_loadu_ps(o2 + i)));
        _mm256_storeu_ps(o3 + i, _mm256_fmadd_ps(vv, vw3, _mm256_loadu_ps(o3 + i)));
    }
    for (; i < d; ++i) {
        float v = vf[i];
        o0[i] += v * w0;
        o1[i] += v * w1;
        o2[i] += v * w2;
        o3[i] += v * w3;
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
    int32_t             kv_head_idx,
    const float*        sinks_q,
    bool                prefill_tiles
) {
    if (n_q <= 0) return;
    constexpr int32_t MAX_GQ = 32;
    if (n_q > MAX_GQ || head_dim > 512) {
        for (int32_t q = 0; q < n_q; ++q) {
            int32_t itok = intra_toks ? intra_toks[q] : 0;
            if (kv_quant_mode == MNEMO_KV_QUANT_FP16) {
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
    const bool    use_q8k = (kv_quant_mode == MNEMO_KV_QUANT_Q8_0 || kv_quant_mode == MNEMO_KV_QUANT_K8V4);
    const bool    use_q4v = (kv_quant_mode == MNEMO_KV_QUANT_K8V4);

    float m[MAX_GQ];
    float l[MAX_GQ];
    BlockQ8_0 q8_all[MAX_GQ * 16];
    float     q_bias_all[MAX_GQ * 16];
    alignas(16) float qb_col4[MAX_GQ / 4][4][4];
    for (int32_t q = 0; q < n_q; ++q) {
        std::memset(o_ptrs[q], 0, static_cast<size_t>(head_dim) * sizeof(float));
        if (sinks_q != nullptr) {
            m[q] = sinks_q[q];
            l[q] = 1.0f;
        } else {
            m[q] = -std::numeric_limits<float>::infinity();
            l[q] = 0.0f;
        }
        if (use_q8k) {
            quantize_row_q7_bias_scaled(q_ptrs[q], q8_all + static_cast<size_t>(q) * nb, q_bias_all + static_cast<size_t>(q) * nb, head_dim, scale_f);
        }
    }
    if (use_q8k && nb == 4) {
        for (int32_t q = 0; q + 4 <= n_q; q += 4) {
            int32_t grp = q >> 2;
            for (int32_t b = 0; b < 4; ++b) {
                qb_col4[grp][b][0] = q_bias_all[(q + 0) * 4 + b];
                qb_col4[grp][b][1] = q_bias_all[(q + 1) * 4 + b];
                qb_col4[grp][b][2] = q_bias_all[(q + 2) * 4 + b];
                qb_col4[grp][b][3] = q_bias_all[(q + 3) * 4 + b];
            }
        }
    }

    alignas(32) float kf[512];
    alignas(32) float vf[512];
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
                float scale = (l[q] > 0.0f) ? fast_exp_scalar(m[q] - sc) : 0.0f;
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
                    float w = fast_exp_scalar(diff);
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

    // ---- 0. v3.0 Peak-First: Process intra-batch causal tokens FIRST! ----
    // Softmax is permutation-invariant; setting m[q] from current/local tokens BEFORE scanning
    // older pages unlocks 90%+ Sparse-V & whole-page V-skipping with zero approximation loss!
    if (!prefill_tiles && batch_k16 && batch_v16 && intra_toks) {
        int32_t min_intra = intra_toks[0];
        int32_t max_intra = intra_toks[0];
        for (int32_t q = 1; q < n_q; ++q) {
            if (intra_toks[q] < min_intra) min_intra = intra_toks[q];
            if (intra_toks[q] > max_intra) max_intra = intra_toks[q];
        }
        const size_t tok_stride = static_cast<size_t>(num_kv_heads) * head_dim;
        const size_t head_off   = static_cast<size_t>(kv_head_idx) * head_dim;

        for (int32_t t = 0; t < min_intra; ++t) {
            const uint16_t* kp = batch_k16 + static_cast<size_t>(t) * tok_stride + head_off;
            const uint16_t* vp = batch_v16 + static_cast<size_t>(t) * tok_stride + head_off;
            fp16_to_fp32_vec(kp, kf, head_dim);
            for (int32_t q = 0; q < n_q; ++q) {
                scores[q] = avx2_dot_fp32(q_ptrs[q], kf, head_dim) * scale_f;
            }
            apply_group_step([&]() { fp16_to_fp32_vec(vp, vf, head_dim); });
        }

        for (int32_t t = min_intra; t < max_intra; ++t) {
            const uint16_t* kp = batch_k16 + static_cast<size_t>(t) * tok_stride + head_off;
            const uint16_t* vp = batch_v16 + static_cast<size_t>(t) * tok_stride + head_off;
            fp16_to_fp32_vec(kp, kf, head_dim);
            int32_t n_act = 0;
            for (int32_t q = 0; q < n_q; ++q) {
                if (t >= intra_toks[q]) continue;
                float sc = avx2_dot_fp32(q_ptrs[q], kf, head_dim) * scale_f;
                if (sc > m[q]) {
                    float scale = (l[q] > 0.0f) ? fast_exp_scalar(m[q] - sc) : 0.0f;
                    m[q] = sc;
                    l[q] = l[q] * scale + 1.0f;
                    act_q[n_act] = q; act_so[n_act] = scale; act_w[n_act] = 1.0f; act_rescale[n_act] = 1;
                    n_act++;
                } else {
                    float diff = sc - m[q];
                    if (diff > SPARSE_V_LOGIT_CUTOFF) {
                        float w = fast_exp_scalar(diff);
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

    // v4.3 prompt tiles: the V rows of one 32-token block in fp32 (head_dim a multiple of 64, at most 256)
    const bool use_vblk = prefill_tiles && (head_dim % 64) == 0 && head_dim <= 256;
    alignas(32) static thread_local float vblk_store[32 * 256];
    float* vblk = vblk_store;
    // v4.3 prompt tiles: the K rows of a block transposed to [head_dim][32] fp32, so 2 queries x 32 keys are scored with
    // 8 YMM accumulators (no horizontal sums, FMA-bound) instead of 4 queries x 1 key per pass
    alignas(32) static thread_local float kT_store[256 * 32];
    float* kT = kT_store;
    auto kt_put_row = [&](int32_t t, const float* row) {
        for (int32_t i = 0; i < head_dim; ++i) kT[static_cast<size_t>(i) * 32 + t] = row[i];
    };
    auto kt_clear_tail = [&](int32_t blk_n) {
        if (blk_n >= 32) return;
        for (int32_t i = 0; i < head_dim; ++i) {
            for (int32_t t = blk_n; t < 32; ++t) kT[static_cast<size_t>(i) * 32 + t] = 0.0f;
        }
    };

    // ---- 1. v3.0 Page-Tiled 2-Pass Block-Max Softmax + 4-Query Register-Blocked AVX2 K-Scan ----
    alignas(32) float p_scores[MAX_GQ][32];
    alignas(32) float p_weights[MAX_GQ][32];
    float    p_max[MAX_GQ];
    uint32_t q_tok_mask[MAX_GQ];
    const __m256 v_cut = _mm256_set1_ps(SPARSE_V_LOGIT_CUTOFF);

    auto finish_page_block = [&](int32_t blk_n, auto&& dequant_v_at_t) {
        // Whole-block V-skip test
        uint32_t blk_q_mask = 0;
        for (int32_t q = 0; q < n_q; ++q) {
            if (p_max[q] > -1e29f && (l[q] == 0.0f || p_max[q] > m[q] + SPARSE_V_LOGIT_CUTOFF)) {
                blk_q_mask |= (1u << q);
            }
        }
        if (blk_q_mask == 0) return;

        // Pass 2: Single rescale per active query + 8-wide AVX2 fast_exp_avx2 + token bitmask
        const uint32_t valid_mask = (blk_n >= 32) ? 0xFFFFFFFFu : ((1u << blk_n) - 1u);
        const int32_t  pad_end    = (blk_n + 7) & ~7;
        uint32_t blk_tok_mask = 0;

        uint32_t qm = blk_q_mask;
        while (qm) {
            int q = ctz32(qm);
            qm &= (qm - 1);

            for (int32_t t = blk_n; t < pad_end; ++t) {
                p_scores[q][t] = -1e30f;
            }
            if (p_max[q] > m[q]) {
                if (l[q] > 0.0f) {
                    float so = fast_exp_scalar(m[q] - p_max[q]);
                    l[q] *= so;
                    avx2_scale_fp32(o_ptrs[q], so, head_dim);
                }
                m[q] = p_max[q];
            }

            const __m256 v_mq = _mm256_set1_ps(m[q]);
            __m256 v_lsum = _mm256_setzero_ps();
            uint32_t tmask = 0;

            for (int32_t t = 0; t < blk_n; t += 8) {
                __m256 vd  = _mm256_sub_ps(_mm256_load_ps(&p_scores[q][t]), v_mq);
                __m256 vgt = _mm256_cmp_ps(vd, v_cut, _CMP_GT_OQ);
                uint32_t m8 = static_cast<uint32_t>(_mm256_movemask_ps(vgt));
                if (m8 != 0) {
                    __m256 vw = _mm256_and_ps(fast_exp_avx2(vd), vgt);
                    _mm256_store_ps(&p_weights[q][t], vw);
                    v_lsum = _mm256_add_ps(v_lsum, vw);
                    tmask |= (m8 << t);
                }
            }
            tmask &= valid_mask;
            q_tok_mask[q] = tmask;
            blk_tok_mask |= tmask;
            l[q] += hsum256(v_lsum);
        }

        if (use_vblk) {
            // Pass 3 (v4.3 prompt tiles): every V row of the block dequantized once, then each query accumulates its
            // weighted rows in 8 YMM registers per 64 output dims: one load/store of o per block instead of per row.
            uint32_t vm = blk_tok_mask;
            while (vm) {
                int t = ctz32(vm);
                vm &= (vm - 1);
                dequant_v_at_t(t);
                std::memcpy(vblk + static_cast<size_t>(t) * head_dim, vf, static_cast<size_t>(head_dim) * sizeof(float));
            }
            uint32_t qm3 = blk_q_mask;
            while (qm3) {
                int q = ctz32(qm3);
                qm3 &= (qm3 - 1);
                const uint32_t qt = q_tok_mask[q];
                if (qt == 0) continue;
                float*       o = o_ptrs[q];
                const float* w = p_weights[q];
                for (int32_t h = 0; h < head_dim; h += 64) {
                    __m256 a0 = _mm256_loadu_ps(o + h +  0), a1 = _mm256_loadu_ps(o + h +  8);
                    __m256 a2 = _mm256_loadu_ps(o + h + 16), a3 = _mm256_loadu_ps(o + h + 24);
                    __m256 a4 = _mm256_loadu_ps(o + h + 32), a5 = _mm256_loadu_ps(o + h + 40);
                    __m256 a6 = _mm256_loadu_ps(o + h + 48), a7 = _mm256_loadu_ps(o + h + 56);
                    uint32_t tt = qt;
                    while (tt) {
                        int t = ctz32(tt);
                        tt &= (tt - 1);
                        const __m256 vw = _mm256_set1_ps(w[t]);
                        const float* vr = vblk + static_cast<size_t>(t) * head_dim + h;
                        a0 = _mm256_fmadd_ps(vw, _mm256_load_ps(vr +  0), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_load_ps(vr +  8), a1);
                        a2 = _mm256_fmadd_ps(vw, _mm256_load_ps(vr + 16), a2);
                        a3 = _mm256_fmadd_ps(vw, _mm256_load_ps(vr + 24), a3);
                        a4 = _mm256_fmadd_ps(vw, _mm256_load_ps(vr + 32), a4);
                        a5 = _mm256_fmadd_ps(vw, _mm256_load_ps(vr + 40), a5);
                        a6 = _mm256_fmadd_ps(vw, _mm256_load_ps(vr + 48), a6);
                        a7 = _mm256_fmadd_ps(vw, _mm256_load_ps(vr + 56), a7);
                    }
                    _mm256_storeu_ps(o + h +  0, a0); _mm256_storeu_ps(o + h +  8, a1);
                    _mm256_storeu_ps(o + h + 16, a2); _mm256_storeu_ps(o + h + 24, a3);
                    _mm256_storeu_ps(o + h + 32, a4); _mm256_storeu_ps(o + h + 40, a5);
                    _mm256_storeu_ps(o + h + 48, a6); _mm256_storeu_ps(o + h + 56, a7);
                }
            }
            return;
        }

        // Pass 3: Sparse V-dequantization & fused 4-query / 2-query / 1-query FMA accumulation
        uint32_t tm = blk_tok_mask;
        while (tm) {
            int t = ctz32(tm);
            tm &= (tm - 1);
            const uint32_t tbit = (1u << t);

            int32_t n_act = 0;
            uint32_t qm2 = blk_q_mask;
            while (qm2) {
                int q = ctz32(qm2);
                qm2 &= (qm2 - 1);
                if (q_tok_mask[q] & tbit) {
                    act_q[n_act] = q;
                    act_w[n_act] = p_weights[q][t];
                    n_act++;
                }
            }
            if (n_act <= 0) continue;

            dequant_v_at_t(t);

            int32_t a = 0;
            for (; a + 4 <= n_act; a += 4) {
                avx2_axpy_4q_fp32(
                    o_ptrs[act_q[a + 0]], act_w[a + 0],
                    o_ptrs[act_q[a + 1]], act_w[a + 1],
                    o_ptrs[act_q[a + 2]], act_w[a + 2],
                    o_ptrs[act_q[a + 3]], act_w[a + 3],
                    vf, head_dim
                );
            }
            if (a + 2 <= n_act) {
                avx2_axpy_2q_fp32(
                    o_ptrs[act_q[a + 0]], act_w[a + 0],
                    o_ptrs[act_q[a + 1]], act_w[a + 1],
                    vf, head_dim
                );
                a += 2;
            }
            if (a < n_act) {
                avx2_axpy_fp32(o_ptrs[act_q[a]], vf, act_w[a], head_dim);
            }
        }
    };

    // Scores of all queries against the transposed K block; lim(q) = number of valid keys of the block for query q
    auto score_kt_block = [&](int32_t blk_n, auto&& lim_of) {
        const __m256 vsc = _mm256_set1_ps(scale_f);
        int32_t q = 0;
        for (; q < n_q; q += 2) {
            const bool two = (q + 1 < n_q);
            const float* qa = q_ptrs[q];
            const float* qb = two ? q_ptrs[q + 1] : q_ptrs[q];
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
            for (int32_t i = 0; i < head_dim; ++i) {
                const float* kr = kT + static_cast<size_t>(i) * 32;
                const __m256 k0 = _mm256_load_ps(kr), k1 = _mm256_load_ps(kr + 8), k2 = _mm256_load_ps(kr + 16), k3 = _mm256_load_ps(kr + 24);
                const __m256 xa = _mm256_broadcast_ss(qa + i);
                const __m256 xb = _mm256_broadcast_ss(qb + i);
                a0 = _mm256_fmadd_ps(xa, k0, a0); a1 = _mm256_fmadd_ps(xa, k1, a1);
                a2 = _mm256_fmadd_ps(xa, k2, a2); a3 = _mm256_fmadd_ps(xa, k3, a3);
                b0 = _mm256_fmadd_ps(xb, k0, b0); b1 = _mm256_fmadd_ps(xb, k1, b1);
                b2 = _mm256_fmadd_ps(xb, k2, b2); b3 = _mm256_fmadd_ps(xb, k3, b3);
            }
            for (int r = 0; r < (two ? 2 : 1); ++r) {
                const int32_t qq = q + r;
                float* ps = p_scores[qq];
                _mm256_store_ps(ps +  0, _mm256_mul_ps(r ? b0 : a0, vsc));
                _mm256_store_ps(ps +  8, _mm256_mul_ps(r ? b1 : a1, vsc));
                _mm256_store_ps(ps + 16, _mm256_mul_ps(r ? b2 : a2, vsc));
                _mm256_store_ps(ps + 24, _mm256_mul_ps(r ? b3 : a3, vsc));
                const int32_t lim = std::min<int32_t>(blk_n, lim_of(qq));
                float mx = -std::numeric_limits<float>::infinity();
                for (int32_t t = 0; t < lim; ++t) mx = std::max(mx, ps[t]);
                for (int32_t t = std::max<int32_t>(lim, 0); t < 32; ++t) ps[t] = -1e30f;
                p_max[qq] = mx;
            }
        }
    };

    // ---- 0b. v4.3 prompt tiles: intra-batch causal keys in blocks of 32 through the same 2-pass block softmax ----
    // (the per-key path above pays a scalar exp and an o load/store per key and query; here a block costs one K/V
    // conversion, an 8-wide exp per query and a register-accumulated P*V)
    if (prefill_tiles && batch_k16 && batch_v16 && intra_toks) {
        int32_t max_intra = 0;
        for (int32_t q = 0; q < n_q; ++q) max_intra = std::max(max_intra, intra_toks[q]);
        const size_t tok_stride = static_cast<size_t>(num_kv_heads) * head_dim;
        const size_t head_off   = static_cast<size_t>(kv_head_idx) * head_dim;
        for (int32_t t_base = 0; t_base < max_intra; t_base += 32) {
            const int32_t blk_n = std::min<int32_t>(32, max_intra - t_base);
            for (int32_t t = 0; t < blk_n; ++t) {
                fp16_to_fp32_vec(batch_k16 + static_cast<size_t>(t_base + t) * tok_stride + head_off, kf, head_dim);
                kt_put_row(t, kf);
            }
            kt_clear_tail(blk_n);
            score_kt_block(blk_n, [&](int32_t q) { return intra_toks[q] - t_base; });
            finish_page_block(blk_n, [&](int t) {
                fp16_to_fp32_vec(batch_v16 + static_cast<size_t>(t_base + t) * tok_stride + head_off, vf, head_dim);
            });
        }
    }

    if (!use_q8k) {
        const size_t kv_plane_elems = static_cast<size_t>(head_group_size) * page_tokens * head_dim;
        const size_t head_stride    = static_cast<size_t>(page_tokens) * head_dim;
        const __m128 v_scale4       = _mm_set1_ps(scale_f);

        for (int32_t pi = 0; pi < num_pages; ++pi) {
            const uint16_t* base   = static_cast<const uint16_t*>(pages[pi].chunk_base);
            const uint16_t* k_head = base + static_cast<size_t>(local_kv_idx) * head_stride;
            const uint16_t* v_head = base + kv_plane_elems + static_cast<size_t>(local_kv_idx) * head_stride;
            const int32_t   ntok   = pages[pi].valid_tokens;

            for (int32_t t_base = 0; t_base < ntok; t_base += 32) {
                const int32_t blk_n = std::min<int32_t>(32, ntok - t_base);
                for (int32_t q = 0; q < n_q; ++q) p_max[q] = -std::numeric_limits<float>::infinity();

                if (use_vblk) {
                    for (int32_t t = 0; t < blk_n; ++t) {
                        fp16_to_fp32_vec(k_head + static_cast<size_t>(t_base + t) * head_dim, kf, head_dim);
                        kt_put_row(t, kf);
                    }
                    kt_clear_tail(blk_n);
                    score_kt_block(blk_n, [&](int32_t) { return blk_n; });
                } else
                for (int32_t t = 0; t < blk_n; ++t) {
                    fp16_to_fp32_vec(k_head + static_cast<size_t>(t_base + t) * head_dim, kf, head_dim);
                    int32_t q = 0;
                    for (; q + 4 <= n_q; q += 4) {
                        const float* qp0 = q_ptrs[q + 0];
                        const float* qp1 = q_ptrs[q + 1];
                        const float* qp2 = q_ptrs[q + 2];
                        const float* qp3 = q_ptrs[q + 3];
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        int32_t i = 0;
                        for (; i + 8 <= head_dim; i += 8) {
                            __m256 vk = _mm256_load_ps(kf + i);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0 + i), vk, a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1 + i), vk, a1);
                            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qp2 + i), vk, a2);
                            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qp3 + i), vk, a3);
                        }
                        alignas(16) float sc[4];
                        _mm_store_ps(sc, _mm_mul_ps(hsum256x4(a0, a1, a2, a3), v_scale4));
                        for (; i < head_dim; ++i) {
                            float kv = kf[i] * scale_f;
                            sc[0] += qp0[i] * kv; sc[1] += qp1[i] * kv;
                            sc[2] += qp2[i] * kv; sc[3] += qp3[i] * kv;
                        }
                        for (int k = 0; k < 4; ++k) {
                            p_scores[q + k][t] = sc[k];
                            if (sc[k] > p_max[q + k]) p_max[q + k] = sc[k];
                        }
                    }
                    for (; q < n_q; ++q) {
                        float sc = avx2_dot_fp32(q_ptrs[q], kf, head_dim) * scale_f;
                        p_scores[q][t] = sc;
                        if (sc > p_max[q]) p_max[q] = sc;
                    }
                }
                finish_page_block(blk_n, [&](int t) {
                    fp16_to_fp32_vec(v_head + static_cast<size_t>(t_base + t) * head_dim, vf, head_dim);
                });
            }
        }
    } else {
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i v_x80  = _mm256_set1_epi8(static_cast<char>(0x80));
        const size_t k_head_stride_blk = static_cast<size_t>(page_tokens) * nb;
        const size_t k_plane_bytes     = static_cast<size_t>(head_group_size) * k_head_stride_blk * sizeof(BlockQ8KV);
        const size_t v_head_stride_blk = static_cast<size_t>(page_tokens) * nb;
        __m256i ku_arr[16];
        float   ks_arr[16];

        for (int32_t pi = 0; pi < num_pages; ++pi) {
            const uint8_t*   raw    = static_cast<const uint8_t*>(pages[pi].chunk_base);
            const BlockQ8KV* k_head = reinterpret_cast<const BlockQ8KV*>(raw) + static_cast<size_t>(local_kv_idx) * k_head_stride_blk;
            const uint8_t*   v_base = raw + k_plane_bytes;
            const int32_t    ntok   = pages[pi].valid_tokens;

            for (int32_t t_base = 0; t_base < ntok; t_base += 32) {
                const int32_t blk_n = std::min<int32_t>(32, ntok - t_base);
                for (int32_t q = 0; q < n_q; ++q) p_max[q] = -std::numeric_limits<float>::infinity();

                if (use_vblk) {
                    // prompt tiles: K rows dequantized to fp32 once per block, scored against fp32 queries
                    for (int32_t t = 0; t < blk_n; ++t) {
                        avx2_dequant_q8kv_fp32(k_head + static_cast<size_t>(t_base + t) * nb, kf, nb);
                        kt_put_row(t, kf);
                    }
                    kt_clear_tail(blk_n);
                    score_kt_block(blk_n, [&](int32_t) { return blk_n; });
                } else if (nb == 4) {
                    // Ultra-fast specialized head_dim=128 offset-binary unsigned-K register-blocked 4-query K-scan:
                    // ZERO _mm256_sign_epi8 and ONLY 4 live K YMM registers (eliminates x86-64 register spills)!
                    for (int32_t t = 0; t < blk_n; ++t) {
                        const BlockQ8KV* k_tok = k_head + static_cast<size_t>(t_base + t) * 4;
                        if (t + 2 < blk_n) {
                            _mm_prefetch(reinterpret_cast<const char*>(k_tok + 8), _MM_HINT_T0);
                        }
                        const __m256i u0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_tok[0].qs)), v_x80);
                        const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_tok[1].qs)), v_x80);
                        const __m256i u2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_tok[2].qs)), v_x80);
                        const __m256i u3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_tok[3].qs)), v_x80);
                        const float s0 = fp16_to_fp32_scalar(k_tok[0].scale_fp16);
                        const float s1 = fp16_to_fp32_scalar(k_tok[1].scale_fp16);
                        const float s2 = fp16_to_fp32_scalar(k_tok[2].scale_fp16);
                        const float s3 = fp16_to_fp32_scalar(k_tok[3].scale_fp16);
                        const __m128 vs0 = _mm_set1_ps(s0);
                        const __m128 vs1 = _mm_set1_ps(s1);
                        const __m128 vs2 = _mm_set1_ps(s2);
                        const __m128 vs3 = _mm_set1_ps(s3);

                        auto dot4_nb4 = [&](const BlockQ8_0* qb) -> __m256 {
                            __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[0].qs))), ones16)), _mm256_set1_ps(s0 * qb[0].scale));
                            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[1].qs))), ones16)), _mm256_set1_ps(s1 * qb[1].scale), acc);
                            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[2].qs))), ones16)), _mm256_set1_ps(s2 * qb[2].scale), acc);
                            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[3].qs))), ones16)), _mm256_set1_ps(s3 * qb[3].scale), acc);
                            return acc;
                        };

                        int32_t q = 0;
                        for (; q + 4 <= n_q; q += 4) {
                            __m256 v0 = dot4_nb4(q8_all + static_cast<size_t>(q + 0) * 4);
                            __m256 v1 = dot4_nb4(q8_all + static_cast<size_t>(q + 1) * 4);
                            __m256 v2 = dot4_nb4(q8_all + static_cast<size_t>(q + 2) * 4);
                            __m256 v3 = dot4_nb4(q8_all + static_cast<size_t>(q + 3) * 4);
                            __m128 sc4 = hsum256x4(v0, v1, v2, v3);
                            const float (*qbc)[4] = qb_col4[q >> 2];
                            sc4 = _mm_fnmadd_ps(vs0, _mm_load_ps(qbc[0]), sc4);
                            sc4 = _mm_fnmadd_ps(vs1, _mm_load_ps(qbc[1]), sc4);
                            sc4 = _mm_fnmadd_ps(vs2, _mm_load_ps(qbc[2]), sc4);
                            sc4 = _mm_fnmadd_ps(vs3, _mm_load_ps(qbc[3]), sc4);
                            alignas(16) float sc[4];
                            _mm_store_ps(sc, sc4);
                            for (int k = 0; k < 4; ++k) {
                                p_scores[q + k][t] = sc[k];
                                if (sc[k] > p_max[q + k]) p_max[q + k] = sc[k];
                            }
                        }
                        for (; q < n_q; ++q) {
                            const float* bb = q_bias_all + static_cast<size_t>(q) * 4;
                            float sc = hsum256(dot4_nb4(q8_all + static_cast<size_t>(q) * 4))
                                     - (s0 * bb[0] + s1 * bb[1] + s2 * bb[2] + s3 * bb[3]);
                            p_scores[q][t] = sc;
                            if (sc > p_max[q]) p_max[q] = sc;
                        }
                    }
                } else {
                    // General nb (e.g. head_dim=256 Qwen4) offset-binary 4-query register-blocked K-scan (zero vpsignb)
                    for (int32_t t = 0; t < blk_n; ++t) {
                        const BlockQ8KV* k_tok = k_head + static_cast<size_t>(t_base + t) * nb;
                        if (t + 2 < blk_n) {
                            _mm_prefetch(reinterpret_cast<const char*>(k_tok + 2 * nb), _MM_HINT_T0);
                        }
                        for (int32_t b = 0; b < nb; ++b) {
                            ku_arr[b] = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_tok[b].qs)), v_x80);
                            ks_arr[b] = fp16_to_fp32_scalar(k_tok[b].scale_fp16);
                        }
                        int32_t q = 0;
                        for (; q + 4 <= n_q; q += 4) {
                            const BlockQ8_0* qb0 = q8_all     + static_cast<size_t>(q + 0) * nb;
                            const BlockQ8_0* qb1 = q8_all     + static_cast<size_t>(q + 1) * nb;
                            const BlockQ8_0* qb2 = q8_all     + static_cast<size_t>(q + 2) * nb;
                            const BlockQ8_0* qb3 = q8_all     + static_cast<size_t>(q + 3) * nb;
                            const float*     bb0 = q_bias_all + static_cast<size_t>(q + 0) * nb;
                            const float*     bb1 = q_bias_all + static_cast<size_t>(q + 1) * nb;
                            const float*     bb2 = q_bias_all + static_cast<size_t>(q + 2) * nb;
                            const float*     bb3 = q_bias_all + static_cast<size_t>(q + 3) * nb;
                            __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                            __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
                            float  sub0 = 0.0f, sub1 = 0.0f, sub2 = 0.0f, sub3 = 0.0f;
                            for (int32_t b = 0; b < nb; ++b) {
                                const __m256i ku = ku_arr[b];
                                const float   ks = ks_arr[b];
                                sub0 += ks * bb0[b]; sub1 += ks * bb1[b];
                                sub2 += ks * bb2[b]; sub3 += ks * bb3[b];
                                v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ku, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb0[b].qs))), ones16)), _mm256_set1_ps(ks * qb0[b].scale), v0);
                                v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ku, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb1[b].qs))), ones16)), _mm256_set1_ps(ks * qb1[b].scale), v1);
                                v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ku, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb2[b].qs))), ones16)), _mm256_set1_ps(ks * qb2[b].scale), v2);
                                v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ku, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb3[b].qs))), ones16)), _mm256_set1_ps(ks * qb3[b].scale), v3);
                            }
                            alignas(16) float sc[4];
                            _mm_store_ps(sc, _mm_sub_ps(hsum256x4(v0, v1, v2, v3), _mm_set_ps(sub3, sub2, sub1, sub0)));
                            for (int k = 0; k < 4; ++k) {
                                p_scores[q + k][t] = sc[k];
                                if (sc[k] > p_max[q + k]) p_max[q + k] = sc[k];
                            }
                        }
                        for (; q < n_q; ++q) {
                            const BlockQ8_0* qb = q8_all     + static_cast<size_t>(q) * nb;
                            const float*     bb = q_bias_all + static_cast<size_t>(q) * nb;
                            __m256 acc = _mm256_setzero_ps();
                            float sub  = 0.0f;
                            for (int32_t b = 0; b < nb; ++b) {
                                sub += ks_arr[b] * bb[b];
                                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ku_arr[b], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb[b].qs))), ones16)), _mm256_set1_ps(ks_arr[b] * qb[b].scale), acc);
                            }
                            float sc = hsum256(acc) - sub;
                            p_scores[q][t] = sc;
                            if (sc > p_max[q]) p_max[q] = sc;
                        }
                    }
                }

                if (!use_q4v) {
                    const BlockQ8KV* v_head = reinterpret_cast<const BlockQ8KV*>(v_base) + static_cast<size_t>(local_kv_idx) * v_head_stride_blk;
                    finish_page_block(blk_n, [&](int t) {
                        avx2_dequant_q8kv_fp32(v_head + static_cast<size_t>(t_base + t) * nb, vf, nb);
                    });
                } else {
                    const BlockQ4KV* v_head = reinterpret_cast<const BlockQ4KV*>(v_base) + static_cast<size_t>(local_kv_idx) * v_head_stride_blk;
                    finish_page_block(blk_n, [&](int t) {
                        avx2_dequant_q4kv_fp32(v_head + static_cast<size_t>(t_base + t) * nb, vf, nb);
                    });
                }
            }
        }
    }

    // ---- 2. Final normalization ----
    for (int32_t q = 0; q < n_q; ++q) {
        if (l[q] > 0.0f) {
            avx2_scale_fp32(o_ptrs[q], 1.0f / l[q], head_dim);
        }
    }
}

// v4.2 Normalized Fast Walsh-Hadamard Transform (AVX2 accelerated for d = 32, 64, 128, 256, 512)
void walsh_hadamard_rows_fp32(const float* src, float* dst, int32_t n_rows, int32_t d) {
    if (n_rows <= 0 || d < 32 || (d & (d - 1)) != 0 || d > 512) return;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
    const __m256 vscale = _mm256_set1_ps(inv_sqrt_d);

    for (int32_t r = 0; r < n_rows; ++r) {
        const float* sp = src + static_cast<size_t>(r) * d;
        float*       dp = dst + static_cast<size_t>(r) * d;
        if (dp != sp) {
            std::memcpy(dp, sp, static_cast<size_t>(d) * sizeof(float));
        }

        // Stages len = 1, 2, 4 inside 8-wide AVX2 lanes (register-only shuffles!)
        for (int32_t i = 0; i < d; i += 8) {
            __m256 x = _mm256_loadu_ps(dp + i);
            // Stage 1 (pairs: [0+1, 0-1, 2+3, 2-3, ...])
            __m256 even1 = _mm256_moveldup_ps(x);
            __m256 odd1  = _mm256_movehdup_ps(x);
            __m256 sum1  = _mm256_add_ps(even1, odd1);
            __m256 dif1  = _mm256_sub_ps(even1, odd1);
            x = _mm256_blend_ps(sum1, dif1, 0xAA);

            // Stage 2 (stride 2: [0+2, 1+3, 0-2, 1-3, ...])
            __m256 lo2 = _mm256_permute_ps(x, 0x44); // [0,1,0,1 | 4,5,4,5]
            __m256 hi2 = _mm256_permute_ps(x, 0xEE); // [2,3,2,3 | 6,7,6,7]
            __m256 sum2 = _mm256_add_ps(lo2, hi2);
            __m256 dif2 = _mm256_sub_ps(lo2, hi2);
            x = _mm256_blend_ps(sum2, dif2, 0xCC);

            // Stage 4 (cross 128-bit lane: [lo+hi | lo-hi])
            __m128 lo4 = _mm256_castps256_ps128(x);
            __m128 hi4 = _mm256_extractf128_ps(x, 1);
            __m128 s4  = _mm_add_ps(lo4, hi4);
            __m128 d4  = _mm_sub_ps(lo4, hi4);
            x = _mm256_insertf128_ps(_mm256_castps128_ps256(s4), d4, 1);
            _mm256_storeu_ps(dp + i, x);
        }

        // Stages len = 8, 16, ..., d/2 (pure 8-wide AVX2 add/sub butterflies)
        for (int32_t len = 8; len < d; len <<= 1) {
            const int32_t step = len << 1;
            const bool last_stage = (step == d);
            for (int32_t i = 0; i < d; i += step) {
                for (int32_t j = 0; j < len; j += 8) {
                    __m256 a = _mm256_loadu_ps(dp + i + j);
                    __m256 b = _mm256_loadu_ps(dp + i + j + len);
                    __m256 s = _mm256_add_ps(a, b);
                    __m256 t = _mm256_sub_ps(a, b);
                    if (last_stage) {
                        s = _mm256_mul_ps(s, vscale);
                        t = _mm256_mul_ps(t, vscale);
                    }
                    _mm256_storeu_ps(dp + i + j, s);
                    _mm256_storeu_ps(dp + i + j + len, t);
                }
            }
        }
    }
}

} // namespace mnemo_kv
