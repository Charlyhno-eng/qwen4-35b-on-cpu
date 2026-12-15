// Included in ggml-cpu.c after input quantization helpers are defined.
#if defined(MINI_VERIFY_FOUR) && defined(__AVX512VNNI__) && defined(__AVX512DQ__) && defined(__F16C__) && !defined(__AVXVNNIINT8__)
#include <immintrin.h>
#define MINI_PAIR_Q4 1

// Same eight lanes and reduction tree as ggml_vec_dot_q4_0_q8_0.
static inline float mini_sum8(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

enum { MINI_PAIR_BLOCKS = 8192 / QK4_0 };

static void mini_pair_q4(const struct ggml_compute_params *params, struct ggml_tensor *dst) {
    const struct ggml_tensor *w = dst->src[0];
    const int blocks = w->ne[0] / QK4_0;
    const block_q8_0 *y = params->wdata;
    __m512i values[MINI_PAIR_BLOCKS], bias[MINI_PAIR_BLOCKS];
    __m512 scales[MINI_PAIR_BLOCKS];

    // Each half holds one token. Precompute the correction for unsigned
    // nibbles once per activation block, then reuse it for every weight row.
    for (int i = 0; i < blocks; ++i) {
        const block_q8_0 *a = y + i, *b = a + blocks;
        values[i] = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)a->qs)),
            _mm256_loadu_si256((const __m256i *)b->qs), 1);
        const __m512i zero = _mm512_setzero_si512();
        bias[i] = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(8), values[i]));
        scales[i] = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(_cvtsh_ss(a->d)),
                                                 _mm512_set1_ps(_cvtsh_ss(b->d)));
    }

    float *out0 = dst->data;
    float *out1 = (float *)((char *)dst->data + dst->nb[1]);
    for (int tile = params->ith; tile * 64 < w->ne[1];
         tile = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed)) {
        const int end = MIN((tile + 1) * 64, w->ne[1]);
        for (int r = tile * 64; r < end; ++r) {
            const block_q4_0 *row = (const block_q4_0 *)((const char *)w->data + r * w->nb[1]);
            __m512 acc = _mm512_setzero_ps();
            for (int i = 0; i < blocks; ++i) {
                const __m128i lo = _mm_loadu_si128((const __m128i *)row[i].qs);
                const __m256i both = _mm256_set_m128i(_mm_srli_epi16(lo, 4), lo);
                const __m512i x = _mm512_and_si512(_mm512_broadcast_i64x4(both), _mm512_set1_epi8(15));
                const __m512 dot = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bias[i], x, values[i]));
                const __m512 d = _mm512_mul_ps(scales[i], _mm512_set1_ps(_cvtsh_ss(row[i].d)));
                acc = _mm512_fmadd_ps(d, dot, acc);
            }
            out0[r] = mini_sum8(_mm512_castps512_ps256(acc));
            out1[r] = mini_sum8(_mm512_extractf32x8_ps(acc, 1));
        }
    }
}
#endif
