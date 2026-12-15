// Included by ops.cpp. Match ggml_vec_dot_f32's two groups of four
// accumulators, including the order of the horizontal reduction.
#if defined(__AVX512F__) && GGML_F32_STEP == 64 && GGML_F32_EPR == 16
#define MINI_DELTA_128
struct mini_delta_step {
    const float *key, *value, *query;
    float decay, beta;
};

static inline float mini_delta_dot(const __m512 *row, const float *x) {
    __m512 sum[4];
    for (int i = 0; i < 4; ++i) {
        const __m512 a = _mm512_mul_ps(row[i], _mm512_loadu_ps(x + 16*i));
        sum[i] = _mm512_fmadd_ps(row[i+4], _mm512_loadu_ps(x + 64 + 16*i), a);
    }
    float result;
    GGML_F32_VEC_REDUCE(result, sum);
    return result;
}

static void mini_delta_rows(const mini_delta_step *steps, int replay, int count,
                            const float *input, float *output, int commit,
                            float *scores, int64_t stride, float scale) {
    for (int j = 0; j < 128; ++j) {
        __m512 row[8];
        for (int i = 0; i < 8; ++i) row[i] = _mm512_loadu_ps(input + j*128 + i*16);
        for (int t = 0; t <= count; ++t) {
            if (t == commit) {
                for (int i = 0; i < 8; ++i) _mm512_storeu_ps(output + j*128 + i*16, row[i]);
            }
            if (t == count) break;
            const auto &s = steps[t];
            for (auto &v : row) v = _mm512_mul_ps(v, _mm512_set1_ps(s.decay));
            const float delta = (s.value[j] - mini_delta_dot(row, s.key)) * s.beta;
            for (int i = 0; i < 8; ++i) {
                row[i] = _mm512_fmadd_ps(_mm512_loadu_ps(s.key + i*16), _mm512_set1_ps(delta), row[i]);
            }
            if (t >= replay) scores[(t-replay)*stride+j] = mini_delta_dot(row, s.query) * scale;
        }
    }
}
#endif
