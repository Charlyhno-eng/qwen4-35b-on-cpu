#if defined(__AVX512F__)
// Qwen4 single-query attention. Four adjacent query heads use the same
// selected key/value rows. Keep the four independent softmax accumulators
// hot while traversing the selected rows once, in their original order.
static bool qwen_attention(const ggml_compute_params *params, ggml_tensor *dst) {
    const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2];
    const auto *mask = dst->src[3], *rows = dst->src[5];
    float opts[3];
    memcpy(opts, dst->op_params, sizeof(opts));
    if (params->use_ref || params->nth > 4 || !rows || !mask || dst->src[4] || dst->src[6] ||
        opts[1] != 0 || opts[2] != 0 || mask->ne[2] != 1 || mask->type != GGML_TYPE_F16 ||
        q->ne[0] != 256 || q->ne[1] != 1 || q->ne[2] != 16 || q->ne[3] != 1 ||
        k->ne[2] != 2 || v->ne[2] != 2 || v->ne[0] != 256 ||
        k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || dst->nb[1] != 256*sizeof(float)) {
        return false;
    }
    const auto *indices = static_cast<const int32_t *>(rows->data);
    const auto *bias = static_cast<const ggml_fp16_t *>(mask->data);
    for (int group = params->ith; group < 4; group += params->nth) {
        alignas(64) float sums[4][256] = {};
        float norm[4] = {};
        float peak[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        const float *queries[4];
        for (int h = 0; h < 4; ++h) {
            queries[h] = reinterpret_cast<const float *>(
                static_cast<const char *>(q->data) + (4*group+h)*q->nb[2]);
        }
        const auto *keys = static_cast<const char *>(k->data) + (group/2)*k->nb[2];
        const auto *values = static_cast<const char *>(v->data) + (group/2)*v->nb[2];
        for (int64_t col = 0; col < rows->ne[0]; ++col) {
            const int row = indices[col];
            const float m = GGML_CPU_FP16_TO_FP32(bias[col]);
            if (row < 0 || m == -INFINITY) continue;
            const auto *key = reinterpret_cast<const ggml_fp16_t *>(keys + row*k->nb[1]);
            const auto *val = reinterpret_cast<const ggml_fp16_t *>(values + row*v->nb[1]);
            // Match ggml_vec_dot_f16_f32's four sums and reduction order.
            __m512 partial[4][4] = {};
            for (int i = 0; i < 256; i += 64) {
                for (int j = 0; j < 4; ++j) {
                    const int off = i + 16*j;
                    const __m512 x = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(key + off)));
                    for (int h = 0; h < 4; ++h) {
                        partial[h][j] = _mm512_fmadd_ps(x, _mm512_loadu_ps(queries[h]+off), partial[h][j]);
                    }
                }
            }
            float weights[4];
            for (int h = 0; h < 4; ++h) {
                const auto *a = partial[h];
                float score = _mm512_reduce_add_ps(_mm512_add_ps(
                    _mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
                score = score*opts[0] + m;
                float scale = 1, weight = 1;
                if (score > peak[h]) {
                    scale = expf(peak[h] - score);
                    peak[h] = score;
                    ggml_vec_scale_f32(256, sums[h], scale);
                } else {
                    weight = expf(score - peak[h]);
                }
                weights[h] = weight;
                norm[h] = norm[h]*scale + weight;
            }
            for (int i = 0; i < 256; i += 16) {
                const __m512 x = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(val + i)));
                for (int h = 0; h < 4; ++h) {
                    const __m512 y = _mm512_load_ps(sums[h]+i);
                    _mm512_store_ps(sums[h]+i, _mm512_fmadd_ps(x, _mm512_set1_ps(weights[h]), y));
                }
            }
        }
        for (int h = 0; h < 4; ++h) {
            ggml_vec_scale_f32(256, sums[h], norm[h] == 0 ? 0 : 1.0f/norm[h]);
            memcpy(static_cast<char *>(dst->data) + (4*group+h)*dst->nb[1], sums[h], sizeof(sums[h]));
        }
    }
    return true;
}
#else
static bool qwen_attention(const ggml_compute_params *, ggml_tensor *) { return false; }
#endif
