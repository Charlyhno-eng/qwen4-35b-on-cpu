#if defined(MINI_VERIFY_FOUR) && defined(__AVX512F__)
    // Restore exact FP32 weights and use the same four accumulators and
    // reduction tree as ggml_vec_dot_f32. Keep both activations in FP32.
    if (!params->use_ref && ne1 <= 2 && ne2 == 1 && ne3 == 1 && ne00 == 2048 && ne01 == 256 && src0->extra &&
            strstr(src0->name, ".ffn_gate_inp.weight") &&
            src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        const float *x = src1->data;
        const float *y = (const float *)((const char *)src1->data + src1->nb[1]);
        float *a = dst->data;
        float *b = (float *)((char *)dst->data + dst->nb[1]);
        for (int tile = ith; tile * 16 < ne01;
             tile = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed)) {
            const int end = MIN(ne01, tile * 16 + 16);
            for (int row = tile * 16; row < end; ++row) {
                const uint16_t *w = (const uint16_t *)src0->extra + row * 2048;
                __m512 u[4] = {0}, v[4] = {0};
                for (int i = 0; i < 2048; i += 64) {
                    for (int k = 0; k < 4; ++k) {
                        const int j = i + k * 16;
                        const __m256i high = _mm256_loadu_si256((const __m256i *)(w + j));
                        const __m512 weights = _mm512_castsi512_ps(
                                _mm512_slli_epi32(_mm512_cvtepu16_epi32(high), 16));
                        u[k] = _mm512_fmadd_ps(weights, _mm512_loadu_ps(x + j), u[k]);
                        if (ne1 == 2) v[k] = _mm512_fmadd_ps(weights, _mm512_loadu_ps(y + j), v[k]);
                    }
                }
                a[row] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(u[0], u[2]), _mm512_add_ps(u[1], u[3])));
                if (ne1 == 2) b[row] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(v[0], v[2]), _mm512_add_ps(v[1], v[3])));
            }
        }
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
#endif
