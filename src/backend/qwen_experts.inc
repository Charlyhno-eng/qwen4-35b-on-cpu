// Included after activation quantization in ggml_compute_forward_mul_mat_id.
    if ((ids->ne[1] == 1 || ids->ne[1] == 2) && n_ids == 8 && n_as == 256 && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && vec_dot_type == GGML_TYPE_Q8_K && ne01 % 128 == 0) {
        const size_t stride = ggml_row_size(vec_dot_type, ne10);
        const ggml_vec_dot_t dot = type_traits_cpu[type].vec_dot;
        if (ith == 0) {
            atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
        }
        ggml_barrier(params->threadpool);
        for (int tile = ith; tile < ids->ne[1] * n_ids * (ne01 / 128);
             tile = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed)) {
            const int slot = tile % (n_ids * ids->ne[1]);
            const int id = slot % n_ids;
            const int token = slot / n_ids;
            const int expert = *(const int32_t *) ((const char *) ids->data + token * ids->nb[1] + id * ids->nb[0]);
            const int start = tile / (n_ids * ids->ne[1]) * 128;
            float *out = (float *) ((char *) dst->data + token * nb2 + id * nb1) + start;
            if (expert == -1) {
                memset(out, 0, 128 * sizeof(float));
                continue;
            }
            assert(expert >= 0 && expert < n_as);
            const char *weights = (const char *) src0->data + expert * nb02 + start * nb01;
            const char *input = (const char *) params->wdata + (token * ne11 + id % ne11) * stride;
            // Pair only the first occurrence on each side so duplicate
            // IDs retain their own inputs and each output has one writer.
            if (ids->ne[1] == 2) {
                const char *own = (const char *) ids->data + token * ids->nb[1];
                const char *other = (const char *) ids->data + (1 - token) * ids->nb[1];
                int k = 0;
                while (k < id && *(const int32_t *)(own + k * ids->nb[0]) != expert) ++k;
                if (k == id) {
                    int match = 0;
                    while (match < n_ids && *(const int32_t *)(other + match * ids->nb[0]) != expert) ++match;
                    if (match < n_ids) {
                        // Each tile owns half the rows for both activations.
                        float *out2 = (float *) ((char *) dst->data + (1 - token) * nb2 + match * nb1) + start;
                        const char *input2 = (const char *) params->wdata + ((1 - token) * ne11 + match % ne11) * stride;
                        for (int r = token * 64; r < token * 64 + 64; ++r) {
#if defined(__GNUC__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && defined(__AVX512BW__)
                            if (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS) {
                                extern void qwen_iq3_pair(int, int, const void *, const void *, const void *, float *, float *);
                                qwen_iq3_pair(type == GGML_TYPE_IQ3_S, ne00, weights + r * nb01,
                                              input, input2, out + r, out2 + r);
                                continue;
                            }
#endif
                            dot(ne00, out + r, 0, weights + r * nb01, 0, input, 0, 1);
                            dot(ne00, out2 + r, 0, weights + r * nb01, 0, input2, 0, 1);
                        }
                        continue;
                    }
                }
            }
            for (int r = 0; r < 128; ++r) {
                dot(ne00, out + r, 0, weights + r * nb01, 0, input, 0, 1);
            }
        }
        ggml_compute_forward_mul_mat_id_scale(params, dst);
        return;
    }
