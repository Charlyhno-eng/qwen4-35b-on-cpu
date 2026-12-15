#include "ggml.h"
#include "ggml-cpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float sample(void) {
    return rand() / (float) RAND_MAX - 0.5f;
}

static void evaluate(struct ggml_context *ctx, struct ggml_cgraph *graph, int workers) {
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, workers) == GGML_STATUS_SUCCESS);
}

static void check_experts(struct ggml_context *ctx, int inputs) {
    enum { cols = 256, rows = 256, experts = 256 };
    struct ggml_tensor *w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, cols, rows, experts);
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, inputs);
    struct ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
    const int32_t selected[] = { 203, 0, 98, 210, 41, -1, 0, 254 };
    memcpy(ids->data, selected, sizeof(selected));
    for (int i = 0; i < cols * inputs; ++i) ((float *) x->data)[i] = sample();

    const ggml_from_float_t pack = ggml_get_type_traits_cpu(w->type)->from_float;
    for (int i = 0; i < 8; ++i) {
        if (selected[i] < 0) continue;
        char *base = (char *) w->data + selected[i] * w->nb[2];
        for (int r = 0; r < rows; ++r) {
            float values[cols];
            for (int c = 0; c < cols; ++c) values[c] = sample();
            pack(values, base + r * w->nb[1], cols);
        }
    }

    // Hide the unused last expert to select the generic scheduler.
    struct ggml_tensor *view = ggml_view_3d(ctx, w, cols, rows, experts - 1, w->nb[1], w->nb[2], 0);
    struct ggml_tensor *ref = ggml_mul_mat_id(ctx, view, x, ids);
    struct ggml_tensor *out = ggml_mul_mat_id(ctx, w, x, ids);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, out);
    for (int workers = 1; workers <= 4; ++workers) {
        memset(out->data, 0xff, ggml_nbytes(out));
        evaluate(ctx, graph, workers);
        GGML_ASSERT(memcmp(out->data, ref->data, ggml_nbytes(out)) == 0);
    }
}

static void check_attention(struct ggml_context *ctx) {
    const int n = 2048;
    struct ggml_tensor *q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 16);
    struct ggml_tensor *k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 256, n, 2);
    struct ggml_tensor *v = ggml_dup_tensor(ctx, k);
    struct ggml_tensor *mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, 1);
    struct ggml_tensor *rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, 1);
    struct ggml_tensor *out = ggml_flash_attn_ext_rows(ctx, q, k, v, mask, rows, 0.0625f, 0, 0);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    for (int i = 0; i < ggml_nelements(k); ++i) {
        ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(sample());
        ((ggml_fp16_t *) v->data)[i] = ggml_fp32_to_fp16(sample());
    }
    float ref[4096];
    for (int t = 0; t < 12; ++t) {
        for (int i = 0; i < 4096; ++i) ((float *) q->data)[i] = sample();
        for (int i = 0; i < n; ++i) {
            ((int32_t *) rows->data)[i] = i % 13 ? rand() % n : -1;
            ((ggml_fp16_t *) mask->data)[i] = ggml_fp32_to_fp16(i % 7 && t ? 0 : -INFINITY);
        }
        // Five workers select the standard attention implementation.
        evaluate(ctx, graph, 5);
        memcpy(ref, out->data, sizeof(ref));
        memset(out->data, 0xff, sizeof(ref));
        evaluate(ctx, graph, 1 + t % 4);
        GGML_ASSERT(memcmp(ref, out->data, sizeof(ref)) == 0);
    }
}

int main(void) {
    ggml_cpu_init();
    srand(2026);
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){64 * 1024 * 1024, NULL, false});
    check_experts(ctx, 1);
    check_experts(ctx, 8);
    check_attention(ctx);
    ggml_free(ctx);
    puts("Decode comparisons passed");
}
