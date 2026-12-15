#include "ggml.h"
#include "ggml-cpu.h"
#include "../src/backend/qwen_router.h"
#include "../src/backend/qwen_pack.h"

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

static void check_experts(enum ggml_type type, int inputs, int tokens) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){16 * 1024 * 1024, NULL, false});
    enum { cols = 256, rows = 256, experts = 256 };
    struct ggml_tensor *w = ggml_new_tensor_3d(ctx, type, cols, rows, experts);
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, inputs, tokens);
    struct ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, tokens);
    const int32_t selected[] = { 203, 0, 98, 210, 41, -1, 0, 254, 0, 98, 15, -1, 200, 0, 98, 203 };
    memcpy(ids->data, selected, ggml_nbytes(ids));
    for (int i = 0; i < cols * inputs * tokens; ++i) ((float *) x->data)[i] = sample();

    const ggml_from_float_t pack = ggml_get_type_traits_cpu(w->type)->from_float;
    for (int i = 0; i < 8 * tokens; ++i) {
        if (selected[i] < 0) continue;
        char *base = (char *) w->data + selected[i] * w->nb[2];
        for (int r = 0; r < rows; ++r) {
            if (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS) {
                // Both formats have one FP16 scale per 256-weight block.
                unsigned char *row = (unsigned char *)base + r * w->nb[1];
                const ggml_fp16_t scale = ggml_fp32_to_fp16(0.125f);
                memcpy(row, &scale, sizeof(scale));
                for (size_t j = sizeof(scale); j < w->nb[1]; ++j) row[j] = rand();
                continue;
            }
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
    ggml_free(ctx);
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

#ifdef MINI_VERIFY_FOUR
static void check_compact_router(struct ggml_context *ctx) {
    enum { cols = 2048, rows = 256 };
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    ggml_set_name(w, "blk.7.ffn_gate_inp.weight");
    uint16_t *compact = malloc(rows * cols * sizeof(*compact));
    GGML_ASSERT(compact);
    for (int i = 0; i < rows * cols; ++i) {
        float value = sample();
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        bits &= 0xffff0000u;
        memcpy((float *)w->data + i, &bits, sizeof(bits));
    }
    const int last = rows * cols - 1;
    ((float *)w->data)[last] = 0x1.000002p0f;
    GGML_ASSERT(!mini_pack_router(w, compact) && w->extra == NULL);
    ((float *)w->data)[last] = 1.0f;

    for (int count = 1; count <= 2; ++count) {
        struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, count);
        for (int i = 0; i < cols * count; ++i) ((float *)x->data)[i] = sample();
        struct ggml_tensor *out = ggml_mul_mat(ctx, w, x);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        evaluate(ctx, graph, 4);
        float ref[2 * rows];
        memcpy(ref, out->data, ggml_nbytes(out));
        GGML_ASSERT(mini_pack_router(w, compact));
        for (int workers = 1; workers <= 4; ++workers) {
            memset(out->data, 0xff, ggml_nbytes(out));
            evaluate(ctx, graph, workers);
            GGML_ASSERT(memcmp(ref, out->data, ggml_nbytes(out)) == 0);
        }
        w->extra = NULL;
    }
    free(compact);
}

// Compare the router and packed projection against four separate decode calls.
static void check_verification(struct ggml_context *ctx, enum ggml_type type, int cols) {
    enum { rows = 259, batch = 4 };
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx, type, cols, rows);
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, batch);
    for (int r = 0; r < rows; ++r) {
        float values[cols];
        for (int i = 0; i < cols; ++i) values[i] = sample();
        void *row = (char *)w->data + r*w->nb[1];
        if (type == GGML_TYPE_F32) memcpy(row, values, sizeof(values));
        else ggml_get_type_traits_cpu(type)->from_float(values, row, cols);
    }
    for (int i = 0; i < cols*batch; ++i) ((float *)x->data)[i] = sample();
    float ref[batch][rows];
    for (int count = 1; count <= batch; ++count) {
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        for (int start = 0; start + count <= batch; start += count) {
            struct ggml_tensor *view = ggml_view_2d(ctx, x, cols, count, x->nb[1], start*x->nb[1]);
            struct ggml_tensor *out = ggml_mul_mat(ctx, w, view);
            ggml_graph_clear(graph);
            ggml_build_forward_expand(graph, out);
            evaluate(ctx, graph, 4);
            if (count == 1) memcpy(ref[start], out->data, sizeof(ref[start]));
            else GGML_ASSERT(memcmp(&ref[start], out->data, ggml_nbytes(out)) == 0);
        }
    }
}
#endif

// Check both tokens against independently rounded scalar products.
// Uneven worker splits exercise chunks crossing stream boundaries.
static void check_streams(struct ggml_context *ctx) {
    enum { width = 257, streams = 3 };
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 2);
    struct ggml_tensor *skip = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, streams, 2);
    struct ggml_tensor *gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, streams, 2);
    struct ggml_tensor *inputs[] = { x, skip, gate };
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < ggml_nelements(inputs[k]); ++i) {
            ((float *) inputs[k]->data)[i] = sample();
        }
    }
    struct ggml_tensor *ref = ggml_dsv4_hc_post(ctx, x, skip, gate, NULL);
    struct ggml_tensor *out = ggml_dsv4_hc_post(ctx,
        ggml_view_1d(ctx, x, width, 0),
        ggml_view_2d(ctx, skip, width, streams, skip->nb[1], 0),
        ggml_view_1d(ctx, gate, streams, 0), NULL);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, out);
    evaluate(ctx, graph, 4);
    for (int i = 0; i < ggml_nelements(ref); ++i) {
        const int token = i / (width * streams);
        volatile float product = ((float *)x->data)[token * width + i % width] *
                                 ((float *)gate->data)[i / width];
        float expected = product + ((float *)skip->data)[i];
        GGML_ASSERT(((float *)ref->data)[i] == expected);
    }
    GGML_ASSERT(memcmp(out->data, ref->data, ggml_nbytes(out)) == 0);
}

static struct ggml_tensor *random_input(struct ggml_context *ctx, int width, int heads, int tokens) {
    struct ggml_tensor *x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, heads, tokens, 2);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *)x->data)[i] = sample();
    return x;
}

static void check_delta(int tokens, int replay, bool keep) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){8 * 1024 * 1024, NULL, false});
    struct ggml_tensor *n = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    const bool pending = replay >= 0;
    ((int32_t *)n->data)[0] = replay;
    ((int32_t *)n->data)[1] = 2 - replay;
    struct ggml_tensor *out = ggml_gated_delta_net_ext(ctx,
        random_input(ctx, 128, 2, tokens), random_input(ctx, 128, 2, tokens),
        random_input(ctx, 128, 4, tokens), random_input(ctx, 1, 4, tokens),
        random_input(ctx, 1, 4, tokens), random_input(ctx, 128, 128, 4),
        pending ? random_input(ctx, 128, 2, 2) : NULL,
        pending ? random_input(ctx, 128, 4, 2) : NULL,
        pending ? random_input(ctx, 1, 4, 4) : NULL, pending ? n : NULL, keep);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    struct ggml_cplan plan = ggml_graph_plan(graph, 4, NULL);
    plan.work_data = malloc(plan.work_size);
    void *ref = malloc(ggml_nbytes(out));
    GGML_ASSERT(plan.work_data && ref);
    plan.use_ref = true;
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    memcpy(ref, out->data, ggml_nbytes(out));
    memset(out->data, 0, ggml_nbytes(out));
    plan.use_ref = false;
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(memcmp(ref, out->data, ggml_nbytes(out)) == 0);
    free(ref);
    free(plan.work_data);
    ggml_free(ctx);
}

static void check_packing(void) {
#ifdef MINI_PACK_AVX512
    if (!MINI_PACK_AVX512) return;
    float row[256];
    unsigned char ref[8 * 18], packed[8 * 18];
    for (int i = 0; i < 1000; ++i) {
        for (int j = 0; j < 256; ++j) row[j] = sample();
        memset(row, 0, 32 * sizeof(float));
        // Equal magnitudes with opposite signs across the two halves.
        row[32 + i % 16] = i % 2 ? 0.75f : -0.75f;
        row[48 + i % 16] = -row[32 + i % 16];
        ggml_get_type_traits_cpu(GGML_TYPE_Q4_0)->from_float(row, ref, 256);
        mini_pack_q4(row, packed, 256);
        GGML_ASSERT(memcmp(ref, packed, sizeof(ref)) == 0);
    }
#endif
}

int main(void) {
    ggml_cpu_init();
    srand(2026);
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){96 * 1024 * 1024, NULL, false});
    for (int tokens = 1; tokens <= 2; ++tokens) {
        check_delta(tokens, -1, false);
        for (int replay = 0; replay <= 2; ++replay) {
            check_delta(tokens, replay, false);
            check_delta(tokens, replay, true);
        }
        for (int inputs = 1; inputs <= 8; inputs *= 8) {
            check_experts(GGML_TYPE_Q4_K, inputs, tokens);
            check_experts(GGML_TYPE_IQ3_S, inputs, tokens);
            check_experts(GGML_TYPE_IQ3_XXS, inputs, tokens);
        }
    }
    check_attention(ctx);
#ifdef MINI_VERIFY_FOUR
    check_compact_router(ctx);
    check_verification(ctx, GGML_TYPE_F32, 2048);
    check_verification(ctx, GGML_TYPE_Q4_0, 2048);
    check_verification(ctx, GGML_TYPE_Q4_0, 8192);
#endif
    check_streams(ctx);
    check_packing();
    ggml_free(ctx);
    puts("Decode comparisons passed");
}
