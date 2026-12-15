# The pinned CPU backend maps both GGUF shards. Reading every expert up
# front evicts useful pages on machines smaller than the model. Leave
# readahead to the OS and preserve the separate lazy embedding path.
function(qwen_replace file original replacement)
    set(path "${llama_cpp_SOURCE_DIR}/src/${file}")
    file(READ "${path}" source)
    string(FIND "${source}" "${replacement}" applied)
    if(applied EQUAL -1)
        string(REPLACE "${original}" "${replacement}" updated "${source}")
        if(updated STREQUAL source)
            message(FATAL_ERROR "Unexpected llama.cpp code in ${file}")
        endif()
        file(WRITE "${path}" "${updated}")
    endif()
endfunction()

qwen_replace(llama-model.cpp
    "ml.init_mappings(true, use_mlock"
    "ml.init_mappings(false, use_mlock")
qwen_replace(llama-mmap.cpp
    "if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL))"
    "if (prefetch && posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL))")

# CPU kernels and cache management in the pinned ggml source.
set(cpu "../ggml/src/ggml-cpu")
target_include_directories(ggml-cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/backend")

# Small verification batches need the same accumulation order as decode.
# Keep the normal prompt kernels when disabled and for larger batches.
option(MINI_VERIFY_FOUR "Use decode dot products for batches of up to four positions" ON)
qwen_replace("${cpu}/llamafile/sgemm.cpp" "    // only enable sgemm for prompt processing"
    [=[#ifdef MINI_VERIFY_FOUR
    if (n <= 4) return false;
#endif
    // only enable sgemm for prompt processing]=])
if(MINI_VERIFY_FOUR)
    set_property(SOURCE "${llama_cpp_SOURCE_DIR}/ggml/src/ggml-cpu/llamafile/sgemm.cpp"
        TARGET_DIRECTORY ggml-cpu APPEND PROPERTY COMPILE_DEFINITIONS MINI_VERIFY_FOUR)
endif()
qwen_replace("../ggml/src/ggml-backend.cpp" "#include <assert.h>"
    [=[#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <assert.h>]=])
qwen_replace("../ggml/src/ggml-backend.cpp" "    memset(buffer->context, value, buffer->size);"
    [=[#ifdef __linux__
    // Only owned allocations have private anonymous pages. Keep the two
    // partial pages intact outside the buffer, including allocator metadata.
    if (!value && buffer->size >= 1024*1024 && buffer->iface.free_buffer == ggml_backend_cpu_buffer_free_buffer) {
        const long page = sysconf(_SC_PAGESIZE);
        if (page > 0 && size_t(page) <= buffer->size) {
            char * data = static_cast<char *>(buffer->context);
            const size_t head = (page - uintptr_t(data) % page) % page;
            const size_t end = head + (buffer->size - head) / page * page;
            if (madvise(data + head, end - head, MADV_DONTNEED) == 0) {
                memset(data, 0, head);
                memset(data + end, 0, buffer->size - end);
                return;
            }
        }
    }
#endif
    memset(buffer->context, value, buffer->size);]=])

qwen_replace("${cpu}/ggml-cpu.c" "    // reset current_chunk"
    [=[    // Let different workers fault in independent expert matrices during
    // prefill. Keep the tiled path for groups of eight or more rows.
    const bool split = ids->ne[1] > 1 && n_as == 256 && !getenv("GGML_CPU_TILED_MM_FORCE");
    if (split) {
        if (ith == 0) {
            atomic_store_explicit(&params->threadpool->current_chunk, 0, memory_order_relaxed);
        }
        ggml_barrier(params->threadpool);
        const void * data = src1->type == vec_dot_type ? src1->data : params->wdata;
        const size_t stride = ggml_row_size(vec_dot_type, ne10);
        for (;;) {
            int expert = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
            if (expert >= n_as) {
                break;
            }
            if (matrix_row_counts[expert] && matrix_row_counts[expert] < 8) {
                ggml_compute_forward_mul_mat_id_one_chunk(
                    dst, src0, src1, ids, expert, 0, ne01, 0, matrix_row_counts[expert],
                    (const char *) src0->data + expert * nb02, matrix_rows, stride, src1_cont, data);
            }
        }
    }

    // reset current_chunk]=])
qwen_replace("${cpu}/ggml-cpu.c" "if (cne1 == 0)" "if (cne1 == 0 || (split && cne1 < 8))")

set(quants "${cpu}/arch/x86/quants.c")
qwen_replace("${quants}" "void ggml_vec_dot_iq3_xxs_q8_K("
    [=[#include "qwen_iq3.h"
void ggml_vec_dot_iq3_xxs_q8_K(]=])
qwen_replace("${quants}" [=[    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX2__)]=]
    [=[    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#ifdef QWEN_VBMI
    *s = qwen_iq3xxs(nb, x, y);
#elif defined(__AVX2__)]=])
qwen_replace("${quants}" [=[    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX2__)]=]
    [=[    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#ifdef QWEN_VBMI
    *s = qwen_iq3s(nb, x, y);
#elif defined(__AVX2__)]=])

# Replace the previous inline expert scheduler in existing build trees.
set(dispatch_anchor "    if (ith == 0) {\n        // initialize matrix_row_counts")
file(READ "${llama_cpp_SOURCE_DIR}/src/${cpu}/ggml-cpu.c" cpu_source)
string(FIND "${cpu_source}" "    if ((ids->ne[1] == 1 || ids->ne[1] == 2) && n_ids == 8 && n_as == 256" dispatch_start)
if(dispatch_start GREATER_EQUAL 0)
    string(FIND "${cpu_source}" "${dispatch_anchor}" dispatch_end)
    if(dispatch_end LESS_EQUAL dispatch_start)
        message(FATAL_ERROR "Unexpected ggml expert scheduler")
    endif()
    math(EXPR dispatch_size "${dispatch_end} - ${dispatch_start}")
    string(SUBSTRING "${cpu_source}" ${dispatch_start} ${dispatch_size} old_dispatch)
    qwen_replace("${cpu}/ggml-cpu.c" "${old_dispatch}" "#include \"qwen_experts.inc\"\n")
else()
    qwen_replace("${cpu}/ggml-cpu.c" "${dispatch_anchor}" "#include \"qwen_experts.inc\"\n${dispatch_anchor}")
endif()
unset(cpu_source)

qwen_replace("${cpu}/ops.cpp" "static void ggml_compute_forward_flash_attn_ext_f16("
    [=[#include "qwen_attention.h"
static void ggml_compute_forward_flash_attn_ext_f16(]=])
qwen_replace("${cpu}/ops.cpp" "    if (use_split_kv_path) {"
    [=[    if (qwen_attention(params, dst)) return;
    if (use_split_kv_path) {]=])

qwen_replace("${cpu}/ops.cpp" [=[    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0     = ir % n_embd;
        const int64_t idst   = (ir / n_embd) % hc;]=]
    [=[    // With identity mixing, traverse one contiguous stream at a time.
    // Hoist the stream index and gate load out of the embedding loop.
    if (!comb && x->type == GGML_TYPE_F32 &&
            nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float)) {
        for (int64_t start = ir0; start < ir1;) {
            const int64_t stream = start / n_embd;
            const int64_t token = stream / hc;
            const int64_t lane = stream % hc;
            const float * input = (const float *) ((const char *) x->data + token * nbx1);
            const int64_t end = MIN(ir1, (stream + 1) * n_embd);
            const float gate = *(const float *) ((const char *) post->data + lane * nbp0 + token * nbp1);
            const float * skip = (const float *) ((const char *) residual->data + lane * nbr1 + token * nbr2);
            float * out = (float *) ((char *) dst->data + lane * nbd1 + token * nbd2);
            // Round the product before addition, as in the general path.
            // A single expression can contract to FMA and change the logits.
            const int64_t lo = start - stream * n_embd;
            const int64_t hi = end - stream * n_embd;
            for (int64_t i = lo; i < hi; ++i) out[i] = input[i] * gate;
            for (int64_t i = lo; i < hi; ++i) out[i] += skip[i];
            start = end;
        }
        return;
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0     = ir % n_embd;
        const int64_t idst   = (ir / n_embd) % hc;]=])

if(MINI_VERIFY_FOUR)
    set_property(SOURCE "${llama_cpp_SOURCE_DIR}/ggml/src/ggml-cpu/ggml-cpu.c"
        TARGET_DIRECTORY ggml-cpu APPEND PROPERTY COMPILE_DEFINITIONS MINI_VERIFY_FOUR)
endif()
qwen_replace("${cpu}/ggml-cpu.c" "// apply the scale of a (src[2]) carried by ggml_mul_mat_ext"
    [=[#include "qwen_pair.h"
// apply the scale of a (src[2]) carried by ggml_mul_mat_ext]=])
qwen_replace("${cpu}/ggml-cpu.c" "    const int64_t nr1 = ne1 * ne2 * ne3;"
    [=[    const int64_t nr1 = ne1 * ne2 * ne3;
#ifdef MINI_PAIR_Q4
    if (!params->use_ref && nr1 == 2 && ne1 == 2 && src0->type == GGML_TYPE_Q4_0 &&
            src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ne00 <= MINI_PAIR_BLOCKS * QK4_0) {
        mini_pair_q4(params, dst);
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
#endif]=])

qwen_replace("${cpu}/ggml-cpu.c" "    const int64_t nr1 = ne1 * ne2 * ne3;"
    [=[#include "qwen_router.inc"
    const int64_t nr1 = ne1 * ne2 * ne3;]=])

# Limit only the NextN projection. Keep the public logits row stride intact.
set(mini_draft_vocab 32768)
set(draft_projection [=[    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    const int64_t vocab = model.output->ne[1];
    const int64_t count = std::min<int64_t>(vocab, @mini_draft_vocab@);
    ggml_tensor * head = ggml_view_2d(ctx0, model.output, model.output->ne[0], count, model.output->nb[1], 0);
    cur = build_lora_mm(head, cur);
    if (count < vocab) cur = ggml_pad(ctx0, cur, int(vocab - count), 0, 0, 0);]=])
string(CONFIGURE "${draft_projection}" draft_projection @ONLY)
qwen_replace("models/qwen4exp.cpp" [=[    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);]=] "${draft_projection}")

qwen_replace("${cpu}/ops.cpp" "static void ggml_compute_forward_gated_delta_net_one_chunk("
    [=[#include "qwen_delta.h"
static void ggml_compute_forward_gated_delta_net_one_chunk(]=])
qwen_replace("${cpu}/ops.cpp" "        memcpy(s_out, s_in, S_v * S_v * sizeof(float));"
    [=[#ifdef MINI_DELTA_128
        if (!params->use_ref && S_v == 128 && !kda && K == 1 && n_tokens <= 2 && n_pend <= 2) {
            mini_delta_step steps[4];
            const int replay = src_pk ? ((const int32_t *)src_n_rep->data)[iv3] : 0;
            GGML_ASSERT(replay >= 0 && replay <= n_pend);
            auto at = [](const ggml_tensor *x, int64_t head, int64_t t, int64_t seq) {
                return (const float *)((const char *)x->data + seq*x->nb[3] + t*x->nb[2] + head*x->nb[1]);
            };
            for (int t = 0; t < replay; ++t) {
                steps[t] = {at(src_pk, ik1, t, iv3), at(src_pv, iv1, t, iv3), nullptr,
                            expf(*at(src_pgb, iv1, t, iv3)), *at(src_pgb, iv1, n_pend + t, iv3)};
            }
            for (int t = 0; t < n_tokens; ++t) {
                steps[replay+t] = {at(src_k, ik1, t, ik3), at(src_v, iv1, t, iv3), at(src_q, iq1, t, iq3),
                                   expf(*at(src_g, iv1, t, iv3)), *at(src_beta, iv1, t, iv3)};
            }
            mini_delta_rows(steps, replay, replay + n_tokens, s_in,
                            state_out_base + (iv3 * H + iv1) * S_v * S_v, keep ? replay : replay + n_tokens,
                            attn_out_base + (iv3 * n_tokens * H + iv1) * S_v, H * S_v, scale);
            continue;
        }
#endif
        memcpy(s_out, s_in, S_v * S_v * sizeof(float));]=])

qwen_replace("${quants}" [=[    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined __AVX2__]=]
    [=[    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#ifdef QWEN_VBMI
    *s = qwen_iq4xs(nb, x, y);
#elif defined __AVX2__]=])
