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
