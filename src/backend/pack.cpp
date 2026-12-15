// The pinned llama.cpp exposes the tensor list in C++.
// Keep the original mmap intact and own the new storage until model teardown.
#include "llama-model.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "qwen_router.h"
#include "qwen_pack.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>

// Limit advice to whole pages inside a single allocation.
static void advise_pages(void *ptr, size_t size, int advice) {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return;
    const size_t head = (page - uintptr_t(ptr) % page) % page;
    if (size > head) {
        const size_t length = (size - head) / page * page;
        if (length) madvise(static_cast<char *>(ptr) + head, length, advice);
    }
}
#endif

struct Matrix {
    ggml_tensor *tensor;
    size_t stride;
    size_t offset;
};

extern "C" ggml_backend_buffer_t mini_pack_weights(llama_model *model, bool include_q6, int threads,
                                                    bool quiet, llama_progress_callback progress, void *data) try {
    const auto start = std::chrono::steady_clock::now();
    std::vector<Matrix> matrices;
    const auto cpu = ggml_backend_cpu_buffer_type();
    const size_t alignment = ggml_backend_buft_get_alignment(cpu);
    size_t size = 0, before = 0, after = 0, max_cols = 0;
    for (const auto &entry : model->tensors_by_name) {
        // Keep the optional NextN layer in its original format.
        if (entry.first.compare(0, 7, "blk.40.") == 0) continue;
        auto *t = entry.second;
        if (t->type != GGML_TYPE_Q8_0 && !(include_q6 && t->type == GGML_TYPE_Q6_K)) continue;
        if (!ggml_is_matrix(t) || !ggml_is_contiguous(t) || t->view_src || !t->data) continue;
        const size_t stride = ggml_row_size(GGML_TYPE_Q4_0, t->ne[0]);
        size += (alignment - size % alignment) % alignment;
        matrices.push_back({t, stride, size});
        max_cols = std::max(max_cols, size_t(t->ne[0]));
        before += ggml_nbytes(t);
        size += stride * t->ne[1];
        after += stride * t->ne[1];
    }
    // Only the measured UD-IQ3_XXS layout has been validated for this conversion.
    if (matrices.size() != (include_q6 ? 413u : 382u) ||
        before != (include_q6 ? 2095177728u : 1058684928u)) return nullptr;
    std::vector<ggml_tensor *> routers;
#ifdef MINI_VERIFY_FOUR
    if (ggml_cpu_has_avx512()) {
        for (const auto &entry : model->tensors_by_name) {
            if (mini_router_eligible(entry.second)) routers.push_back(entry.second);
        }
    }
#endif
    const size_t router_base = size;
    size += routers.size() * 2048 * 256 * sizeof(uint16_t);
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(cpu, size));
    if (!buffer && !routers.empty()) {
        routers.clear();
        size = router_base;
        buffer.reset(ggml_backend_buft_alloc_buffer(cpu, size));
    }
    if (!buffer) return nullptr;
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto *base = static_cast<char *>(ggml_backend_buffer_get_base(buffer.get()));
#ifdef MADV_HUGEPAGE
    advise_pages(base, size, MADV_HUGEPAGE);
#endif
    auto pack = ggml_get_type_traits_cpu(GGML_TYPE_Q4_0)->from_float;
#ifdef MINI_PACK_AVX512
    if (MINI_PACK_AVX512) pack = mini_pack_q4;
#endif
    const int count = std::min(threads, 4);
    std::vector<float> scratch(max_cols * count);
    auto convert = [&](int worker) {
        float *row = scratch.data() + worker * max_cols;
        for (const auto &m : matrices) {
            if (!progress(0, data)) return;
            const auto *t = m.tensor;
            const auto unpack = ggml_get_type_traits(t->type)->to_float;
            for (int64_t r = t->ne[1] * worker / count; r < t->ne[1] * (worker + 1) / count; ++r) {
                unpack(static_cast<const char *>(t->data) + r * t->nb[1], row, t->ne[0]);
                pack(row, base + m.offset + r * m.stride, t->ne[0]);
            }
        }
    };
    std::vector<std::thread> workers;
    try {
        for (int i = 1; i < count; ++i) workers.emplace_back(convert, i);
    } catch (...) {
        for (auto &worker : workers) worker.join();
        return nullptr;
    }
    convert(0);
    for (auto &worker : workers) worker.join();

    if (!progress(0, data)) return nullptr;

    auto *compact = reinterpret_cast<uint16_t *>(base + router_base);
    for (auto *t : routers) {
        mini_pack_router(t, compact);
        compact += 2048 * 256;
    }
    // Publish only after every row is ready, before building the inference graph.
    for (const auto &m : matrices) {
        auto *t = m.tensor;
#ifdef MADV_COLD
        // Let Linux reclaim the original file pages ahead of active experts.
        advise_pages(t->data, ggml_nbytes(t), MADV_COLD);
#endif
        t->type = GGML_TYPE_Q4_0;
        t->data = base + m.offset;
        t->buffer = buffer.get();
        t->nb[0] = ggml_type_size(t->type);
        t->nb[1] = m.stride;
        t->nb[2] = t->nb[3] = m.stride * t->ne[1];
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (!quiet) std::fprintf(stderr, "Lossy Q4_0: %zu matrices, %zu -> %zu bytes, %.3f s before context setup\n",
                 matrices.size(), before, after, seconds);
    return buffer.release();
} catch (...) {
    return nullptr;
}
