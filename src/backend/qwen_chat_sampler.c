#include "qwen_chat_sampler.h"

#include <math.h>
#include <stdlib.h>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

enum {
    TOP_K = 50,
    SHORTLIST_SIZE = TOP_K + PENALTY_WINDOW,
    HEAP_SIZE = SHORTLIST_SIZE + 1,
    PENALTIES = 0,
    TEMPERATURE = 2,
    DRAW = 3,
    STEP_COUNT = 4,
};

static void sift_down(llama_token_data *heap, size_t count, size_t root)
{
    const llama_token_data token = heap[root];
    for (size_t child = 2 * root + 1; child < count; child = 2 * root + 1) {
        if (child + 1 < count && heap[child + 1].logit < heap[child].logit) {
            ++child;
        }
        if (heap[child].logit >= token.logit) {
            break;
        }
        heap[root] = heap[child];
        root = child;
    }
    heap[root] = token;
}

static bool offer_logit(llama_token_data heap[HEAP_SIZE], llama_token id, float score)
{
    if (score <= heap[0].logit) {
        return true;
    }
    if (isnan(score)) {
        return false;
    }
    heap[0] = (llama_token_data){id, score, 0.0f};
    sift_down(heap, HEAP_SIZE, 0);
    return true;
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2")))
static llama_token scan_logits_avx2(const float *logits, llama_token id, llama_token vocab_size,
                                  llama_token_data heap[HEAP_SIZE])
{
    for (; vocab_size - id >= 8; id += 8) {
        const __m256 scores = _mm256_loadu_ps(logits + id);
        const __m256 cutoff = _mm256_set1_ps(heap[0].logit);
        // The cutoff can only rise as tokens enter the heap. Include unordered
        // scores so that NaNs still cause the normal sampler fallback.
        unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(scores, cutoff, _CMP_NLE_UQ));
        for (; mask; mask &= mask - 1) {
            const llama_token token = id + __builtin_ctz(mask);
            if (!offer_logit(heap, token, logits[token])) {
                return -1;
            }
        }
    }
    return id;
}
#endif

static int descending_logit(const void *left, const void *right)
{
    const llama_token_data *a = left;
    const llama_token_data *b = right;
    return (a->logit < b->logit) - (a->logit > b->logit);
}

static bool shortlist_logits(struct llama_sampler *chain, const float *logits,
                             llama_token vocab_size, llama_token_data candidates[HEAP_SIZE])
{
    size_t count = 0;
    llama_token id = 0;
    for (; id < vocab_size && count < HEAP_SIZE; ++id) {
        const float score = logits[id];
        if (isnan(score)) {
            return false;
        }
        if (score > -INFINITY) {
            candidates[count++] = (llama_token_data){id, score, 0.0f};
        }
    }
    if (count < HEAP_SIZE) {
        return false;
    }

    for (size_t parent = HEAP_SIZE / 2; parent > 0; --parent) {
        sift_down(candidates, HEAP_SIZE, parent - 1);
    }
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("avx2")) {
        id = scan_logits_avx2(logits, id, vocab_size, candidates);
        if (id < 0) {
            return false;
        }
    }
#endif
    for (; id < vocab_size; ++id) {
        if (!offer_logit(candidates, id, logits[id])) {
            return false;
        }
    }

    // At most PENALTY_WINDOW logits can decrease. Keep the heap minimum
    // as the upper bound on discarded logits and apply penalties to the rest.
    const float best_discarded = candidates[0].logit;
    llama_token_data_array shortlisted = {candidates + 1, SHORTLIST_SIZE, -1, false};
    llama_sampler_apply(llama_sampler_chain_get(chain, PENALTIES), &shortlisted);
    qsort(shortlisted.data, shortlisted.size, sizeof(*shortlisted.data), descending_logit);
    if (candidates[TOP_K].logit <= best_discarded) {
        return false;
    }
    // The full top-k sampler has its own ordering for equal logits.
    for (size_t i = 1; i <= TOP_K; ++i) {
        if (candidates[i].logit == candidates[i + 1].logit) {
            return false;
        }
    }
    return true;
}

struct llama_sampler *mini_chat_sampler_init(const struct llama_vocab *vocab, uint32_t seed, bool greedy)
{
    struct llama_sampler_chain_params params = llama_sampler_chain_default_params();
    params.no_perf = true;
    struct llama_sampler *chain = llama_sampler_chain_init(params);
    if (greedy) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        return chain;
    }

    // The chat shortlist relies on the repeat penalty and history length.
    const int size = llama_vocab_n_tokens(vocab);
    llama_sampler_chain_add(chain, llama_sampler_init_penalties(size, PENALTY_WINDOW, 1.1f, 0.0f, 0.0f));
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(TOP_K));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(0.1f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    return chain;
}

llama_token mini_chat_sampler_sample(struct llama_sampler *chain, struct llama_context *ctx, int32_t index)
{
    if (llama_sampler_chain_n(chain) != STEP_COUNT) {
        return llama_sampler_sample(chain, ctx, index);
    }

    const float *logits = llama_get_logits_ith(ctx, index);
    const struct llama_vocab *vocab = llama_model_get_vocab(llama_get_model(ctx));
    llama_token_data candidates[HEAP_SIZE];
    if (!logits || !shortlist_logits(chain, logits, llama_vocab_n_tokens(vocab), candidates)) {
        return llama_sampler_sample(chain, ctx, index);
    }

    llama_token_data_array selected = {candidates + 1, TOP_K, -1, true};
    llama_sampler_apply(llama_sampler_chain_get(chain, TEMPERATURE), &selected);
    llama_sampler_apply(llama_sampler_chain_get(chain, DRAW), &selected);
    GGML_ASSERT(selected.selected >= 0 && (size_t)selected.selected < selected.size);
    const llama_token token = selected.data[selected.selected].id;
    llama_sampler_accept(chain, token);
    return token;
}

llama_token mini_draft_pick(struct llama_sampler *chain, const float *scores, int count, float margin)
{
    // Read the current penalty history without advancing the target RNG.
    llama_token_data candidates[HEAP_SIZE];
    if (llama_sampler_chain_n(chain) == STEP_COUNT && shortlist_logits(chain, scores, count, candidates)) {
        return candidates[1].logit - candidates[2].logit >= margin ? candidates[1].id : LLAMA_TOKEN_NULL;
    }
    int best = 0;
    float runner_up = -INFINITY;
    for (int i = 1; i < count; ++i) {
        if (scores[i] > scores[best]) {
            runner_up = scores[best];
            best = i;
        } else if (scores[i] > runner_up) {
            runner_up = scores[i];
        }
    }
    return scores[best] - runner_up >= margin ? best : LLAMA_TOKEN_NULL;
}
