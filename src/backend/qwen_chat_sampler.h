#ifndef MINI_QWEN_CHAT_SAMPLER_H
#define MINI_QWEN_CHAT_SAMPLER_H

#include "llama.h"

enum { PENALTY_WINDOW = 64 };

struct llama_sampler *mini_chat_sampler_init(const struct llama_vocab *vocab, uint32_t seed, bool greedy);
llama_token mini_chat_sampler_sample(struct llama_sampler *chain, struct llama_context *ctx, int32_t index);

llama_token mini_draft_pick(struct llama_sampler *chain, const float *scores, int count, float margin);

#endif
