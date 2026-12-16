#ifndef MINI_ENGINE_H
#define MINI_ENGINE_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { MINI_QUESTION_BYTES = 65536 };

typedef struct MiniEngine MiniEngine;

typedef struct {
    const char *model_path;
    int threads; // Zero selects a thread count for the available cores.
    int context; // Zero selects the chat budget at model load.
    int max_tokens;
    uint32_t seed;
    bool greedy;
    bool quiet_backend;
} MiniOptions;

typedef struct {
    int tokens;
    double tokens_per_second;
    double first_seconds;
} MiniStats;

typedef enum {
    MINI_DONE,
    MINI_LIMIT,
    MINI_STOPPED,
} MiniStatus;

typedef struct {
    MiniStatus status;
    MiniStats stats;
    bool context_reset;
    const char *error;
} MiniResult;

typedef struct {
    int used_tokens;
    int context;
    int threads;
    bool q8_cache; // Retained for the native API. The Qwen4 cache uses F16.
} MiniEngineStatus;

typedef void (*MiniOutput)(const char *bytes, size_t length, MiniStats stats, void *data);

MiniEngine *mini_open(const MiniOptions *options, atomic_bool *cancel, const char **error);
// Internal benchmark entry point. The module ABI uses mini_open.
MiniEngine *mini_open_with_pack(const MiniOptions *options, atomic_bool *cancel,
                                const char **error, const char *pack, bool mtp);
void mini_close(MiniEngine *engine);
// Called on the inference thread before prefill and after each completed batch.
typedef void (*MiniProgress)(int processed, int total, double seconds, void *data);
void mini_set_progress(MiniEngine *engine, MiniProgress progress, void *data);
MiniEngineStatus mini_status(const MiniEngine *engine);
void mini_reset(MiniEngine *engine);
MiniResult mini_generate(MiniEngine *engine, const char *question, atomic_bool *cancel,
                         MiniOutput output, void *data);

// NULL grammar uses the chat sampler. GBNF with a root rule uses constrained greedy sampling.
// Zero max_tokens uses the engine limit. full_logits is reserved for native API compatibility.
MiniResult mini_generate_grammar(MiniEngine *engine, const char *question, const char *grammar,
                                int max_tokens, bool full_logits, atomic_bool *cancel,
                                MiniOutput output, void *data);

#endif
