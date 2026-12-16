#ifdef __linux__
#define _GNU_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include "engine.h"
#include "app/options.h"
#include "backend/qwen_chat_sampler.h"

#include <ggml-cpu.h>
#include <ggml-backend.h>
#include <llama.h>
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifdef __linux__
#include <limits.h>
#include <sched.h>
#endif

enum {
    PREFILL_BATCH = 512,
    FRAME_SIZE = 32, SYSTEM_SIZE = 128, DEFAULT_THREAD_CAP = 4,
    THINK_LIMIT = 256,
    CHAT_SEQUENCE = 0, GENERATION_SEQUENCE = 1,
};

static const char system_message[] =
    "<|im_start|>system\n"
    "Reasoning effort is set to off.<|im_end|>\n"
    "<|im_start|>system\n"
    "Respond in the language of the latest user message, even if it contains foreign terms. "
    "French questions get French answers, Spanish questions get Spanish answers, and so on. "
    "Follow explicit requests for a different language. "
    "Give complete, accurate answers. "
    "Develop complex answers in Markdown. Keep simple answers brief. Follow the requested length. "
    "Read typos in context. Acknowledge receipt briefly when asked.<|im_end|>\n";

struct MiniPacked;
void mini_free_packed(struct MiniPacked *packed);
struct MiniPacked *mini_pack_weights(struct llama_model *model, bool include_q6, int threads,
                                        const char *path, bool quiet, llama_progress_callback progress, void *data);

struct MiniEngine {
    struct MiniPacked *packed;
    struct llama_model *model;
    struct llama_context *context;
    struct llama_context *draft;
    bool benchmark;
    MiniProgress progress;
    void *progress_data;
    struct llama_batch_ext *draft_batch;
    struct llama_batch_ext *batch;
    const struct llama_vocab *vocab;
    struct llama_sampler *sampler;
    struct ggml_threadpool *pool;
    llama_token *prompt;
    llama_token *answer;
    // Complete visible turns only, independent of temporary reasoning states.
    llama_token history[PREFILL_BATCH];
    int starts[16];
    int turns;
    int history_count;
    llama_token system[SYSTEM_SIZE];
    llama_token start[FRAME_SIZE];
    llama_token turn[FRAME_SIZE];
    llama_token end[FRAME_SIZE];
    llama_token recent[PENALTY_WINDOW];
    llama_token think_start;
    llama_token think_end;
    int system_count;
    int start_count;
    int turn_count;
    int end_count;
    int pending_answer_count;
    int streaming_position; // Includes temporary reasoning while the output callback runs.
    int capacity;
    int position;
    int max_tokens;
    int threads;
};

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1000000000.0;
}

#ifdef __linux__
static char *current_group(char line[PATH_MAX])
{
    FILE *groups = fopen("/proc/thread-self/cgroup", "r");
    if (!groups) {
        return NULL;
    }
    char *group = NULL;
    while (fgets(line, PATH_MAX, groups)) {
        if (strncmp(line, "0::/", 4) == 0) {
            char *end = strchr(line, '\n');
            if (end) {
                *end = '\0';
                group = line + 3;
            }
            break;
        }
    }
    fclose(groups);
    if (!group || (strncmp(group, "/..", 3) == 0 && (group[3] == '/' || group[3] == '\0'))) {
        return NULL;
    }
    return group;
}

static int quota_threads(int limit)
{
    char line[PATH_MAX];
    char *group = current_group(line);
    if (!group || limit == 1) return limit;
    if (group[1] == '\0') {
        group[0] = '\0';
    }

    // An ancestor's bandwidth limit applies even when the leaf has no cpu.max.
    for (;;) {
        char path[PATH_MAX];
        const int length = snprintf(path, sizeof(path), "/sys/fs/cgroup%s/cpu.max", group);
        if (length > 0 && (size_t)length < sizeof(path)) {
            FILE *cpu = fopen(path, "r");
            if (cpu) {
                unsigned long long quota, period;
                if (fscanf(cpu, "%llu %llu", &quota, &period) == 2 && period) {
                    // Prefer whole cores to workers that spend part of each period throttled.
                    const unsigned long long cores = quota / period;
                    if (cores < (unsigned)limit) {
                        limit = cores ? (int)cores : 1;
                    }
                }
                fclose(cpu);
            }
        }
        char *parent = strrchr(group, '/');
        if (!parent || limit == 1) {
            return limit;
        }
        *parent = '\0';
    }
}
#endif

static int auto_threads(void)
{
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __linux__
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        cpus = CPU_COUNT(&allowed);
    }
#endif
    if (cpus <= 0) {
        return 1;
    }
    int cap = DEFAULT_THREAD_CAP;
#ifdef __linux__
    // Count physical cores in the allowed CPU set, including partial SMT sets.
    cpu_set_t seen;
    CPU_ZERO(&seen);
    int cores = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed) || CPU_ISSET(cpu, &seen)) continue;
        char path[128], siblings[4096];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        FILE *file = fopen(path, "r");
        if (!file) { cores = 0; break; }
        bool ok = fgets(siblings, sizeof(siblings), file) != NULL;
        fclose(file);
        if (!ok) { cores = 0; break; }
        ++cores;
        char *p = siblings;
        while (isdigit((unsigned char)*p)) {
            long lo = strtol(p, &p, 10), hi = lo;
            if (*p == '-') { ++p; hi = strtol(p, &p, 10); }
            for (long i = lo; i <= hi && i < CPU_SETSIZE; ++i) CPU_SET(i, &seen);
            if (*p != ',') break;
            ++p;
        }
    }
    if (cores) cap = cores < 8 ? cores : 8;
#endif
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && __GNUC__ >= 11 && !defined(__clang__)
    // Five workers won both decode comparisons on four-core Tiger Lake.
    if (cpus == 8 && __builtin_cpu_is("tigerlake")) cap = 5;
#endif
    const int limit = cpus < cap ? (int)cpus : cap;
#ifdef __linux__
    return quota_threads(limit);
#else
    return limit;
#endif
}

static void log_error(enum ggml_log_level level, const char *text, void *data)
{
    if (data && level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, data);
    }
}

static bool continue_loading(float progress, void *data)
{
    (void)progress;
    return !atomic_load_explicit((atomic_bool *)data, memory_order_relaxed);
}

static bool init_chatml(MiniEngine *engine)
{
    const char *chat = llama_model_chat_template(engine->model, NULL);
    char arch[32], experts[16];
    if (llama_model_meta_val_str(engine->model, "general.architecture", arch, sizeof(arch)) < 0 ||
        strcmp(arch, "qwen4exp") || llama_model_n_layer(engine->model) != 40 ||
        llama_model_meta_val_str(engine->model, "qwen4exp.expert_count", experts, sizeof(experts)) < 0 ||
        strcmp(experts, "256") || !chat || !strstr(chat, "Reasoning effort is set to ") ||
        !strstr(chat, "<|im_start|>")) {
        return false;
    }

    const char start[] = "<|im_start|>user\n";
    const char turn[] = "<|im_end|>\n<|im_start|>assistant\n";
    const char end[] = "<|im_end|>\n";
    const struct llama_vocab *vocab = engine->vocab;
    engine->system_count = llama_tokenize(vocab, system_message, sizeof(system_message) - 1,
                                          engine->system, SYSTEM_SIZE, false, true);
    engine->start_count = llama_tokenize(vocab, start, sizeof(start) - 1,
                                         engine->start, FRAME_SIZE, false, true);
    engine->turn_count = llama_tokenize(vocab, turn, sizeof(turn) - 1,
                                        engine->turn, FRAME_SIZE - 2, false, true);
    engine->end_count = llama_tokenize(vocab, end, sizeof(end) - 1,
                                       engine->end, FRAME_SIZE, false, true);
    if (engine->system_count <= 0 ||
        engine->start_count <= 0 || engine->turn_count <= 0 || engine->end_count <= 0 ||
        !llama_vocab_is_eog(vocab, engine->end[0])) {
        return false;
    }
    if (llama_tokenize(vocab, "<think>", 7, &engine->think_start, 1, false, true) != 1 ||
        llama_tokenize(vocab, "</think>", 8, &engine->think_end, 1, false, true) != 1) {
        return false;
    }
    // Qwen4 closes the reasoning block in the prompt when effort is off.
    engine->turn[engine->turn_count++] = engine->think_start;
    engine->turn[engine->turn_count++] = engine->think_end;
    return true;
}

// Estimate headroom before touching the model or allocating private weights.
static unsigned long long available_mib(void)
{
    unsigned long long bytes = UINT64_MAX;
#ifdef __linux__
    FILE *info = fopen("/proc/meminfo", "r");
    char line[PATH_MAX];
    if (info) {
        unsigned long long kb;
        while (fgets(line, sizeof(line), info)) {
            if (sscanf(line, "MemAvailable: %llu", &kb) == 1) {
                bytes = kb * 1024;
                break;
            }
        }
        fclose(info);
    }
    for (char *group = current_group(line); group;) {
        char path[PATH_MAX];
        int n = snprintf(path, sizeof(path), "/sys/fs/cgroup%s/memory.max", group);
        if (n > 0 && (size_t)n < sizeof(path)) {
            FILE *file = fopen(path, "r");
            unsigned long long limit, used;
            bool finite = file && fscanf(file, "%llu", &limit) == 1;
            if (file) fclose(file);
            if (finite) {
                snprintf(path, sizeof(path), "/sys/fs/cgroup%s/memory.current", group);
                file = fopen(path, "r");
                if (file && fscanf(file, "%llu", &used) == 1) {
                    unsigned long long free_bytes = limit > used ? limit - used : 0;
                    if (free_bytes < bytes) bytes = free_bytes;
                }
                if (file) fclose(file);
            }
        }
        char *parent = strrchr(group, '/');
        if (!parent) break;
        *parent = 0;
    }
#endif
    return bytes >> 20;
}

enum WeightMode { ORIGINAL, PACK_Q8, PACK_Q8_Q6, AUTO_Q4 };

static MiniEngine *open_engine(const MiniOptions *options, atomic_bool *cancel,
                               const char **error, enum WeightMode mode, bool mtp)
{
#ifndef MINI_VERIFY_FOUR
    if (mtp) {
        *error = "NextN verification requires a build with -DMINI_VERIFY_FOUR=ON.";
        return NULL;
    }
#endif
    MiniEngine *engine = calloc(1, sizeof(*engine));
    if (!engine) {
        *error = "Insufficient memory to start.";
        return NULL;
    }

    llama_log_set(log_error, options->quiet_backend ? NULL : stderr);
    llama_backend_init();
    struct llama_model_params model = llama_model_default_params();
    model.load_mtp = mtp;
    model.n_gpu_layers = 0;
    model.load_mode = LLAMA_LOAD_MODE_MMAP;
    model.use_extra_bufts = false;
    model.progress_callback = continue_loading;
    model.progress_callback_user_data = cancel;
    engine->model = llama_model_load_from_file(options->model_path, model);
    *error = "Could not load the GGUF file.";
    if (!engine->model) {
        goto failed;
    }

    // Chat can also open GGUFs that omit the optional draft layer.
    if (mode == AUTO_Q4 && llama_model_n_layer_nextn(engine->model) != 1) mtp = false;
    engine->vocab = llama_model_get_vocab(engine->model);
    *error = "A Qwen4-35B-A3B GGUF with a compatible chat template is required.";
    if (!init_chatml(engine)) {
        goto failed;
    }

    const int threads = options->threads ? options->threads : auto_threads();
    engine->threads = threads;
    engine->benchmark = mode != AUTO_Q4;
    if (mode != ORIGINAL) {
        engine->packed = mini_pack_weights(engine->model, mode != PACK_Q8, threads,
                                           options->model_path, options->quiet_backend, continue_loading, cancel);
        // Packing publishes all matrices together. Chat can safely use the
        // original mapping on other layouts or allocation failure.
        if (!engine->packed && (mode != AUTO_Q4 || !continue_loading(0, cancel))) {
            *error = "Could not pack Qwen4 UD-IQ3_XXS weights.";
            goto failed;
        }
    }
    struct llama_context_params context = llama_context_default_params();
    context.n_ctx = (uint32_t)options->context;
    // Larger prompt batches amortize weight reads across more prompt tokens.
    context.n_batch = PREFILL_BATCH;
    context.n_ubatch = context.n_batch;
    // Share the prompt between the chat and its temporary generation sequence.
    context.n_seq_max = 2;
    context.kv_unified = true;
    context.n_outputs_max_per_seq = 1;
    context.n_outputs_max = context.n_seq_max;
    if (mtp) {
        context.n_rs_seq = 1;
        context.n_outputs_max_per_seq = 2;
        context.n_outputs_max = 4;
    }
    context.no_perf = true;
    context.n_threads = threads;
    context.n_threads_batch = threads;
    engine->context = llama_init_from_model(engine->model, context);
    *error = "Could not allocate the model context.";
    if (!engine->context) {
        goto context_failed;
    }
    engine->batch = llama_batch_ext_init(engine->context);
    if (!engine->batch) {
        goto context_failed;
    }
    struct ggml_threadpool_params pool = ggml_threadpool_params_default(threads);
    pool.poll = 0;
    engine->pool = ggml_threadpool_new(&pool);
    if (!engine->pool) {
        goto context_failed;
    }
    llama_attach_threadpool(engine->context, engine->pool, NULL);

    if (mtp) {
        *error = "Could not initialize NextN verification.";
        if (llama_model_n_layer_nextn(engine->model) != 1 || llama_n_rs_seq(engine->context) < 1) goto context_failed;
        llama_set_embeddings_nextn(engine->context, true, false);
        context.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        context.n_seq_max = 1;
        context.n_rs_seq = 0;
        context.ctx_other = engine->context;
        engine->draft = llama_init_from_model(engine->model, context);
        if (!engine->draft) goto context_failed;
        llama_attach_threadpool(engine->draft, engine->pool, NULL);
        engine->draft_batch = llama_batch_ext_init(engine->draft);
        if (!engine->draft_batch) goto context_failed;
        *error = "Insufficient memory to start.";
    }

    // The backend can round its allocation up. Keep the requested user budget.
    engine->capacity = options->context;
    const uint32_t allocated = llama_n_ctx_seq(engine->context);
    if (allocated < (uint32_t)engine->capacity) {
        engine->capacity = (int)allocated;
    }
    engine->max_tokens = options->max_tokens < engine->capacity ? options->max_tokens : engine->capacity;
    engine->prompt = malloc(sizeof(*engine->prompt) * (size_t)engine->capacity);
    engine->answer = malloc(sizeof(*engine->answer) * (size_t)(engine->max_tokens + 1));
    if (!engine->prompt || !engine->answer) {
        goto failed;
    }
    engine->sampler = mini_chat_sampler_init(engine->vocab, options->seed, options->greedy);
    return engine;

context_failed:
    // Rebuild both contexts because the main one reserves NextN state too.
    if (mtp && mode == AUTO_Q4 && continue_loading(0, cancel)) {
        mini_close(engine);
        return open_engine(options, cancel, error, mode, false);
    }
failed:
    mini_close(engine);
    return NULL;
}

MiniEngine *mini_open(const MiniOptions *options, atomic_bool *cancel, const char **error)
{
#ifdef MINI_VERIFY_FOUR
    const char *setting = getenv("MINI_MTP");
    const bool mtp = !setting || !*setting || !strcmp(setting, "1");
#else
    const bool mtp = false;
#endif
    MiniOptions resolved = *options;
    const unsigned long long mib = available_mib();
    if (!resolved.context) {
        resolved.context = mib < 4096 ? 4096 : mib < 8192 ? 8192 :
                           mib < 12288 ? 16384 : DEFAULT_CHAT_CONTEXT;
    }
#ifdef MINI_VERIFY_FOUR
    if ((!setting || !*setting) && mib < 8192) {
        return open_engine(&resolved, cancel, error, AUTO_Q4, false);
    }
#endif
    return open_engine(&resolved, cancel, error, AUTO_Q4, mtp);
}

MiniEngine *mini_open_with_pack(const MiniOptions *options, atomic_bool *cancel,
                                const char **error, const char *pack, bool mtp)
{
    enum WeightMode mode = ORIGINAL;
    if (pack && *pack) {
        if (!strcmp(pack, "q8")) {
            mode = PACK_Q8;
        } else if (!strcmp(pack, "q8+q6")) {
            mode = PACK_Q8_Q6;
        } else {
            *error = "--pack-q4 must be q8 or q8+q6.";
            return NULL;
        }
    }
    return open_engine(options, cancel, error, mode, mtp);
}

void mini_close(MiniEngine *engine)
{
    if (!engine) {
        return;
    }
    free(engine->answer);
    free(engine->prompt);
    llama_sampler_free(engine->sampler);
    llama_batch_ext_free(engine->draft_batch);
    llama_free(engine->draft);
    llama_batch_ext_free(engine->batch);
    llama_free(engine->context);
    if (engine->pool) {
        ggml_threadpool_free(engine->pool);
    }
    llama_model_free(engine->model);
    mini_free_packed(engine->packed);
    llama_backend_free();
    free(engine);
#ifdef __GLIBC__
    // Return unused heap pages before this process opens another model.
    malloc_trim(0);
#endif
}

MiniEngineStatus mini_status(const MiniEngine *engine)
{
    if (!engine) {
        return (MiniEngineStatus){0};
    }
    return (MiniEngineStatus){
        .used_tokens = engine->streaming_position ? engine->streaming_position :
                       engine->position + engine->pending_answer_count,
        .context = engine->capacity,
        .threads = engine->threads,
    };
}

void mini_reset(MiniEngine *engine)
{
    llama_synchronize(engine->context);
    llama_memory_clear(llama_get_memory(engine->context), true);
    engine->turns = engine->history_count = 0;
    engine->position = 0;
    engine->streaming_position = 0;
    engine->pending_answer_count = 0;
}

static bool decode(MiniEngine *engine, llama_token *tokens, int count,
                   llama_seq_id sequence, int position, bool last_logits)
{
    struct llama_batch_ext *batch = engine->batch;
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const llama_pos pos = position + i;
        const int idx = llama_batch_ext_add_token(batch, sequence, tokens[i]);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, last_logits && (i == count - 1 ||
                (engine->draft && sequence == GENERATION_SEQUENCE)))) {
            return false;
        }
    }
    return llama_process(engine->context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
}

// Feed token i+1 with the residual of token i. Only the last row needs logits.
static bool draft_step(MiniEngine *engine, struct llama_context *source, int row,
                       const llama_token *tokens, int count, int position, llama_token *prediction)
{
    // Unmasked NextN states are contiguous. Synchronize once per target batch.
    const size_t width = (size_t)llama_model_n_embd_out(engine->model);
    float *states = llama_get_embeddings_nextn(source);
    if (!states) return false;
    struct llama_batch_ext *batch = engine->draft_batch;
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const llama_pos pos = position + i;
        const int idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        struct llama_embd state = {states + (size_t)(row + i) * width, 1, width};
        if (idx < 0 || !llama_batch_ext_set_embd_state(batch, idx, state) ||
            !llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, prediction && i == count - 1)) return false;
    }
    if (llama_process(engine->draft, LLAMA_PROCESS_TYPE_DECODE, batch)) return false;
    if (prediction) {
        const float *scores = llama_get_logits_ith(engine->draft, -1);
        if (!scores) return false;
        const int n = llama_vocab_n_tokens(engine->vocab);
        *prediction = mini_draft_pick(engine->sampler, scores, n < MINI_DRAFT_VOCAB ? n : MINI_DRAFT_VOCAB, 1.5f);
    }
    return true;
}

enum PrefillStatus { PREFILL_OK, PREFILL_STOPPED, PREFILL_FAILED };

static void remember(MiniEngine *engine, const llama_token *tokens, int count)
{
    const int start = count > PENALTY_WINDOW ? count - PENALTY_WINDOW : 0;
    for (int i = start; i < count; ++i) {
        engine->recent[(engine->position + i) % PENALTY_WINDOW] = tokens[i];
    }
    engine->position += count;
}

// Keep at most one batch for rebuilding the recurrent state after overflow.
static void save_turn(MiniEngine *engine, const llama_token *turn, int count, int answer_count)
{
    const int stored = count + answer_count + engine->end_count;
    if (stored > PREFILL_BATCH) {
        engine->turns = engine->history_count = 0;
        return;
    }
    const int slots = (int)(sizeof(engine->starts) / sizeof(engine->starts[0]));
    int first = engine->turns == slots ? 1 : 0;
    while (first < engine->turns &&
           engine->history_count - engine->starts[first] + stored > PREFILL_BATCH) ++first;
    if (first) {
        const int offset = first == engine->turns ? engine->history_count : engine->starts[first];
        engine->history_count -= offset;
        engine->turns -= first;
        memmove(engine->history, engine->history + offset, engine->history_count * sizeof(llama_token));
        for (int i = 0; i < engine->turns; ++i) engine->starts[i] = engine->starts[first + i] - offset;
    }
    engine->starts[engine->turns++] = engine->history_count;
    llama_token *dst = engine->history + engine->history_count;
    memcpy(dst, turn, count * sizeof(*dst));
    memcpy(dst + count, engine->answer, answer_count * sizeof(*dst));
    memcpy(dst + count + answer_count, engine->end, engine->end_count * sizeof(*dst));
    engine->history_count += stored;
}

void mini_set_progress(MiniEngine *engine, MiniProgress progress, void *data)
{
    engine->progress = progress;
    engine->progress_data = data;
}

static enum PrefillStatus commit(MiniEngine *engine, llama_token *tokens, int count,
                                 bool use_draft, atomic_bool *cancel)
{
    // Draft only from this turn's verified states. The target retains the
    // complete conversation, including any previous interrupted answer.
    if (use_draft) llama_memory_clear(llama_get_memory(engine->draft), false);
    const double started = engine->progress ? now() : 0;
    if (engine->progress) engine->progress(0, count, 0, engine->progress_data);
    const int batch_limit = (int)llama_n_ubatch(engine->context);
    for (int offset = 0; offset < count;) {
        if (atomic_load_explicit(cancel, memory_order_relaxed)) {
            return PREFILL_STOPPED;
        }
        const int left = count - offset;
        int batch_size = left < batch_limit ? left : batch_limit;
        const bool logits = left == batch_size;
        if (!decode(engine, tokens + offset, batch_size, CHAT_SEQUENCE, engine->position, logits)) {
            return PREFILL_FAILED;
        }
        // Shift across prefill chunks too. The first sampled token completes the final pair.
        const int pairs = batch_size - (int)logits;
        if (use_draft && pairs && !draft_step(engine, engine->context, 0, tokens + offset + 1,
                                                  pairs, offset, NULL)) return PREFILL_FAILED;
        remember(engine, tokens + offset, batch_size);
        offset += batch_size;
        if (engine->progress) {
            engine->progress(offset, count, now() - started, engine->progress_data);
        }
    }
    return PREFILL_OK;
}

static bool emit_token(MiniEngine *engine, llama_token token, MiniStats stats, MiniOutput output, void *data)
{
    char small[256];
    char *piece = small;
    int bytes = llama_token_to_piece(engine->vocab, token, piece, sizeof(small), 0, false);
    if (bytes < 0) {
        piece = malloc((size_t)-bytes);
        if (!piece) {
            return false;
        }
        bytes = llama_token_to_piece(engine->vocab, token, piece, -bytes, 0, false);
    }
    output(piece, bytes > 0 ? (size_t)bytes : 0, stats, data);
    if (piece != small) {
        free(piece);
    }
    return true;
}

typedef struct {
    struct llama_sampler *grammar;
    llama_token_data *candidates;
    llama_token *tokens;
    size_t count;
} GrammarSampling;

static llama_token best_scored_token(const float *logits, const llama_token *tokens, size_t count)
{
    llama_token best = LLAMA_TOKEN_NULL;
    float score = -INFINITY;
    for (size_t i = 0; i < count; ++i) {
        const llama_token id = tokens[i];
        if (logits[id] > score && isfinite(logits[id])) {
            best = id;
            score = logits[id];
        }
    }
    return best;
}

static llama_token best_grammar_token(GrammarSampling *sampling, const float *logits)
{
    const llama_token top = best_scored_token(logits, sampling->tokens, sampling->count);
    if (top == LLAMA_TOKEN_NULL) {
        return LLAMA_TOKEN_NULL;
    }

    // Test the highest score first to avoid decoding the other token pieces in the common case.
    llama_token_data candidate = {top, logits[top], 0.0f};
    llama_token_data_array candidates = {&candidate, 1, -1, false};
    llama_sampler_apply(sampling->grammar, &candidates);
    if (isfinite(candidate.logit)) {
        return top;
    }

    size_t count = 0;
    for (size_t i = 0; i < sampling->count; ++i) {
        const llama_token id = sampling->tokens[i];
        if (id != top && isfinite(logits[id])) {
            sampling->candidates[count++] = (llama_token_data){id, logits[id], 0.0f};
        }
    }
    candidates = (llama_token_data_array){sampling->candidates, count, -1, false};
    llama_sampler_apply(sampling->grammar, &candidates);
    llama_token best = LLAMA_TOKEN_NULL;
    float score = -INFINITY;
    for (size_t i = 0; i < candidates.size; ++i) {
        if (candidates.data[i].logit > score) {
            best = candidates.data[i].id;
            score = candidates.data[i].logit;
        }
    }
    return best;
}

static llama_token sample_grammar(MiniEngine *engine, GrammarSampling *sampling)
{
    // Wait for the output projection before checking the grammar.
    const float *logits = llama_get_logits_ith(engine->context, -1);
    if (!logits) {
        return LLAMA_TOKEN_NULL;
    }
    return best_grammar_token(sampling, logits);
}

static MiniResult generate(MiniEngine *engine, const char *question, atomic_bool *cancel,
                           MiniOutput output, void *data, int max_tokens, GrammarSampling *sampling)
{
    MiniResult result = {0};
    const double started = now();
    if (atomic_load_explicit(cancel, memory_order_relaxed)) {
        result.status = MINI_STOPPED;
        return result;
    }
    size_t length = strlen(question);
    result.error = "The question is too long for this context.";
    if (length > MINI_QUESTION_BYTES) {
        return result;
    }
    while (length && isspace((unsigned char)*question)) {
        ++question;
        --length;
    }
    while (length && isspace((unsigned char)question[length - 1])) {
        --length;
    }
    if (!length) {
        result.error = "Enter a question before sending.";
        return result;
    }

    const int user_start = engine->system_count;
    const int question_start = user_start + engine->start_count;
    const int room = engine->capacity - question_start - engine->turn_count - engine->end_count;
    if (room <= 0) {
        return result;
    }
    llama_token *prompt = engine->prompt;
    const int question_count = llama_tokenize(engine->vocab, question, (int)length,
                                              prompt + question_start, room, false, false);
    if (question_count <= 0) {
        return result;
    }
    const int turn_count = engine->start_count + question_count + engine->turn_count;
    const int previous_answer = engine->pending_answer_count + engine->end_count;
    const int reply_budget = engine->capacity / 8 < max_tokens ? engine->capacity / 8 : max_tokens;
    const int fresh_room = room - question_count + 1;
    const int reserve = reply_budget < fresh_room ? reply_budget : fresh_room;
    const int continued_position = engine->position + previous_answer + turn_count;
    const int continued_room = engine->capacity - continued_position - engine->end_count + 1;
    int replay = 0;
    if (engine->position && continued_room < reserve) {
        // Rebuild recurrent state from a bounded suffix of complete exchanges.
        int first = engine->turns;
        const int budget = fresh_room - reserve;
        while (first > 0) {
            const int length = engine->history_count - engine->starts[first - 1];
            if (length > budget) break;
            replay = length;
            --first;
        }
        const int retained = engine->turns - first;
        const int offset = engine->history_count - replay;
        mini_reset(engine);
        memmove(engine->history, engine->history + offset, (size_t)replay * sizeof(*prompt));
        for (int i = 0; i < retained; ++i) engine->starts[i] = engine->starts[first + i] - offset;
        engine->turns = retained;
        engine->history_count = replay;
        result.context_reset = true;
    }

    result.error = NULL;
    const int previous_position = engine->position;
    const int prefix_count = previous_position ? previous_answer : user_start + replay;
    memmove(prompt + prefix_count + engine->start_count, prompt + question_start,
            sizeof(*prompt) * (size_t)question_count);
    if (previous_position) {
        memcpy(prompt, engine->answer, sizeof(*prompt) * (size_t)engine->pending_answer_count);
        memcpy(prompt + engine->pending_answer_count, engine->end, sizeof(*prompt) * (size_t)engine->end_count);
    } else {
        memcpy(prompt, engine->system, sizeof(*prompt) * (size_t)user_start);
        memcpy(prompt + user_start, engine->history, sizeof(*prompt) * (size_t)replay);
    }
    memcpy(prompt + prefix_count, engine->start, sizeof(*prompt) * (size_t)engine->start_count);
    const int turn_start = prefix_count + engine->start_count + question_count;
    memcpy(prompt + turn_start, engine->turn, sizeof(*prompt) * (size_t)engine->turn_count);
    const int prompt_count = prefix_count + turn_count;
    int limit = engine->capacity - engine->position - prompt_count - engine->end_count + 1;
    if (limit > max_tokens) limit = max_tokens;
    // Paired verification needs two slots after the first sample.
    bool use_draft = engine->draft && !sampling && limit >= 3;
    const double prefill_start = engine->benchmark ? now() : 0;
    const enum PrefillStatus prefill = commit(engine, prompt, prompt_count, use_draft, cancel);
    if (prefill == PREFILL_FAILED) {
        goto decoding_failed;
    }
    if (prefill == PREFILL_STOPPED) {
        result.status = MINI_STOPPED;
        if (replay || engine->position != previous_position) {
            mini_reset(engine);
            result.context_reset = true;
        }
        return result;
    }

    int answer_count = 0;
    if (!sampling) {
        llama_sampler_reset(engine->sampler);
        const int recent_start = engine->position > PENALTY_WINDOW ? engine->position - PENALTY_WINDOW : 0;
        for (int i = recent_start; i < engine->position; ++i) {
            llama_sampler_accept(engine->sampler, engine->recent[i % PENALTY_WINDOW]);
        }
    }

    // Keep the prefill state available in case generation produces hidden reasoning.
    llama_synchronize(engine->context);
    const double prefill_seconds = engine->benchmark ? now() - prefill_start : 0;
    llama_memory_t memory = llama_get_memory(engine->context);
    llama_memory_seq_cp(memory, CHAT_SEQUENCE, GENERATION_SEQUENCE, -1, -1);
    int position = engine->position;
    llama_token input = LLAMA_TOKEN_NULL;
    bool thinking = false;
    bool has_reasoning = false;
    const int think_budget = limit / 2 < THINK_LIMIT ? limit / 2 : THINK_LIMIT;

    // One confirmed input, one proposal, and space for the next sampled token.
    // Only the target sampler advances the answer and its penalty history.
    llama_token window[3];
    int width = 0, used = 0, accepted = 0, rounds = 0;
    int attempts = 0, prior_matches = 0;
    int last_row = (prompt_count - 1) % (int)llama_n_ubatch(engine->context);
    double first_token = 0.0;
    result.status = MINI_LIMIT;
    while (result.stats.tokens < limit) {
        if (atomic_load_explicit(cancel, memory_order_relaxed)) {
            result.status = MINI_STOPPED;
            break;
        }
        int row = -1;
        if (input != LLAMA_TOKEN_NULL) {
            if (use_draft && used == width && limit - result.stats.tokens >= 2 && !has_reasoning) {
                // A rejected proposal never enters the draft cache. Feed the
                // accepted prefix and the target correction in one call.
                if (used) window[used] = input;
                const int count = used ? used : 1;
                if (!draft_step(engine, engine->context, used ? 0 : last_row,
                                used ? window + 1 : &input, count,
                                position - previous_position - count, &window[1])) goto decoding_failed;
                window[0] = input;
                width = window[1] == LLAMA_TOKEN_NULL ? 1 : 2;
                if (!decode(engine, window, width, GENERATION_SEQUENCE, position, true)) goto decoding_failed;
                used = 0;
                if (width == 2) ++rounds;
                ++attempts;
            }
            if (used < width) {
                row = used++;
            } else {
                if (!decode(engine, &input, 1, GENERATION_SEQUENCE, position, true)) goto decoding_failed;
            }
            ++position;
        }
        if (atomic_load_explicit(cancel, memory_order_relaxed)) {
            result.status = MINI_STOPPED;
            break;
        }

        if (thinking && result.stats.tokens >= think_budget) {
            // A forced closing token also takes a slot in the generation sequence.
            if (result.stats.tokens + 1 >= limit) {
                break;
            }
            --limit;
            input = engine->think_end;
            llama_sampler_accept(engine->sampler, input);
            thinking = false;
            continue;
        }
        const llama_token token = sampling ? sample_grammar(engine, sampling) :
            mini_chat_sampler_sample(engine->sampler, engine->context, row);
        if (used < width) {
            if (token == window[used] && token != engine->think_start && !llama_vocab_is_eog(engine->vocab, token)) {
                ++accepted;
            } else {
                if (!llama_memory_seq_rm(memory, GENERATION_SEQUENCE, position, -1)) goto decoding_failed;
                width = used;
            }
        }
        // Include low-confidence skips in the cost. Retry on the next prompt.
        if (use_draft && attempts == 16 && used == width) {
            if (accepted - prior_matches < 3) {
                use_draft = false;
                if (engine->benchmark) fprintf(stderr, "MTP paused at token %d\n", result.stats.tokens);
            }
            attempts = 0;
            prior_matches = accepted;
        }
        if (sampling) {
            if (token == LLAMA_TOKEN_NULL) {
                result.error = "No token satisfies the grammar.";
                break;
            }
            llama_sampler_accept(sampling->grammar, token);
        }
        if (llama_vocab_is_eog(engine->vocab, token)) {
            result.status = MINI_DONE;
            break;
        }
        input = token;

        const double sampled = now();
        if (++result.stats.tokens == 1) {
            first_token = sampled;
            result.stats.first_seconds = sampled - started;
        } else if (sampled > first_token) {
            result.stats.tokens_per_second = (result.stats.tokens - 1) / (sampled - first_token);
        }

        if (token == engine->think_start) {
            has_reasoning = true;
            thinking = true;
        } else if (token == engine->think_end) {
            has_reasoning = true;
            thinking = false;
        }
        engine->streaming_position = position + 1;
        if (thinking || token == engine->think_end) {
            output("", 0, result.stats, data);
        } else {
            engine->answer[answer_count++] = token;
            if (!emit_token(engine, token, result.stats, output, data)) {
                result.error = "Insufficient memory to display the response.";
                break;
            }
        }
    }
    llama_synchronize(engine->context);
    engine->streaming_position = 0;
    if (used < width && !llama_memory_seq_rm(memory, GENERATION_SEQUENCE, position, -1))
        goto decoding_failed;
    if (engine->benchmark) {
        fprintf(stderr, "Prefill %d tokens in %.3f s (%.2f tok/s)\n", prompt_count,
                prefill_seconds, prefill_seconds > 0 ? prompt_count / prefill_seconds : 0);
        if (engine->draft && !sampling) {
            fprintf(stderr, "MTP: %d/%d proposals accepted\n", accepted, rounds);
        }
    }
    save_turn(engine, prompt + prefix_count, turn_count, answer_count);
    const int decoded_reply = !has_reasoning ? position - engine->position : 0;

    if (decoded_reply > 0) {
        // Reuse decoded reply tokens. The last sampled token may still need decoding.
        if (!llama_memory_seq_rm(memory, CHAT_SEQUENCE, -1, -1)) {
            goto decoding_failed;
        }
        llama_memory_seq_cp(memory, GENERATION_SEQUENCE, CHAT_SEQUENCE, -1, -1);
        remember(engine, engine->answer, decoded_reply);
        answer_count -= decoded_reply;
        memmove(engine->answer, engine->answer + decoded_reply,
                sizeof(*engine->answer) * (size_t)answer_count);
    }
    if (!llama_memory_seq_rm(memory, GENERATION_SEQUENCE, -1, -1)) {
        goto decoding_failed;
    }
    engine->pending_answer_count = answer_count;
    return result;

decoding_failed:
    mini_reset(engine);
    result.context_reset = true;
    result.error = "The model failed while generating the response.";
    return result;
}

MiniResult mini_generate(MiniEngine *engine, const char *question, atomic_bool *cancel,
                         MiniOutput output, void *data)
{
    return generate(engine, question, cancel, output, data, engine->max_tokens, NULL);
}

MiniResult mini_generate_grammar(MiniEngine *engine, const char *question, const char *grammar,
                                int max_tokens, bool full_logits, atomic_bool *cancel,
                                MiniOutput output, void *data)
{
    (void)full_logits; // Retained for the native API. Qwen4 always scores the whole vocabulary.
    if (max_tokens < 0) {
        return (MiniResult){.error = "The token limit must be nonnegative."};
    }
    const int limit = max_tokens > 0 && max_tokens < engine->max_tokens ? max_tokens : engine->max_tokens;
    if (!grammar) {
        return generate(engine, question, cancel, output, data, limit, NULL);
    }
    if (atomic_load_explicit(cancel, memory_order_relaxed)) {
        return (MiniResult){.status = MINI_STOPPED};
    }

    struct llama_sampler *sampler = *grammar ? llama_sampler_init_grammar(engine->vocab, grammar, "root") : NULL;
    if (!sampler) {
        return (MiniResult){.error = "Could not initialize the GBNF grammar."};
    }
    const size_t size = (size_t)llama_vocab_n_tokens(engine->vocab);
    GrammarSampling sampling = {
        .grammar = sampler,
        .candidates = malloc(size * sizeof(*sampling.candidates)),
        .tokens = malloc(size * sizeof(*sampling.tokens)),
    };
    MiniResult result = {.error = "Insufficient memory for constrained generation."};
    if (!sampling.candidates || !sampling.tokens) {
        goto cleanup;
    }
    // Constrain the visible reply and let the grammar decide when EOG is legal.
    for (llama_token id = 0; (size_t)id < size; ++id) {
        if (id == engine->think_start || id == engine->think_end) {
            continue;
        }
        const enum llama_token_attr attr = llama_vocab_get_attr(engine->vocab, id);
        if (llama_vocab_is_eog(engine->vocab, id) ||
            !(attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN | LLAMA_TOKEN_ATTR_UNUSED))) {
            sampling.tokens[sampling.count++] = id;
        }
    }

    result = generate(engine, question, cancel, output, data, limit, &sampling);

cleanup:
    free(sampling.tokens);
    free(sampling.candidates);
    llama_sampler_free(sampler);
    return result;
}
