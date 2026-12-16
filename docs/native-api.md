# Native C API

Include [engine.h](../src/engine.h) and link the CMake target `mini-engine` to call
`mini_generate_grammar` directly. Linux applications that load the engine at runtime
can open `qwen4-35b-on-cpu-engine.so` and look up `mini_engine_api_v4` using
[engine_module.h](../src/app/engine_module.h). The module also exports
`mini_engine_api_v3` for existing clients.

Call `mini_set_progress(engine, callback, data)` on an idle engine to track
prompt processing. The callback receives the processed and total input tokens,
elapsed seconds and your data pointer on the inference thread. It runs before
the first batch and after each completed batch. Keep the data valid until
you unregister with `mini_set_progress(engine, NULL, NULL)` or close the
engine. Dynamic clients can look up the optional `mini_engine_progress`
symbol as a `const MiniSetProgress *` and call through it if available.

`mini_generate_grammar(engine, prompt, grammar, max_tokens, full_logits, cancel, output, data)`
streams the reply through `output`. Pass `NULL` for the grammar to use the usual chat
sampler. A non-null grammar is a NUL-terminated GBNF string with a `root` rule.
Convert JSON Schema to GBNF in the client before making the call.

Constrained generation greedily selects the highest-scoring allowed reply token
among the tokens scored for that step. The grammar also governs whether generation
can end. The Qwen4 backend always scores the whole vocabulary. The
`full_logits` argument is reserved for API compatibility. The chat sampling options
`greedy` and `seed` apply to unconstrained generation.

Pass `0` for `max_tokens` to use the limit configured at open. A positive value can
lower that limit for one reply. Check `result.error` first. For constrained replies,
`MINI_DONE` means the grammar permitted the end-of-generation token and the model
selected it. `MINI_LIMIT` and `MINI_STOPPED` can leave a partial reply. Callback
chunks can split UTF-8 characters, so use the byte count and preserve the order of
the chunks.

Open the model once and serialize calls on the engine. Each request starts its
grammar from `root` and retains conversation history unless the context fills or
you call `reset`. On overflow, `context_reset` signals a rebuild which may
retain recent exchanges within a 512-token replay budget. Call `reset` between independent requests to clear the history and
keep the model loaded. To stop a request from another thread, set the atomic
cancellation flag. Keep the module loaded until you close the engine.

## Linux example

Save this example as `client.c`. It loads the standard engine module once and
reuses the model for a constrained request and an independent chat request.

```c
#include "app/engine_module.h"

#include <dlfcn.h>
#include <stdio.h>

static void print_chunk(const char *bytes, size_t length, MiniStats stats, void *data)
{
    (void)stats;
    (void)data;
    fwrite(bytes, 1, length, stdout);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }

    void *module = dlopen("./build/qwen4-35b-on-cpu-engine.so", RTLD_NOW | RTLD_LOCAL);
    if (!module) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    const MiniEngineApiV4 *api = dlsym(module, "mini_engine_api_v4");
    if (!api) {
        fprintf(stderr, "%s\n", dlerror());
        dlclose(module);
        return 1;
    }

    atomic_bool cancel = false;
    const MiniOptions options = {.model_path = argv[1], .context = 4096, .max_tokens = 128};
    const char *error;
    MiniEngine *engine = api->base.open(&options, &cancel, &error);
    if (!engine) {
        fprintf(stderr, "%s\n", error);
        dlclose(module);
        return 1;
    }

    const char *grammar = "root ::= \"{\\\"color\\\":\" (\"\\\"blue\\\"\" | \"\\\"green\\\"\") \"}\"";
    MiniResult result = api->generate_grammar(engine, "Name a color in a JSON object.", grammar,
                                              32, false, &cancel, print_chunk, NULL);
    putchar('\n');
    bool ok = !result.error && result.status == MINI_DONE;
    if (!ok) {
        fprintf(stderr, "%s\n", result.error ? result.error : "The JSON reply did not complete.");
    } else {
        api->base.reset(engine);
        result = api->generate_grammar(engine, "Why is the sky blue?", NULL,
                                       0, false, &cancel, print_chunk, NULL);
        putchar('\n');
        ok = !result.error;
        if (!ok) {
            fprintf(stderr, "%s\n", result.error);
        }
    }

    api->base.close(engine);
    dlclose(module);
    return ok ? 0 : 1;
}
```

From the repository root, build and run the example.

```sh
cmake -S . -B build
cmake --build build --target qwen4-35b-on-cpu-engine -j 4
cc -std=c11 -Isrc client.c -ldl -o /tmp/qwen4-35b-on-cpu-client
/tmp/qwen4-35b-on-cpu-client /path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
```
