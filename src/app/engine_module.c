#include "engine_module.h"

#define MINI_ENGINE_BASE { \
    .open = mini_open, \
    .close = mini_close, \
    .reset = mini_reset, \
    .status = mini_status, \
    .generate = mini_generate, \
}

__attribute__((visibility("default")))
const MiniEngineApi mini_engine_api_v3 = MINI_ENGINE_BASE;

__attribute__((visibility("default")))
const MiniEngineApiV4 mini_engine_api_v4 = {
    .base = MINI_ENGINE_BASE,
    .generate_grammar = mini_generate_grammar,
};

__attribute__((visibility("default")))
const MiniSetProgress mini_engine_progress = mini_set_progress;
