#pragma once

#include <stdlib.h>

enum { MIN_CONTEXT = 128, DEFAULT_CHAT_CONTEXT = 32000, MAX_CONTEXT = 32768, DEFAULT_MAX_TOKENS = 1024 };

static inline int mini_default_context(void)
{
    const char *setting = getenv("MINI_CONTEXT");
    if (setting && *setting >= '0' && *setting <= '9') {
        char *end;
        const long context = strtol(setting, &end, 10);
        if (*end == '\0' && context >= MIN_CONTEXT && context <= MAX_CONTEXT) {
            return (int)context;
        }
    }
    return 0; // Resolve available memory only when opening a model.
}
