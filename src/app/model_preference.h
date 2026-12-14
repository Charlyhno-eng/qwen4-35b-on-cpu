#pragma once

#include <stdbool.h>

typedef struct {
    char *saved_path;
    const char *override;
    char *file;
} MiniModelPreference;

MiniModelPreference mini_model_preference(void);
const char *mini_preferred_model(const MiniModelPreference *preference);
bool mini_remember_model(MiniModelPreference *preference, const char *path);
bool mini_model_file_readable(const char *path);
void mini_free_model_preference(MiniModelPreference *preference);
