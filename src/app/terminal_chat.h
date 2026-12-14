#pragma once

#include "engine.h"
#include "model_preference.h"

// Returns -1 if the terminal cannot be initialized.
int mini_terminal_chat(MiniOptions options, MiniModelPreference *preference);
