#ifndef MINI_ENGINE_MODULE_H
#define MINI_ENGINE_MODULE_H

#include "engine.h"

typedef struct {
    MiniEngine *(*open)(const MiniOptions *, atomic_bool *, const char **);
    void (*close)(MiniEngine *);
    void (*reset)(MiniEngine *);
    MiniEngineStatus (*status)(const MiniEngine *);
    MiniResult (*generate)(MiniEngine *, const char *, atomic_bool *, MiniOutput, void *);
} MiniEngineApi;

extern const MiniEngineApi mini_engine_api_v3;

typedef struct {
    MiniEngineApi base;
    MiniResult (*generate_grammar)(MiniEngine *, const char *, const char *, int, bool,
                                   atomic_bool *, MiniOutput, void *);
} MiniEngineApiV4;

extern const MiniEngineApiV4 mini_engine_api_v4;

// Optional extension for the terminal. Older modules still support chat.
typedef void (*MiniSetProgress)(MiniEngine *, MiniProgress, void *);
extern const MiniSetProgress mini_engine_progress;

// The terminal loader may release the module after closing its engine.
void mini_unload_engine(void);

#endif
