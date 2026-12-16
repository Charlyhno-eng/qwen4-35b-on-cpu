#define _POSIX_C_SOURCE 200809L
#include "engine_module.h"

#include <dlfcn.h>
#include <limits.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <stdio.h>
#include <string.h>
#include <unistd.h>

// The line reader and the interactive worker call the API serially.
// The terminal can unload the module after joining its worker.
static const MiniEngineApi *api;
static void *module_handle;

static bool load_engine(const char **error)
{
    static const char module[] = "qwen4-35b-on-cpu-engine.so";
    char path[PATH_MAX];
    const ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (length <= 0 || (size_t)length == sizeof(path) - 1) {
        *error = "Cannot locate the inference engine.";
        return false;
    }
    path[length] = '\0';
    char *name = strrchr(path, '/');
    if (!name || (size_t)(name + 1 - path) + sizeof(module) > sizeof(path)) {
        *error = "Cannot locate the inference engine.";
        return false;
    }
    strcpy(name + 1, module);

    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        *error = "Cannot open qwen4-35b-on-cpu-engine.so beside qwen4-35b-on-cpu.";
        return false;
    }
    api = dlsym(handle, "mini_engine_api_v3");
    if (!api) {
        dlclose(handle);
        *error = "Incompatible inference engine.";
        return false;
    }
    module_handle = handle;
    return true;
}

void mini_unload_engine(void)
{
    if (module_handle) {
        dlclose(module_handle);
        module_handle = NULL;
        api = NULL;
#ifdef __GLIBC__
        // The module's static tables are freed by dlclose(), after mini_close().
        malloc_trim(0);
#endif
    }
}

MiniEngine *mini_open(const MiniOptions *options, atomic_bool *cancel, const char **error)
{
    if (!api && !load_engine(error)) {
        return NULL;
    }
    MiniEngine *engine = api->open(options, cancel, error);
    if (!engine) {
        // Keep the diagnostic valid after releasing the failed load's module.
        static char diagnostic[128];
        snprintf(diagnostic, sizeof(diagnostic), "%s", *error);
        *error = diagnostic;
        mini_unload_engine();
    }
    return engine;
}

void mini_close(MiniEngine *engine)
{
    if (engine) {
        api->close(engine);
    }
}

MiniEngineStatus mini_status(const MiniEngine *engine)
{
    return engine ? api->status(engine) : (MiniEngineStatus){0};
}

void mini_reset(MiniEngine *engine)
{
    api->reset(engine);
}

MiniResult mini_generate(MiniEngine *engine, const char *question, atomic_bool *cancel,
                         MiniOutput output, void *data)
{
    return api->generate(engine, question, cancel, output, data);
}

void mini_set_progress(MiniEngine *engine, MiniProgress progress, void *data)
{
    const MiniSetProgress *set = dlsym(module_handle, "mini_engine_progress");
    if (set) (*set)(engine, progress, data);
}
