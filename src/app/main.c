#define _POSIX_C_SOURCE 200809L
#include "engine_module.h"
#include "model_preference.h"
#include "options.h"
#include "terminal_io.h"

#ifdef MINI_TERMINAL_UI
#include "terminal_chat.h"
#endif

#include <locale.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static atomic_bool cancel;
_Static_assert(ATOMIC_BOOL_LOCK_FREE == 2, "The SIGINT cancellation flag must be lock-free.");

static void interrupt(int signal)
{
    (void)signal;
    atomic_store_explicit(&cancel, true, memory_order_relaxed);
}

static int run_lines(MiniOptions options, MiniModelPreference *preference)
{
    struct sigaction action = { .sa_handler = interrupt };
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, NULL);

    const bool interactive = isatty(STDIN_FILENO);
    char *line = NULL;
    size_t capacity = 0;
    MiniEngine *engine = NULL;
    char *loaded_model = NULL;
    int status = 0;
    while (!atomic_load_explicit(&cancel, memory_order_relaxed)) {
        const char *default_model = mini_preferred_model(preference);
        if (interactive) {
            fputs(engine || default_model ? "> " : "/model <GGUF path> > ", stderr);
        }
        if (getline(&line, &capacity, stdin) < 0) {
            status = status || ferror(stdin);
            break;
        }
        if (atomic_load_explicit(&cancel, memory_order_relaxed)) {
            break;
        }
        char *question = mini_trim_line(line);
        if (!*question) {
            continue;
        }
        if (!strcmp(question, "/quit")) {
            break;
        }
        if (!strcmp(question, "/help")) {
            fputs("/model [path]   /new   /status   /unload   /quit   Ctrl+C to exit\n", stderr);
            const char *model = engine ? loaded_model : default_model;
            if (model) {
                fprintf(stderr, "%s GGUF: %s\n", engine ? "Loaded" : "Default", model);
            } else {
                fputs("No default GGUF configured.\n", stderr);
            }
            continue;
        }
        if (!strcmp(question, "/status")) {
            char details[128];
            mini_format_status(details, sizeof(details), mini_status(engine));
            if (engine) {
                fprintf(stderr, "Model %s\n", loaded_model);
            }
            fprintf(stderr, "%s | RAM %.1f MiB\n", details, mini_resources().rss_mib);
            continue;
        }
        if (!strcmp(question, "/unload")) {
            mini_close(engine);
            mini_unload_engine();
            engine = NULL;
            free(loaded_model);
            loaded_model = NULL;
            fputs("No model loaded.\n", stderr);
            continue;
        }
        if (!strcmp(question, "/new")) {
            if (engine) {
                mini_reset(engine);
            }
            continue;
        }

        const char *path = mini_model_argument(question);
        if (!path && !engine && !default_model && mini_model_file_readable(question)) {
            path = question;
        }
        if (path || !engine) {
            options.model_path = path && *path ? path : default_model;
            if (!options.model_path) {
                fputs("Set MINI_MODEL or enter /model followed by a GGUF path.\n", stderr);
                status = 1;
                continue;
            }
            char *model = strdup(options.model_path);
            if (!model) {
                fputs("Insufficient memory to open the model.\n", stderr);
                status = 1;
                continue;
            }
            mini_close(engine);
            free(loaded_model);
            loaded_model = model;
            options.model_path = loaded_model;
            const char *error;
            engine = mini_open(&options, &cancel, &error);
            if (atomic_load_explicit(&cancel, memory_order_relaxed)) {
                break;
            }
            if (!engine) {
                fprintf(stderr, "%s (%s)\n", error, options.model_path);
                status = 1;
                continue;
            }
            if (path && *path && !mini_remember_model(preference, loaded_model)) {
                fputs("Could not save the model path.\n", stderr);
            }
            if (interactive) {
                fprintf(stderr, "Loaded %s\n", options.model_path);
            }
            if (path) {
                continue;
            }
        }

        const MiniResources before = mini_resources();
        const MiniResult result = mini_generate(engine, question, &cancel, mini_print_output, NULL);
        mini_report_stats(result.stats, mini_status(engine));
        if (atomic_load_explicit(&cancel, memory_order_relaxed)) {
            break;
        }
        const MiniResources after = mini_resources();
        fprintf(stderr, "RAM %.1f MiB | CPU %.0f %%\n", after.rss_mib, mini_cpu_percent(before, after));
        if (result.error) {
            status = 1;
            fprintf(stderr, "%s\n", result.error);
        } else if (result.status == MINI_LIMIT) {
            fputs("Response limit reached.\n", stderr);
        }
        if (result.context_reset) {
            fputs("Context reset.\n", stderr);
        }
    }
    free(line);
    mini_close(engine);
    free(loaded_model);
    return atomic_load_explicit(&cancel, memory_order_relaxed) ? 128 + SIGINT : status;
}

int main(int argc, char **argv)
{
    if (argc != 1) {
        fprintf(stderr, "Usage: %s\n", argv[0]);
        return 2;
    }
    MiniOptions options = {
        .context = mini_default_context(),
        .max_tokens = DEFAULT_MAX_TOKENS,
        .seed = UINT32_MAX,
    };
    MiniModelPreference preference = mini_model_preference();
    setlocale(LC_CTYPE, "");
    int status = -1;
#ifdef MINI_TERMINAL_UI
    const char *term = getenv("TERM");
    if (isatty(STDIN_FILENO) && isatty(STDOUT_FILENO) && term && *term && strcmp(term, "dumb")) {
        status = mini_terminal_chat(options, &preference);
    }
#endif
    if (status < 0) {
        status = run_lines(options, &preference);
    }
    mini_free_model_preference(&preference);
    return status;
}
