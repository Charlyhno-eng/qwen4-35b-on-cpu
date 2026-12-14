#define _POSIX_C_SOURCE 200809L
#include "terminal_io.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

void mini_print_output(const char *bytes, size_t length, MiniStats stats, void *data)
{
    (void)stats;
    (void)data;
    if (length) {
        fwrite(bytes, 1, length, stdout);
        fflush(stdout);
    }
}

void mini_report_stats(MiniStats stats, MiniEngineStatus status)
{
    if (stats.tokens) {
        fputc('\n', stdout);
        fflush(stdout);
        fprintf(stderr, "%d tokens | %.2f tok/s | first token %.2f s | Context %d/%d\n",
                stats.tokens, stats.tokens_per_second, stats.first_seconds,
                status.used_tokens, status.context);
    }
}

void mini_format_status(char *buffer, size_t size, MiniEngineStatus status)
{
    if (!status.context) {
        snprintf(buffer, size, "No model loaded.");
        return;
    }
    snprintf(buffer, size, "Context %d/%d tokens | %d threads | KV cache F16",
             status.used_tokens, status.context, status.threads);
}

static double seconds(clockid_t clock)
{
    struct timespec t;
    return clock_gettime(clock, &t) == 0 ? t.tv_sec + t.tv_nsec / 1e9 : 0.0;
}

MiniResources mini_resources(void)
{
    MiniResources sample = {
        .wall = seconds(CLOCK_MONOTONIC),
        .cpu = seconds(CLOCK_PROCESS_CPUTIME_ID),
    };
    FILE *statm = fopen("/proc/self/statm", "r");
    if (statm) {
        unsigned long pages;
        const long page_size = sysconf(_SC_PAGESIZE);
        if (page_size > 0 && fscanf(statm, "%*s %lu", &pages) == 1) {
            sample.rss_mib = (double)pages * page_size / (1024.0 * 1024.0);
        }
        fclose(statm);
    }
    return sample;
}

double mini_cpu_percent(MiniResources before, MiniResources after)
{
    return after.wall > before.wall ? 100.0 * (after.cpu - before.cpu) / (after.wall - before.wall) : 0.0;
}

char *mini_trim_line(char *line)
{
    while (isspace((unsigned char)*line)) {
        ++line;
    }
    size_t length = strlen(line);
    while (length && isspace((unsigned char)line[length - 1])) {
        line[--length] = '\0';
    }
    return line;
}

const char *mini_model_argument(const char *line)
{
    if (strncmp(line, "/model", 6) || (line[6] && !isspace((unsigned char)line[6]))) {
        return NULL;
    }
    line += 6;
    while (isspace((unsigned char)*line)) {
        ++line;
    }
    return line;
}
