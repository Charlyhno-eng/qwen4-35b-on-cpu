#pragma once

#include "engine.h"

void mini_print_output(const char *bytes, size_t length, MiniStats stats, void *data);
void mini_report_stats(MiniStats stats, MiniEngineStatus status);
void mini_format_status(char *buffer, size_t size, MiniEngineStatus status);

typedef struct {
    double wall;
    double cpu;
    double rss_mib;
} MiniResources;

MiniResources mini_resources(void);
double mini_cpu_percent(MiniResources before, MiniResources after);
char *mini_trim_line(char *line);
const char *mini_model_argument(const char *line);
