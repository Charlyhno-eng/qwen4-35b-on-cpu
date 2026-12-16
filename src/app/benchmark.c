#define _POSIX_C_SOURCE 200809L
#include "options.h"
#include "terminal_io.h"

#include <errno.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DEFAULT_BENCH_CONTEXT = 4096 };

static void usage(FILE *stream, const char *program)
{
    fprintf(stream,
            "Usage: %s [options]\n"
            "  -m, --model FILE      Path to the GGUF file (or set MINI_MODEL)\n"
            "  -t, --threads N       Override automatic CPU thread selection\n"
            "  -c, --context N       Context budget (default: %d tokens)\n"
            "  -n, --max-tokens N    Maximum response length (default: %d tokens)\n"
            "  -s, --seed N          Seed for reproducible runs\n"
            "  -g, --greedy          Select the most likely token for benchmarking\n"
            "  -p, --prompt TEXT     Ask a question (repeat for consecutive turns)\n"
            "      --pack-q4 MODE    Lossy in-memory weight conversion (q8 or q8+q6)\n"
            "      --mtp             Verify one NextN proposal per round\n"
            "      --framed          End each response with ASCII RS\n"
            "      --reset-between   Clear conversation state between prompts\n"
            "      --grammar GBNF    Use a GBNF grammar with a root rule for each reply\n"
            "      --report-every N  Report decode throughput every N token intervals\n"
            "  -h, --help            Show this help\n", program,
            DEFAULT_BENCH_CONTEXT, DEFAULT_MAX_TOKENS);
}

static bool parse_number(const char *text, unsigned long minimum, unsigned long maximum,
                         unsigned long *value)
{
    if (text[0] < '0' || text[0] > '9') {
        return false;
    }
    char *end;
    errno = 0;
    const unsigned long number = strtoul(text, &end, 10);
    if (errno || *end || number < minimum || number > maximum) {
        return false;
    }
    *value = number;
    return true;
}

typedef struct {
    int interval;
    int last_token;
    double last_seconds;
} DecodeReport;

static void report_output(const char *bytes, size_t length, MiniStats stats, void *data)
{
    DecodeReport *report = data;
    mini_print_output(bytes, length, stats, NULL);
    const int intervals = stats.tokens - report->last_token;
    if (intervals < report->interval || stats.tokens_per_second <= 0.0) {
        return;
    }
    // The overall rate measures the intervals after the first token.
    const double elapsed = (stats.tokens - 1) / stats.tokens_per_second;
    const double duration = elapsed - report->last_seconds;
    if (duration > 0.0) {
        fprintf(stderr, "Decode %d-%d | %.2f tok/s\n", report->last_token + 1, stats.tokens,
                intervals / duration);
        report->last_token = stats.tokens;
        report->last_seconds = elapsed;
    }
}

int main(int argc, char **argv)
{
    MiniOptions options = {
        .context = DEFAULT_BENCH_CONTEXT,
        .max_tokens = DEFAULT_MAX_TOKENS,
        .seed = UINT32_MAX,
    };
    const char **questions = calloc((size_t)argc, sizeof(*questions));
    if (!questions) {
        fputs("Cannot allocate the benchmark prompt list.\n", stderr);
        return 1;
    }
    int turn_count = 0;
    int report_interval = 0;
    const char *grammar = NULL;
    const char *pack = NULL;
    bool mtp = false, reset_between = false, framed = false;
    enum { REPORT_EVERY = 256, GRAMMAR, PACK, MTP, RESET_BETWEEN, FRAMED };
    const struct option flags[] = {
        { "model", required_argument, NULL, 'm' },
        { "threads", required_argument, NULL, 't' },
        { "context", required_argument, NULL, 'c' },
        { "max-tokens", required_argument, NULL, 'n' },
        { "seed", required_argument, NULL, 's' },
        { "greedy", no_argument, NULL, 'g' },
        { "prompt", required_argument, NULL, 'p' },
        { "pack-q4", required_argument, NULL, PACK },
        { "mtp", no_argument, NULL, MTP },
        { "reset-between", no_argument, NULL, RESET_BETWEEN },
        { "framed", no_argument, NULL, FRAMED },
        { "grammar", required_argument, NULL, GRAMMAR },
        { "report-every", required_argument, NULL, REPORT_EVERY },
        { "help", no_argument, NULL, 'h' },
        { NULL, 0, NULL, 0 },
    };
    int flag;
    while ((flag = getopt_long(argc, argv, "m:t:c:n:s:gp:h", flags, NULL)) != -1) {
        unsigned long n;
        switch (flag) {
        case 'm': options.model_path = optarg; break;
        case 't':
            if (!parse_number(optarg, 1, 128, &n)) goto invalid;
            options.threads = (int)n;
            break;
        case 'c':
            if (!parse_number(optarg, MIN_CONTEXT, MAX_CONTEXT, &n)) goto invalid;
            options.context = (int)n;
            break;
        case 'n':
            if (!parse_number(optarg, 1, 32768, &n)) goto invalid;
            options.max_tokens = (int)n;
            break;
        case 's':
            if (!parse_number(optarg, 0, UINT32_MAX - 1, &n)) goto invalid;
            options.seed = (uint32_t)n;
            break;
        case 'g': options.greedy = true; break;
        case 'p': questions[turn_count++] = optarg; break;
        case PACK:
            if (strcmp(optarg, "q8") && strcmp(optarg, "q8+q6")) goto invalid;
            pack = optarg;
            break;
        case MTP: mtp = true; break;
        case RESET_BETWEEN: reset_between = true; break;
        case FRAMED: framed = true; break;
        case GRAMMAR: grammar = optarg; break;
        case REPORT_EVERY:
            if (!parse_number(optarg, 1, 32768, &n)) goto invalid;
            report_interval = (int)n;
            break;
        case 'h': usage(stdout, argv[0]); free(questions); return 0;
        default: goto invalid;
        }
    }
    if (mtp && grammar) goto invalid;
    if (optind < argc) {
        goto invalid;
    }
    if (!turn_count) {
        fputs("Pass a benchmark question with --prompt.\n", stderr);
        goto invalid;
    }
    if (!options.model_path) {
        options.model_path = getenv("MINI_MODEL");
    }
    if (!options.model_path || !*options.model_path) {
        fputs("Pass a GGUF model with --model or set MINI_MODEL.\n", stderr);
        goto invalid;
    }

    atomic_bool cancel = false;
    const char *error;
    MiniEngine *engine = mini_open_with_pack(&options, &cancel, &error, pack, mtp);
    if (!engine) {
        fprintf(stderr, "%s (%s)\n", error, options.model_path);
        free(questions);
        return 1;
    }
    int status = 0;
    for (int turn = 0; turn < turn_count; ++turn) {
        if (turn && reset_between) mini_reset(engine);
        if (turn_count > 1) {
            fprintf(stderr, "Turn %d/%d\n", turn + 1, turn_count);
        }
        DecodeReport report = { .interval = report_interval, .last_token = 1 };
        MiniOutput output = report.interval ? report_output : mini_print_output;
        const MiniResult result = grammar ?
            mini_generate_grammar(engine, questions[turn], grammar, 0, false, &cancel, output, &report) :
            mini_generate(engine, questions[turn], &cancel, output, &report);
        if (framed) putchar(30);
        mini_report_stats(result.stats, mini_status(engine));
        if (result.context_reset && turn > 0) {
            fputs("Conversation context reset.\n", stderr);
        }
        if (result.error) {
            fprintf(stderr, "%s\n", result.error);
            status = 1;
            break;
        }
    }
    mini_close(engine);
    free(questions);
    return status;

invalid:
    free(questions);
    usage(stderr, argv[0]);
    return 2;
}
