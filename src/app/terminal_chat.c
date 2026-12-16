#define _GNU_SOURCE
#include "terminal_chat.h"
#include "engine_module.h"
#include "terminal_io.h"

#include <curses.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include <wchar.h>
#include <wctype.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

enum {
    HISTORY_LIMIT = 100,
    TURN_LIMIT = 32,
    TRANSCRIPT_BYTES = 65536,
    TRANSCRIPT_COLUMNS = 240,
    HEADER_ROWS = 3,
    FOOTER_ROWS = 2,
    STREAM_REFRESH_MS = 125,
    INPUT_BATCH = 64,
};

typedef enum {
    NO_JOB,
    OPEN_MODEL,
    GENERATE,
    RESET_CHAT,
    UNLOAD_MODEL,
} Job;

typedef struct {
    char *bytes;
    size_t length;
    size_t capacity;
} Text;

typedef struct {
    int processed;
    int total;
    double seconds;
} PromptProgress;

typedef struct {
    PromptProgress prompt;
    pthread_t thread;
    pthread_mutex_t lock;
    pthread_cond_t request;
    atomic_bool cancel;
    int wake_fd;
    bool started;
    bool closing;
    Job job;
    MiniOptions options;
    MiniEngine *engine; // Only accessed by the worker thread.
    const char *input;
    Text pending;
    MiniResult result;
    MiniEngineStatus status;
} Worker;

typedef struct {
    char *question;
    Text reply;
    bool context_reset;
} Turn;

typedef enum {
    BLANK_LINE,
    USER_LABEL,
    QUESTION_LINE,
    ASSISTANT_LABEL,
    REPLY_LINE,
    CONTEXT_RESET_LINE,
} LinePart;

typedef struct {
    uint32_t offset;
    uint32_t length;
    uint8_t turn;
    uint8_t part;
} TranscriptLine;

typedef struct {
    TranscriptLine *lines;
    int capacity;
    int count;
    int width;
    int column;
    int laid_out_turns;
    uint32_t reply_offset;
    int painted_top;
    int painted_height;
} Transcript;

typedef struct {
    Worker worker;
    PromptProgress prompt;
    double question_started;
    Job job;
    bool ready;
    bool quit;
    bool help;
    bool show_status;
    MiniEngineStatus status;
    const char *notice;
    MiniModelPreference *preference;
    char *model;
    bool remember_model;
    char *queued;
    MiniStats stats;
    MiniResources resources;
    double cpu_percent;

    Transcript transcript;
    Turn turns[TURN_LIMIT];
    int turn_count;
    int scroll;

    wchar_t *draft;
    wchar_t *saved_draft;
    size_t length;
    size_t cursor;
    size_t left;
    char *history[HISTORY_LIMIT];
    int history_count;
    int history_index;
} Chat;

static atomic_int interrupted;
static atomic_bool resize_requested;
static atomic_int signal_fd = -1;
_Static_assert(ATOMIC_INT_LOCK_FREE == 2 && ATOMIC_BOOL_LOCK_FREE == 2,
               "Terminal signal flags must be lock-free.");

static void wake_display(int fd)
{
    // A full pipe already has a wakeup waiting for the UI.
    const char wake = 0;
    while (write(fd, &wake, 1) < 0 && errno == EINTR) {
    }
}

static void on_terminal_signal(int signal)
{
    const int saved_errno = errno;
    if (signal == SIGWINCH) {
        atomic_store_explicit(&resize_requested, true, memory_order_relaxed);
    } else {
        atomic_store_explicit(&interrupted, signal, memory_order_relaxed);
    }
    const int fd = atomic_load_explicit(&signal_fd, memory_order_relaxed);
    if (fd >= 0) {
        wake_display(fd);
    }
    errno = saved_errno;
}

static bool append(Text *text, const char *bytes, size_t length)
{
    if (!length) {
        return true;
    }
    if (length >= SIZE_MAX - text->length) {
        return false;
    }
    const size_t needed = text->length + length;
    const size_t required_capacity = needed + 1;
    if (required_capacity > text->capacity) {
        const size_t grown = text->capacity <= SIZE_MAX / 2 ? text->capacity * 2 : required_capacity;
        const size_t capacity = required_capacity > grown ? required_capacity : grown;
        char *buffer = realloc(text->bytes, capacity);
        if (!buffer) {
            return false;
        }
        text->bytes = buffer;
        text->capacity = capacity;
    }
    memcpy(text->bytes + text->length, bytes, length);
    text->length = needed;
    text->bytes[needed] = '\0';
    return true;
}

static void prompt_progress(int processed, int total, double seconds, void *opaque)
{
    Worker *worker = opaque;
    pthread_mutex_lock(&worker->lock);
    worker->prompt = (PromptProgress){processed, total, seconds};
    pthread_mutex_unlock(&worker->lock);
    wake_display(worker->wake_fd);
}

static void stream(const char *bytes, size_t length, MiniStats stats, void *opaque)
{
    Worker *worker = opaque;
    pthread_mutex_lock(&worker->lock);
    if (!append(&worker->pending, bytes, length)) {
        worker->result.error = "Insufficient memory to display the response.";
        atomic_store_explicit(&worker->cancel, true, memory_order_relaxed);
    }
    worker->result.stats = stats;
    worker->status = mini_status(worker->engine);
    pthread_mutex_unlock(&worker->lock);
    if (stats.tokens == 1) {
        wake_display(worker->wake_fd);
    }
}

static void *run_worker(void *opaque)
{
    Worker *worker = opaque;
    pthread_mutex_lock(&worker->lock);
    while (!worker->closing) {
        if (worker->job == NO_JOB) {
            pthread_cond_wait(&worker->request, &worker->lock);
            continue;
        }
        const Job job = worker->job;
        const char *input = worker->input;
        pthread_mutex_unlock(&worker->lock);

        MiniResult result = {0};
        if (job == OPEN_MODEL) {
            MiniOptions options = worker->options;
            options.model_path = input;
            mini_close(worker->engine);
            worker->engine = mini_open(&options, &worker->cancel, &result.error);
            if (worker->engine) {
                mini_set_progress(worker->engine, prompt_progress, worker);
                result.error = NULL;
            }
        } else if (job == GENERATE) {
            result = mini_generate(worker->engine, input, &worker->cancel, stream, worker);
        } else if (job == RESET_CHAT) {
            mini_reset(worker->engine);
        } else if (job == UNLOAD_MODEL) {
            mini_close(worker->engine);
            worker->engine = NULL;
        }

        const MiniEngineStatus status = mini_status(worker->engine);

        pthread_mutex_lock(&worker->lock);
        if (worker->result.error) {
            result.error = worker->result.error;
        }
        worker->result = result;
        worker->status = status;
        worker->job = NO_JOB;
        wake_display(worker->wake_fd);
        if (job == UNLOAD_MODEL) {
            break;
        }
    }
    pthread_mutex_unlock(&worker->lock);
    mini_close(worker->engine);
    return NULL;
}

static bool start_job(Chat *chat, Job job, const char *input)
{
    Worker *worker = &chat->worker;
    if (!worker->started) {
        if (pthread_create(&worker->thread, NULL, run_worker, worker) != 0) {
            chat->notice = "Could not start the inference worker.";
            return false;
        }
        worker->started = true;
    }
    pthread_mutex_lock(&worker->lock);
    atomic_store_explicit(&worker->cancel, false, memory_order_relaxed);
    worker->job = job;
    worker->input = input;
    worker->result = (MiniResult){0};
    worker->prompt = chat->prompt = (PromptProgress){0};
    pthread_cond_signal(&worker->request);
    pthread_mutex_unlock(&worker->lock);
    chat->job = job;
    chat->stats = (MiniStats){0};
    return true;
}

static void free_turn(Turn *turn)
{
    free(turn->question);
    free(turn->reply.bytes);
}

static void clear_transcript(Chat *chat)
{
    for (int i = 0; i < chat->turn_count; ++i) {
        free_turn(&chat->turns[i]);
    }
    chat->turn_count = 0;
    chat->scroll = 0;
    free(chat->transcript.lines);
    chat->transcript = (Transcript){ .painted_top = -1 };
}

static void start_question(Chat *chat, char *question)
{
    if (!start_job(chat, GENERATE, question)) {
        free(question);
        return;
    }

    size_t bytes = strlen(question);
    int first = chat->turn_count;
    while (first > 0 && chat->turn_count - first < TURN_LIMIT - 1) {
        const Turn *turn = &chat->turns[first - 1];
        bytes += strlen(turn->question) + turn->reply.length;
        if (bytes > TRANSCRIPT_BYTES) {
            break;
        }
        --first;
    }
    for (int i = 0; i < first; ++i) {
        free_turn(&chat->turns[i]);
    }
    if (first) {
        chat->turn_count -= first;
        memmove(chat->turns, chat->turns + first, sizeof(Turn) * (size_t)chat->turn_count);
        chat->transcript.width = 0;
    }
    chat->turns[chat->turn_count++] = (Turn){ .question = question };
    chat->scroll = -1;
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    chat->question_started = start.tv_sec + start.tv_nsec / 1e9;
    chat->notice = "Generating…";
}

static void open_model(Chat *chat, const char *path, bool remember_model)
{
    if (!path) {
        chat->notice = "Enter /model followed by a GGUF path.";
        return;
    }
    char *model = strdup(path);
    if (!model) {
        chat->notice = "Insufficient memory to open the model.";
        return;
    }
    if (!start_job(chat, OPEN_MODEL, model)) {
        free(model);
        return;
    }
    free(chat->model);
    chat->model = model;
    chat->remember_model = remember_model;
    chat->ready = false;
    clear_transcript(chat);
    chat->notice = "Loading model…";
}

static bool receive(Chat *chat)
{
    if (chat->job == NO_JOB) {
        return false;
    }
    Worker *worker = &chat->worker;
    pthread_mutex_lock(&worker->lock);
    const bool received_text = worker->pending.length != 0;
    if (received_text) {
        Turn *turn = &chat->turns[chat->turn_count - 1];
        if (!append(&turn->reply, worker->pending.bytes, worker->pending.length)) {
            worker->result.error = "Insufficient memory to display the response.";
            atomic_store_explicit(&worker->cancel, true, memory_order_relaxed);
        }
        worker->pending.length = 0;
    }
    const MiniResult result = worker->result;
    const PromptProgress prompt = worker->prompt;
    const bool done = worker->job == NO_JOB;
    const MiniEngineStatus status = worker->status;
    pthread_mutex_unlock(&worker->lock);
    const bool changed = result.stats.tokens != chat->stats.tokens ||
        prompt.processed != chat->prompt.processed || prompt.total != chat->prompt.total;
    chat->prompt = prompt;
    chat->stats = result.stats;
    chat->status = status;
    if (!done) {
        return changed || received_text;
    }

    const Job finished = chat->job;
    chat->job = NO_JOB;
    if (finished == GENERATE && result.context_reset) {
        chat->turns[chat->turn_count - 1].context_reset = true;
        chat->transcript.width = 0;
    }
    if (finished == OPEN_MODEL) {
        chat->ready = !result.error;
    }
    chat->notice = result.error ? result.error : "Ready";
    if (finished == OPEN_MODEL && chat->ready && chat->remember_model &&
            !mini_remember_model(chat->preference, chat->model)) {
        chat->notice = "Could not save the model path.";
    }
    if (finished == UNLOAD_MODEL) {
        pthread_join(worker->thread, NULL);
        worker->started = false;
        free(worker->pending.bytes);
        worker->pending = (Text){0};
        free(chat->model);
        chat->model = NULL;
        chat->ready = false;
        clear_transcript(chat);
        mini_unload_engine();
        chat->notice = "Model unloaded.";
    }
    if (!result.error) {
        if (result.context_reset) {
            chat->notice = result.status == MINI_STOPPED ? "Stopped · Context reset" : "Context reset";
        } else if (result.status == MINI_STOPPED) {
            chat->notice = "Generation stopped.";
        } else if (result.status == MINI_LIMIT) {
            chat->notice = "Response limit reached.";
        }
    }
    if (chat->ready && chat->queued) {
        char *question = chat->queued;
        chat->queued = NULL;
        start_question(chat, question);
    }
    return true;
}

static void remember(Chat *chat, const char *question)
{
    char *copy = strdup(question);
    if (!copy) {
        return;
    }
    if (chat->history_count == HISTORY_LIMIT) {
        free(chat->history[0]);
        memmove(chat->history, chat->history + 1, (HISTORY_LIMIT - 1) * sizeof(copy));
        --chat->history_count;
    }
    chat->history[chat->history_count++] = copy;
}

static void edit_model_path(Chat *chat)
{
    static const wchar_t prefix[] = L"/model ";
    const size_t prefix_length = sizeof(prefix) / sizeof(prefix[0]) - 1;
    const char *path = chat->model ? chat->model : mini_preferred_model(chat->preference);
    size_t length = 0;
    if (path && strlen(path) <= MINI_QUESTION_BYTES - prefix_length) {
        length = mbstowcs(chat->draft + prefix_length, path,
                          MINI_QUESTION_BYTES - prefix_length);
        if (length == (size_t)-1) {
            length = 0;
        }
    }
    wmemcpy(chat->draft, prefix, prefix_length);
    chat->length = chat->cursor = prefix_length + length;
    chat->draft[chat->length] = L'\0';
    chat->left = 0;
    chat->history_index = chat->history_count;
    free(chat->saved_draft);
    chat->saved_draft = NULL;
    chat->help = false;
    chat->notice = length ? "Edit the GGUF path, then press Enter." : "Enter a GGUF path.";
}

static void stop_generation(Chat *chat)
{
    if (chat->job == GENERATE) {
        atomic_store_explicit(&chat->worker.cancel, true, memory_order_relaxed);
        chat->notice = "Stopping…";
    } else {
        chat->notice = "No response in progress.";
    }
}

static bool submit(Chat *chat, char *line)
{
    char *question = mini_trim_line(line);
    if (!*question) {
        return true;
    }
    const char *path = mini_model_argument(question);
    const bool status = !strcmp(question, "/status");
    if (!status) {
        chat->show_status = false;
    }
    if (!strcmp(question, "/help")) {
        chat->help = !chat->help;
    } else if (!strcmp(question, "/stop")) {
        stop_generation(chat);
    } else if (status) {
        chat->help = false;
        chat->show_status = !chat->show_status;
    } else if (!strcmp(question, "/quit")) {
        chat->quit = true;
    } else if (path && !*path) {
        edit_model_path(chat);
        return false;
    } else if (!strcmp(question, "/unload")) {
        if (chat->job != NO_JOB) {
            chat->notice = "Wait for the current operation to finish.";
        } else {
            free(chat->queued);
            chat->queued = NULL;
            if (!chat->ready) {
                chat->notice = "No model loaded.";
            } else if (start_job(chat, UNLOAD_MODEL, NULL)) {
                chat->help = false;
                chat->notice = "Unloading model…";
            }
        }
    } else if (chat->job == UNLOAD_MODEL) {
        chat->notice = "Wait for the model to finish unloading.";
        return false;
    } else if (!strcmp(question, "/new")) {
        if (chat->ready && chat->job == NO_JOB && start_job(chat, RESET_CHAT, NULL)) {
            clear_transcript(chat);
            chat->notice = "Starting a new chat…";
        } else if (chat->job != NO_JOB) {
            chat->notice = "Wait for the current operation to finish.";
        }
    } else if (path) {
        chat->help = false;
        if (chat->job != NO_JOB) {
            chat->notice = "Wait for the current operation to finish.";
            return false;
        }
        if (!mini_model_file_readable(path)) {
            chat->notice = "GGUF file missing or unreadable. Edit the path.";
            return false;
        }
        open_model(chat, path, true);
    } else if (chat->job != NO_JOB && chat->queued) {
        chat->notice = "One question is already queued.";
        return false;
    } else {
        char *copy = strdup(question);
        if (!copy) {
            chat->notice = "Insufficient memory to submit the question.";
            return false;
        }
        remember(chat, question);
        chat->help = false;
        if (chat->ready && chat->job == NO_JOB) {
            start_question(chat, copy);
        } else {
            free(chat->queued);
            chat->queued = copy;
            if (chat->job == NO_JOB) {
                open_model(chat, mini_preferred_model(chat->preference), false);
            }
        }
    }
    return true;
}

// Each row points into the stored turn text. Only visible rows are drawn.
static bool add_transcript_line(Transcript *view, int turn, LinePart part, uint32_t offset)
{
    if (view->count == view->capacity) {
        if (view->capacity > INT_MAX / 2 || (size_t)view->capacity > SIZE_MAX / sizeof(*view->lines) / 2) {
            return false;
        }
        const int capacity = view->capacity ? 2 * view->capacity : 32;
        TranscriptLine *lines = realloc(view->lines, sizeof(*lines) * (size_t)capacity);
        if (!lines) {
            return false;
        }
        view->lines = lines;
        view->capacity = capacity;
    }
    view->lines[view->count++] = (TranscriptLine){ .offset = offset, .turn = turn, .part = part };
    view->column = 0;
    return true;
}

static size_t transcript_character(const char *text, size_t length, wchar_t *ch)
{
    const unsigned char byte = (unsigned char)*text;
    if (byte < 128) {
        *ch = (byte >= ' ' && byte < 127) || byte == '\t' || byte == '\n' ? byte : L'?';
        return 1;
    }
    mbstate_t state = {0};
    const size_t bytes = mbrtowc(ch, text, length, &state);
    if (bytes == (size_t)-2) {
        return 0;
    }
    if (bytes == (size_t)-1) {
        *ch = L'?';
        return 1;
    }
    if (!iswprint(*ch)) {
        *ch = L'?';
    }
    return bytes;
}

static int transcript_cells(wchar_t ch, int column, int width)
{
    if (ch == L'\t') {
        const int spaces = 8 - column % 8;
        return spaces < width - column ? spaces : width - column;
    }
    const int cells = ch < 128 ? 1 : wcwidth(ch);
    return cells < 0 ? 1 : cells;
}

static bool layout_text(Transcript *view, const char *text, size_t length, uint32_t *offset, bool final)
{
    if (length > UINT32_MAX) {
        return false;
    }
    while (*offset < length) {
        wchar_t ch;
        size_t bytes = transcript_character(text + *offset, length - *offset, &ch);
        if (!bytes) {
            if (!final) {
                break;
            }
            ch = L'?';
            bytes = 1;
        }
        const TranscriptLine line = view->lines[view->count - 1];
        if (ch == L'\n') {
            *offset += (uint32_t)bytes;
            if (!add_transcript_line(view, line.turn, line.part, *offset)) {
                return false;
            }
            continue;
        }
        int cells = transcript_cells(ch, view->column, view->width);
        if (cells > view->width - view->column || (ch == L'\t' && view->column == view->width)) {
            if (!add_transcript_line(view, line.turn, line.part, *offset)) {
                return false;
            }
            cells = transcript_cells(ch, 0, view->width);
        }
        view->column += cells;
        view->lines[view->count - 1].length += (uint32_t)bytes;
        *offset += (uint32_t)bytes;
    }
    return true;
}

static bool layout_transcript(Chat *chat)
{
    Transcript *view = &chat->transcript;
    // Finish the previous reply before indexing any newly queued turn.
    for (;;) {
        const int turn = view->laid_out_turns;
        const bool more_turns = turn < chat->turn_count;
        if (turn > 0) {
            const Text *reply = &chat->turns[turn - 1].reply;
            if (!layout_text(view, reply->bytes, reply->length, &view->reply_offset,
                             more_turns || chat->job != GENERATE)) {
                return false;
            }
        }
        if (!more_turns) {
            return true;
        }
        const Turn *message = &chat->turns[turn];
        uint32_t offset = 0;
        if ((turn && !add_transcript_line(view, turn, BLANK_LINE, 0)) ||
            (message->context_reset && !add_transcript_line(view, turn, CONTEXT_RESET_LINE, 0)) ||
            !add_transcript_line(view, turn, USER_LABEL, 0) ||
            !add_transcript_line(view, turn, QUESTION_LINE, 0) ||
            !layout_text(view, message->question, strlen(message->question), &offset, true) ||
            !add_transcript_line(view, turn, BLANK_LINE, 0) ||
            !add_transcript_line(view, turn, ASSISTANT_LABEL, 0) ||
            !add_transcript_line(view, turn, REPLY_LINE, 0)) {
            return false;
        }
        view->reply_offset = 0;
        ++view->laid_out_turns;
    }
}

static void paint_transcript_line(const Chat *chat, const TranscriptLine *line, int width)
{
    if (line->part == BLANK_LINE) {
        return;
    }
    if (line->part != QUESTION_LINE && line->part != REPLY_LINE) {
        const char *label = line->part == USER_LABEL ? "You" :
                            line->part == ASSISTANT_LABEL ? "Assistant" : "Context reset";
        attron(A_BOLD);
        addnstr(label, width);
        attroff(A_BOLD);
        return;
    }
    if (!line->length) {
        return;
    }
    const Turn *turn = &chat->turns[line->turn];
    const char *text = (line->part == QUESTION_LINE ? turn->question : turn->reply.bytes) + line->offset;
    wchar_t buffer[TRANSCRIPT_COLUMNS];
    int buffered = 0;
    int column = 0;
    for (size_t offset = 0; offset < line->length;) {
        wchar_t ch;
        const size_t bytes = transcript_character(text + offset, line->length - offset, &ch);
        if (!bytes) {
            ch = L'?';
        }
        offset += bytes ? bytes : 1;
        const int cells = transcript_cells(ch, column, width);
        column += cells;
        if (ch == L'\t') {
            for (int space = 0; space < cells; ++space) {
                buffer[buffered++] = L' ';
            }
        } else {
            buffer[buffered++] = ch;
        }
        // Keep room for the spaces from the next tab.
        if (buffered > TRANSCRIPT_COLUMNS - 8) {
            addnwstr(buffer, buffered);
            buffered = 0;
        }
    }
    if (buffered) {
        addnwstr(buffer, buffered);
    }
}

static void paint_transcript(Chat *chat, int columns, int height)
{
    Transcript *view = &chat->transcript;
    const int width = columns - 1 < TRANSCRIPT_COLUMNS ? columns - 1 : TRANSCRIPT_COLUMNS;
    if (view->width != width) {
        view->count = view->column = view->laid_out_turns = 0;
        view->width = width;
        view->painted_top = -1;
    }
    const int old_count = view->count;
    const uint32_t old_offset = view->reply_offset;
    if (!layout_transcript(chat)) {
        view->width = 0;
        for (int row = 0; row < height; ++row) {
            move(HEADER_ROWS + row, 0);
            clrtoeol();
        }
        mvaddnstr(HEADER_ROWS, 0, "Insufficient memory to lay out the transcript.", width);
        return;
    }
    const int bottom = view->count > height ? view->count - height : 0;
    const int top = chat->scroll < 0 || chat->scroll > bottom ? bottom : chat->scroll;
    int first = 0;
    if (top == view->painted_top && height == view->painted_height) {
        if (old_count == view->count && old_offset == view->reply_offset) {
            return;
        }
        const int tail = old_count ? old_count - 1 : 0;
        first = tail > top ? tail - top : 0;
    }
    for (int row = first; row < height; ++row) {
        move(HEADER_ROWS + row, 0);
        clrtoeol();
        if (top + row < view->count) {
            paint_transcript_line(chat, &view->lines[top + row], width);
        }
    }
    view->painted_top = top;
    view->painted_height = height;
}

static const char *const help_text[] = {
    "/model           Edit the current or default GGUF path.",
    "/model <path>    Load and remember the specified GGUF.",
    "/new             Start a fresh conversation.",
    "/status          Show context, threads, cache and power details.",
    "/stop or Ctrl+G  Stop the current response and keep the chat open.",
    "/unload          Close the model and clear the conversation.",
    "Tab              Complete the suggested slash command.",
    "Ctrl+C, Ctrl+D   Exit the chat (Ctrl+D on an empty prompt).",
    "Up/Down          Browse prompt history.",
    "PageUp/PageDown  Scroll the conversation.",
    "Enter a question while loading or generating to queue it.",
};

static const wchar_t *const commands[] = {
    L"/help", L"/model", L"/new", L"/quit", L"/status", L"/stop", L"/unload",
};

enum { COMMAND_COUNT = sizeof(commands) / sizeof(commands[0]) };

static size_t command_matches(const Chat *chat, const wchar_t *matches[COMMAND_COUNT])
{
    if (chat->draft[0] != L'/' || chat->cursor != chat->length) {
        return 0;
    }
    size_t count = 0;
    for (size_t i = 0; i < COMMAND_COUNT; ++i) {
        if (wcsncmp(chat->draft, commands[i], chat->length) == 0 &&
            wcslen(commands[i]) > chat->length) {
            matches[count++] = commands[i];
        }
    }
    return count;
}

static int cell_width(wchar_t ch)
{
    const int width = wcwidth(ch);
    return width < 0 ? 1 : width;
}

static void add_clipped(const char *text, int columns)
{
    mbstate_t state = {0};
    size_t length = strlen(text);
    while (length && columns > 0) {
        wchar_t ch;
        size_t bytes = mbrtowc(&ch, text, length, &state);
        if (bytes == (size_t)-1 || bytes == (size_t)-2) {
            state = (mbstate_t){0};
            bytes = 1;
            ch = L'?';
        }
        if (!iswprint(ch)) {
            ch = L'?';
        }
        const int cells = cell_width(ch);
        if (cells > columns) {
            return;
        }
        addnwstr(&ch, 1);
        columns -= cells;
        length -= bytes;
        text += bytes;
    }
}

static void paint_input(Chat *chat, int row, int columns)
{
    if (columns < 4) {
        return;
    }
    if (chat->left > chat->cursor) {
        chat->left = chat->cursor;
    }
    int cursor_column = 2;
    for (size_t i = chat->left; i < chat->cursor; ++i) {
        cursor_column += cell_width(chat->draft[i]);
    }
    while (cursor_column >= columns - 1) {
        cursor_column -= cell_width(chat->draft[chat->left++]);
    }
    mvaddstr(row, 0, "> ");
    int end_column = 2;
    size_t end = chat->left;
    while (end < chat->length && end_column + cell_width(chat->draft[end]) < columns) {
        end_column += cell_width(chat->draft[end++]);
    }
    addnwstr(chat->draft + chat->left, (int)(end - chat->left));
    move(row, cursor_column);
}

static void paint_welcome(int columns, int height, bool has_default)
{
    const int width = columns > 54 ? 54 : columns - 1;
    const int left = (columns - width) / 2;
    const int top = HEADER_ROWS + (height > 4 ? (height - 4) / 2 : 0);

    attron(A_BOLD);
    mvaddnstr(top, left, has_default ? "Ask a question" : "Choose a model", width);
    attroff(A_BOLD);
    if (height >= 2) {
        mvaddnstr(top + 1, left, has_default ? "The default model loads on your first message." :
                  "Enter /model <path> to open a GGUF file.", width);
    }
    if (height >= 3 && has_default) {
        mvaddnstr(top + (height >= 4 ? 3 : 2), left, "/model   Edit the GGUF path", width);
    }
}

static void paint_help(const Chat *chat, int columns, int height)
{
    WINDOW *panel = derwin(stdscr, height, columns, HEADER_ROWS, 0);
    if (!panel) {
        return;
    }
    const bool loading = chat->job == OPEN_MODEL;
    const char *model = chat->ready || loading ? chat->model : mini_preferred_model(chat->preference);
    if (model) {
        wprintw(panel, "%s GGUF: ", loading ? "Loading" : chat->ready ? "Loaded" : "Default");
        waddstr(panel, model);
    } else {
        waddstr(panel, "No default GGUF configured.");
    }
    const int first = getcury(panel) + (getcurx(panel) != 0);
    for (int i = 0; first + i < height && i < (int)(sizeof(help_text) / sizeof(help_text[0])); ++i) {
        mvwaddnstr(panel, first + i, 0, help_text[i], columns - 1);
    }
    wsyncup(panel);
    delwin(panel);
}

static void render_chat(Chat *chat)
{
    int rows, columns;
    getmaxyx(stdscr, rows, columns);
    if (rows <= HEADER_ROWS + FOOTER_ROWS || columns < 4) {
        erase();
        chat->transcript.painted_top = -1;
        addnstr("Resize the terminal", columns);
        refresh();
        return;
    }

    const bool welcome = !chat->ready && chat->job == NO_JOB && !chat->turn_count;
    if (chat->help || chat->show_status || welcome) {
        erase();
        chat->transcript.painted_top = -1;
    } else {
        for (int row = 0; row < HEADER_ROWS - 1; ++row) {
            move(row, 0);
            clrtoeol();
        }
        for (int row = rows - FOOTER_ROWS; row < rows; ++row) {
            move(row, 0);
            clrtoeol();
        }
    }
    const char *name = chat->model ? strrchr(chat->model, '/') : NULL;
    name = name ? name + 1 : chat->model;
    attron(A_BOLD);
    move(0, 0);
    const bool nearly_full = chat->ready && chat->job == NO_JOB && chat->status.context > 0 &&
        chat->status.used_tokens >= chat->status.context - chat->status.context / 8;
    if (nearly_full && columns < 36) {
        add_clipped("Context nearly full", columns - 1);
    } else {
        add_clipped(name ? name : "qwen4-35b-on-cpu", columns > 48 ? columns / 2 : columns / 3);
        if (nearly_full) {
            add_clipped(" | Context nearly full", columns - 1 - getcurx(stdscr));
        }
    }
    if (chat->notice) {
        add_clipped(" | ", columns - 1 - getcurx(stdscr));
        add_clipped(chat->notice, columns - 1 - getcurx(stdscr));
    }
    if (chat->queued) {
        add_clipped(" | Question queued", columns - 1 - getcurx(stdscr));
    }
    attroff(A_BOLD);

    char metrics[160];
    const MiniEngineStatus status = chat->status;
    if (chat->stats.tokens) {
        const int length = snprintf(metrics, sizeof(metrics),
            "%.2f tok/s | TTFT %.2f s | Context %d/%d | RAM %.1f MiB | CPU %.0f%% | %d tokens",
            chat->stats.tokens_per_second, chat->stats.first_seconds, status.used_tokens,
            status.context, chat->resources.rss_mib, chat->cpu_percent, chat->stats.tokens);
        if (length >= columns) {
            snprintf(metrics, sizeof(metrics),
                "%.2f tok/s TTFT %.2fs Ctx %d/%d RAM %.0fMiB CPU %.0f%% %d tok",
                chat->stats.tokens_per_second, chat->stats.first_seconds, status.used_tokens,
                status.context, chat->resources.rss_mib, chat->cpu_percent, chat->stats.tokens);
        }
    } else if (chat->job == GENERATE && chat->prompt.total) {
        const PromptProgress p = chat->prompt;
        if (p.seconds > 0) {
            snprintf(metrics, sizeof(metrics), "Prompt %d/%d | %.1f tok/s | RAM %.1f MiB | CPU %.0f%%",
                     p.processed, p.total, p.processed / p.seconds, chat->resources.rss_mib, chat->cpu_percent);
        } else {
            double elapsed = chat->resources.wall - chat->question_started;
            snprintf(metrics, sizeof(metrics), "Prompt 0/%d | %.0f s | RAM %.1f MiB | CPU %.0f%%",
                     p.total, elapsed > 0 ? elapsed : 0, chat->resources.rss_mib, chat->cpu_percent);
        }
    } else if (chat->ready && status.context) {
        snprintf(metrics, sizeof(metrics), "Context %d/%d | RAM %.1f MiB | CPU %.0f%%",
                 status.used_tokens, status.context, chat->resources.rss_mib, chat->cpu_percent);
    } else {
        snprintf(metrics, sizeof(metrics), "RAM %.1f MiB | CPU %.0f%%", chat->resources.rss_mib, chat->cpu_percent);
    }
    mvaddnstr(1, 0, metrics, columns - 1);
    mvhline(HEADER_ROWS - 1, 0, ACS_HLINE, columns);

    const int height = rows - HEADER_ROWS - FOOTER_ROWS;
    if (chat->help) {
        paint_help(chat, columns, height);
    } else if (chat->show_status) {
        char details[128];
        mini_format_status(details, sizeof(details), chat->ready ? chat->status : (MiniEngineStatus){0});
        mvaddnstr(HEADER_ROWS, 0, details, columns - 1);
    } else if (welcome) {
        paint_welcome(columns, height, mini_preferred_model(chat->preference) != NULL);
    } else {
        paint_transcript(chat, columns, height);
    }
    const char *shortcuts = welcome
        ? "/help  /model  /status  /unload  Ctrl+C Exit"
        : "/help  /model  /status  /unload  /new  Ctrl+C Exit";
    if (chat->job == GENERATE) {
        shortcuts = "Ctrl+G Stop  Enter Queue  /status  Ctrl+C Exit";
    }
    const wchar_t *matches[COMMAND_COUNT];
    const size_t count = command_matches(chat, matches);
    if (count) {
        mvaddnstr(rows - 2, 0, count == 1 ? "Tab  " : "Commands  ", columns - 1);
        for (size_t i = 0; i < count && getcurx(stdscr) < columns - 1; ++i) {
            addnwstr(matches[i], columns - 1 - getcurx(stdscr));
            addnstr("  ", columns - 1 - getcurx(stdscr));
        }
    } else {
        mvaddnstr(rows - 2, 0, shortcuts, columns - 1);
    }
    paint_input(chat, rows - 1, columns);
    refresh();
}

static void history_move(Chat *chat, int direction)
{
    const int next = chat->history_index + direction;
    if (next < 0 || next > chat->history_count) {
        return;
    }
    if (chat->history_index == chat->history_count) {
        wchar_t *saved = wcsdup(chat->draft);
        if (!saved) {
            return;
        }
        free(chat->saved_draft);
        chat->saved_draft = saved;
    }
    if (next == chat->history_count) {
        wcscpy(chat->draft, chat->saved_draft);
        chat->length = wcslen(chat->draft);
    } else {
        const size_t length = mbstowcs(chat->draft, chat->history[next], MINI_QUESTION_BYTES);
        chat->length = length == (size_t)-1 ? 0 : length;
        chat->draft[chat->length] = L'\0';
    }
    chat->history_index = next;
    chat->cursor = chat->length;
}

static void read_key(Chat *chat, int kind, wint_t key)
{
    if (kind == KEY_CODE_YES) {
        switch (key) {
        case KEY_RESIZE:
            chat->transcript.painted_top = -1;
            return;
        case KEY_PPAGE:
        case KEY_NPAGE: {
            const int page = getmaxy(stdscr) - HEADER_ROWS - FOOTER_ROWS;
            if (page <= 0) {
                return;
            }
            const int count = chat->transcript.count;
            const int bottom = count > page ? count - page : 0;
            const int current = chat->scroll < 0 || chat->scroll > bottom ? bottom : chat->scroll;
            const int next = current + (key == KEY_PPAGE ? -page : page);
            chat->scroll = next >= bottom ? -1 : next > 0 ? next : 0;
            return;
        }
        case KEY_UP:
        case KEY_DOWN:
            history_move(chat, key == KEY_UP ? -1 : 1);
            return;
        case KEY_LEFT:
            if (chat->cursor) {
                --chat->cursor;
            }
            return;
        case KEY_RIGHT:
            if (chat->cursor < chat->length) {
                ++chat->cursor;
            }
            return;
        case KEY_HOME:
            chat->cursor = 0;
            return;
        case KEY_END:
            chat->cursor = chat->length;
            return;
        }
    }
    if (kind == OK && key == '\t') {
        const wchar_t *matches[COMMAND_COUNT];
        if (command_matches(chat, matches) == 1) {
            wcscpy(chat->draft, matches[0]);
            chat->length = chat->cursor = wcslen(chat->draft);
        }
        return;
    }
    if ((kind == OK && (key == '\n' || key == '\r')) || (kind == KEY_CODE_YES && key == KEY_ENTER)) {
        const size_t length = wcstombs(NULL, chat->draft, 0);
        if (length > MINI_QUESTION_BYTES) {
            chat->notice = "The question is too long for this context.";
            return;
        }
        char *line = malloc(length + 1);
        if (!line) {
            chat->notice = "Insufficient memory to submit the question.";
            return;
        }
        wcstombs(line, chat->draft, length + 1);
        const bool accepted = submit(chat, line);
        free(line);
        if (accepted) {
            chat->length = chat->cursor = chat->left = 0;
            chat->draft[0] = L'\0';
            chat->history_index = chat->history_count;
            free(chat->saved_draft);
            chat->saved_draft = NULL;
        }
    } else if (kind == OK && key == 7) {
        stop_generation(chat);
    } else if (kind == OK && key == 3) {
        atomic_store_explicit(&interrupted, SIGINT, memory_order_relaxed);
    } else if (kind == OK && key == 4 && !chat->length) {
        chat->quit = true;
    } else if (kind == OK && key == 1) {
        chat->cursor = 0;
    } else if (kind == OK && key == 5) {
        chat->cursor = chat->length;
    } else if (kind == OK && key == 21) {
        chat->length = chat->cursor = chat->left = 0;
        chat->draft[0] = L'\0';
    } else if ((kind == OK && (key == 4 || key == 127 || key == 8)) ||
               (kind == KEY_CODE_YES && (key == KEY_DC || key == KEY_BACKSPACE))) {
        const bool backspace = kind == OK ? key != 4 : key == KEY_BACKSPACE;
        if (backspace && !chat->cursor) {
            return;
        }
        chat->cursor -= backspace;
        if (chat->cursor < chat->length) {
            memmove(chat->draft + chat->cursor, chat->draft + chat->cursor + 1,
                    (chat->length - chat->cursor) * sizeof(wchar_t));
            --chat->length;
        }
    } else if (kind == OK && iswprint(key) && chat->length < MINI_QUESTION_BYTES) {
        memmove(chat->draft + chat->cursor + 1, chat->draft + chat->cursor,
                (chat->length - chat->cursor + 1) * sizeof(wchar_t));
        chat->draft[chat->cursor++] = (wchar_t)key;
        ++chat->length;
    }
}

static bool update_terminal_size(void)
{
    struct winsize size;
    if (ioctl(STDIN_FILENO, TIOCGWINSZ, &size) != 0 || !size.ws_row || !size.ws_col ||
            !is_term_resized(size.ws_row, size.ws_col)) {
        return false;
    }
    return resizeterm(size.ws_row, size.ws_col) != ERR;
}

int mini_terminal_chat(MiniOptions options, MiniModelPreference *preference)
{
    SCREEN *screen = newterm(NULL, stdout, stdin);
    if (!screen) {
        return -1;
    }
    options.quiet_backend = true;
    Chat chat = {
        .preference = preference,
        .worker = {
            .lock = PTHREAD_MUTEX_INITIALIZER,
            .request = PTHREAD_COND_INITIALIZER,
            .options = options,
        },
        .draft = calloc(MINI_QUESTION_BYTES + 1, sizeof(wchar_t)),
    };
    int wake[2];
    if (!chat.draft || raw() == ERR || noecho() == ERR || keypad(stdscr, TRUE) == ERR ||
            pipe2(wake, O_CLOEXEC | O_NONBLOCK) != 0) {
        free(chat.draft);
        endwin();
        delscreen(screen);
        return -1;
    }
    set_escdelay(25);
    wtimeout(stdscr, 0);
#ifdef __GLIBC__
    // Keep model loading on the same heap as the terminal. The worker
    // otherwise leaves a separate arena behind after the model is unloaded.
    mallopt(M_ARENA_MAX, 1);
#endif
    chat.worker.wake_fd = wake[1];
    atomic_store_explicit(&signal_fd, wake[1], memory_order_relaxed);
    struct sigaction action = { .sa_handler = on_terminal_signal };
    struct sigaction previous_term, previous_hup, previous_int, previous_winch;
    sigemptyset(&action.sa_mask);
    sigaction(SIGTERM, &action, &previous_term);
    sigaction(SIGHUP, &action, &previous_hup);
    sigaction(SIGINT, &action, &previous_int);
    sigaction(SIGWINCH, &action, &previous_winch);

    struct pollfd events[] = {
        { .fd = STDIN_FILENO, .events = POLLIN },
        { .fd = wake[0], .events = POLLIN },
    };
    bool redraw = true;
    bool settle_resources = false;
    chat.resources = mini_resources();
    while (!chat.quit && !atomic_load_explicit(&interrupted, memory_order_relaxed)) {
        if (atomic_exchange_explicit(&resize_requested, false, memory_order_relaxed) &&
                update_terminal_size()) {
            chat.transcript.painted_top = -1;
            redraw = true;
        }
        const Job previous_job = chat.job;
        redraw = receive(&chat) || redraw;
        const bool finished = previous_job != NO_JOB && chat.job == NO_JOB;
        struct timespec current_time;
        if (finished || ((chat.job != NO_JOB || settle_resources) &&
                clock_gettime(CLOCK_MONOTONIC, &current_time) == 0 &&
                current_time.tv_sec + current_time.tv_nsec / 1e9 - chat.resources.wall >= 0.9)) {
            const MiniResources current = mini_resources();
            chat.cpu_percent = mini_cpu_percent(chat.resources, current);
            chat.resources = current;
            settle_resources = finished;
            redraw = true;
        }
        if (redraw) {
            render_chat(&chat);
            redraw = false;
        }
        wint_t key;
        int kind = get_wch(&key);
        if (kind != ERR) {
            // Pasted text can be inserted before repainting. Keep control keys
            // as redraw boundaries and service worker events between batches.
            for (int count = 1; ; ++count) {
                read_key(&chat, kind, key);
                if (kind != OK || !iswprint(key) || count == INPUT_BATCH ||
                        (kind = get_wch(&key)) == ERR) {
                    break;
                }
            }
            redraw = true;
            continue;
        }
        const int timeout = chat.job != NO_JOB ? STREAM_REFRESH_MS : settle_resources ? 1000 : -1;
        if (poll(events, 2, timeout) < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (events[0].revents & (POLLHUP | POLLERR | POLLNVAL)) {
            break;
        }
        if (events[1].revents & POLLIN) {
            char pending[64];
            // Read a bounded batch so input keeps getting serviced during resizes.
            const ssize_t count = read(wake[0], pending, sizeof(pending));
            (void)count;
        }
    }
    Worker *worker = &chat.worker;
    if (worker->started) {
        pthread_mutex_lock(&worker->lock);
        worker->closing = true;
        atomic_store_explicit(&worker->cancel, true, memory_order_relaxed);
        pthread_cond_signal(&worker->request);
        pthread_mutex_unlock(&worker->lock);
        pthread_join(worker->thread, NULL);
    }

    clear_transcript(&chat);
    endwin();
    delscreen(screen);
    sigaction(SIGTERM, &previous_term, NULL);
    sigaction(SIGHUP, &previous_hup, NULL);
    sigaction(SIGINT, &previous_int, NULL);
    sigaction(SIGWINCH, &previous_winch, NULL);
    atomic_store_explicit(&signal_fd, -1, memory_order_relaxed);
    close(wake[1]);
    close(wake[0]);
    pthread_cond_destroy(&worker->request);
    pthread_mutex_destroy(&worker->lock);
    free(worker->pending.bytes);
    free(chat.model);
    free(chat.queued);
    free(chat.draft);
    free(chat.saved_draft);
    for (int i = 0; i < chat.history_count; ++i) {
        free(chat.history[i]);
    }
    const int signal = atomic_load_explicit(&interrupted, memory_order_relaxed);
    return signal ? 128 + signal : 0;
}
