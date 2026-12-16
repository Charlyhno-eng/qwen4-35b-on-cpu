# Architecture

| Location | Responsibility |
| --- | --- |
| `src/app/welcome.c`, `src/app/linux_start.S`, `src/app/welcome.ld` | Start a standalone Linux welcome screen and pass control to the chat when the terminal has input. |
| `src/app/main.c` | Start the terminal chat or handle line-oriented input and output. |
| `src/app/engine_loader.c`, `src/app/engine_module.*` | Connect the chat to the inference engine when it first opens a model. |
| `src/app/model_preference.*` | Read and save the local GGUF path selected with `/model`. |
| `src/app/terminal_chat.c` | Manage the transcript, editor, history, and inference worker in the interactive terminal. |
| `src/app/benchmark.c` | Parse benchmark flags and run one or more prompts. |
| `src/app/options.h`, `src/app/terminal_io.*` | Share chat defaults, plain streams, and resource sampling. |
| `src/engine.c`, `src/engine.h` | Load Qwen4-35B-A3B, assemble its ChatML prompt, own the conversation state, and stream final answer tokens through a callback. |
| `src/backend/` | Implement chat sampling and the native x86 IQ3 dot products in C. |
| `third_party/` | Bundled sources from [llama.cpp e0c4891](https://github.com/ggml-org/llama.cpp/tree/e0c4891475aa1cf0d8e6cf25dab2df468d429bff), including GGML CPU, optional BLAS, and the `qwen4exp.cpp` and `delta-net-base.cpp` model sources. |

On supported Linux builds, the welcome executable uses kernel calls and
blocks waiting for terminal input or a signal. It restores the terminal
settings and uses `execve` to run the adjacent chat executable in the same
process. The first key stays in the terminal input queue. Redirected streams
and other terminal types go directly to the chat executable. The terminal
chat loads the adjacent engine module when it opens a model.
The module and benchmark use the same C11 `mini-engine` target. Clients can use
that target or load the module through the [native C API](native-api.md).
The application sources are C11. Building the bundled llama.cpp dependency
requires C++. The backend maps both GGUF shards. The build applies
`cmake/QwenMapping.cmake` to the extracted source so Linux can page in the
routed experts on demand without a sequential scan of the two files.
The separate prefetch of selected per-layer embedding rows remains enabled.
Runtime weight repacking is disabled because the engine uses mapped CPU buffers.
During prefill each worker can take a full expert with fewer than eight
routed rows. Larger groups retain the backend's tiled matrix operations.
On x86 builds with AVX-512 VBMI and VNNI, the engine looks up packed IQ3
grid points in vector registers. Other builds use the bundled code.
Linux can zero full pages of large private CPU buffers by discarding them.
This leaves unused cache pages uncommitted until written. Partial pages
and externally supplied buffers retain the usual byte-wise initialization.

The template starts with a system message setting reasoning effort to off.
The ncurses interface starts its worker on demand and displays the model's
Markdown as plain text. A build with `MINI_TERMINAL_UI=OFF` uses the
line-oriented interface for all input and removes the ncurses dependency.
The worker owns the engine and serializes loading, generation, reset, and
shutdown. It closes the current model before opening another. The terminal
loop indexes wrapped lines by offsets into the turn text and draws the
visible part of the transcript while the worker runs. Streaming adds to
that index from the last processed byte. The interface uses an atomic
cancellation flag to stop a response. When input or output is redirected,
the chat reads and processes questions synchronously.

The engine decodes each question into the conversation sequence, including
Qwen4’s empty reasoning block, then shares that prefix with a temporary
sequence for generation. When the reply contains only visible tokens, the
engine keeps its decoded attention and convolution state for the next turn.
If the reply contains hidden reasoning, the engine keeps the state from
before generation and replays the visible tokens with the next question.
When a turn needs more room, the engine rebuilds the recurrent state from
the system prompt and a suffix of recent exchanges that fits alongside
the new request and reply reserve. The replay buffer holds at most 512
tokens and 16 exchanges. Explicit resets empty this buffer. The terminal
marks automatic rebuilds in the transcript.

Git ignores build directories, GGUF files and the local model preference.
