# Linux usage

Building requires CMake 3.22 or later and C and C++ compilers. The default
interactive interface also needs the wide-character ncurses development
library. You can build offline once these tools are installed. CMake
verifies and extracts the bundled llama.cpp core source archive, including
its licenses, from `third_party/`. The archive contains the shared llama.cpp
loader and tokenizer, the Qwen4 model implementation, and the GGML CPU backend.
Build and launch commands are in the
[root README](../README.md).

Inference runs locally. The engine reads a GGUF already present on the
machine and uses llama.cpp as a native library. Copy the model to the
machine and select shard 00001 with `/model`. Keep shard 00002 in the same directory with its original name.

## Terminal chat

Run `./build/qwen4-35b-on-cpu` in a terminal using a UTF-8 locale. Type a
question to load the default model and queue that question automatically.
Use `/model` to edit the current GGUF path, or the default path before a
model has been selected. Press Enter to load the path in the input field.
If the file is missing or unreadable, the path stays in the input field so
you can correct it and press Enter again.

| Input | Action |
| --- | --- |
| `/model` | Fill the input with the GGUF path so you can edit it. Use Backspace or Delete to remove characters, or Ctrl+U to clear the input. |
| `/model /path/to/model.gguf` | Load a file, remember its absolute path after a successful load, and start a fresh conversation. Paths with spaces can be entered directly. |
| `/new` | Clear the transcript and start a fresh conversation with the current model. |
| `/status` | Show or hide details for the loaded model, including context usage, inference threads, and attention cache format. Details update when the current operation finishes. |
| `/unload` | Release the model and clear the conversation when idle. The next question loads the default model, or use `/model <path>` to select one. |
| Tab | Complete a unique slash-command suggestion shown above the input. |
| Up and Down | Recall submitted prompts and return to the current draft. |
| Page Up and Page Down | Scroll through the transcript. |
| `/help` | Open or close the shortcut list and show the GGUF path for the loaded, loading, or default model. |
| Ctrl+C, `/quit`, or Ctrl+D on an empty prompt | Exit. |

While the model is loading or answering, press Enter to queue one question.
If a model fails to load, use `/model` with another file. The queued question
is sent after the next successful load. Model switching is available when
the current operation finishes.

The chat asks the model to answer simple questions briefly and develop complex
answers in Markdown. You can request a specific length in your question.
The transcript shows responses as they stream, with their Markdown syntax
visible. A horizontal rule separates the scrolling transcript from the fixed
header. The header reports the active file, resident memory, process CPU
usage, decode throughput and time to first token.
The throughput averages the token intervals from the first generated token to
the latest one, including at the end of the response.
On a multicore machine, 100% CPU corresponds to one fully occupied core.

The chat saves the selected path in `$XDG_CONFIG_HOME/qwen4-35b-on-cpu/model-path`
or `~/.config/qwen4-35b-on-cpu/model-path`. On later launches, the first question
opens the saved model. The chat can also read a path saved by an earlier
version. Set `MINI_MODEL` to override the saved choice at launch.

```sh
MINI_MODEL="/path/to/model.gguf" ./build/qwen4-35b-on-cpu
```

The chat accepts Qwen4-35B-A3B text GGUFs with a compatible chat template.

On x86-64 and AArch64 Linux with GCC or Clang, the interactive build uses
a small standalone welcome screen on Xterm-compatible terminals and the
Linux console. The first key opens the full editor and goes through its
normal input handling. The engine is loaded when you submit a question or
select a GGUF. After `/unload`, the editor keeps the input history available.

When moving the build, keep `qwen4-35b-on-cpu`, `qwen4-35b-on-cpu-engine.so`, and
`qwen4-35b-on-cpu-chat` (when present) in the same directory. The `qwen4-35b-on-cpu`
target builds all the files it needs.

## Pipes and redirected input

With input or output redirected, the program reads one question per line.
Responses go to standard output as plain Markdown. Timing, RAM, CPU, and
errors go to standard error. You can put `/help`, `/model`, `/new`, `/status`,
`/unload`, and `/quit` on their own lines. Help (including the GGUF path), status, and unload messages also
go to standard error. Ctrl+C cancels the current operation and exits. If a default
file is unavailable, the first input can
also be a bare GGUF path.
In line mode, `/model` without a path loads the default model.

```sh
printf '%s\n' 'What is a page cache?' 'Give a Linux example.' | ./build/qwen4-35b-on-cpu
```

On a machine used for scripts or line-by-line chat, build with ncurses
disabled. This build uses the same input and output protocol in a terminal
or over a pipe. Install only `build-essential` and `cmake` on Debian.

```sh
cmake -S . -B build-minimal -DMINI_TERMINAL_UI=OFF
cmake --build build-minimal --target qwen4-35b-on-cpu --parallel 4
printf '%s\n' 'What is a page cache?' |
    MINI_MODEL="/path/to/model.gguf" ./build-minimal/qwen4-35b-on-cpu
```

## Response length

Qwen4 uses its direct-answer chat template. If the model opens a reasoning
block, the chat hides it and counts its sampled tokens toward the 1,024-token
reply limit and generation metrics. The conversation uses a 32,000-token
context by default.

Set `MINI_CONTEXT` to an integer between 128 and 32,768 to change the
conversation budget. For example, run
`MINI_CONTEXT=16384 ./build/qwen4-35b-on-cpu`.

The metrics line shows context usage in tokens, for example `Context 250/32000`
(`Ctx` on narrower terminals). It includes the chat template, prior turns and
current reply. During generation the counter includes temporary reasoning.
After generation it shows the retained conversation, matching `/status`.
Use `/new` to clear it. Redirected chat and benchmark runs print the final
count on standard error.

The terminal shows a warning when a completed reply leaves at most one
eighth of the context free. A sufficiently large next question can also
trigger a reset directly. A **Context reset** marker in the transcript
identifies where the model lost access to the preceding conversation.
Earlier turns remain available in the terminal scrollback.

If CMake reports that the project has moved, configure a fresh build
directory with `-B`. The cache stores absolute paths.

## Automatic in-memory weight compression

The standard chat command automatically converts dense Q8_0 and Q6_K
matrices, including the output head, to Q4_0 when loading the supported
Qwen4-35B-A3B UD-IQ3_XXS layout. The welcome screen still defers loading
until the first question or model selection.

The conversion leaves the GGUF files and all eight routed experts intact.
It can change replies and adds about 1.27 GB of private weight storage
until unload. If the layout differs or the packer cannot allocate its
buffer, chat uses the original weights. See the [measurements](optimization/README.md).

## NextN verification

Chat uses speculative decoding by default on the
two-shard Qwen4-35B-A3B UD-IQ3_XXS. The existing model supplies the
draft layer. The full target model checks each proposal. When the two highest
draft logits differ by less than 1.5 after applying the chat history
penalty, the engine processes only the
confirmed token and updates the draft on the next step. This uses
extra memory after loading and can slow down prompts where few
proposals match. The paired Q4 kernel requires AVX-512 VNNI and DQ.

```sh
./build/qwen4-35b-on-cpu
```

Set `MINI_MTP=0` to use ordinary decoding. Add `--mtp` to the benchmark
in this build to enable verification for unconstrained answers.
See [CPU measurements](optimization/README.md) for timings and the
effect of draft acceptance.

## Benchmark

Use the separate benchmark with Qwen4-35B-A3B UD-IQ3_XXS and an ordinary prompt.

```sh
cmake --build build --target qwen4-35b-on-cpu-bench --parallel 4
model=/path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
./build/qwen4-35b-on-cpu-bench --model "$model" --threads 4 --context 4096 \
  --seed 2026 --max-tokens 128 --prompt "Explain how the Linux page cache works."
```

Pass `--prompt` multiple times to reuse the context across turns. To compare
builds, save the baseline executable and run both binaries with identical
arguments, alternating which one runs first. Compare the median decode rates
and use `cmp` on the captured standard output to check for identical replies.

The benchmark defaults to original weights. Pass `--pack-q4 q8+q6` to
match chat on the supported model or `--pack-q4 q8` for Q8_0 matrices only. The conversion time printed on standard
error precedes the first-token timer. Compare seeded text within each
precision mode, as different precisions can produce different answers.
