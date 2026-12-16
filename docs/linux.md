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
| `/status` | Show context usage, threads, cache format and battery state when Linux reports charging or discharging. |
| Ctrl+G or `/stop` | Stop the active response without exiting. Ctrl+G leaves the input draft intact. |
| `/unload` | Release the model and clear the conversation when idle. The next question loads the default model, or use `/model <path>` to select one. |
| Tab | Complete a unique slash-command suggestion shown above the input. |
| Up and Down | Recall submitted prompts and return to the current draft. |
| Page Up and Page Down | Scroll through the transcript. |
| `/help` | Open or close the shortcut list and show the GGUF path for the loaded, loading, or default model. |
| Ctrl+C, `/quit`, or Ctrl+D on an empty prompt | Exit. |

While processing a question, the header displays the number of prompt tokens
processed and the total, including chat delimiters and pending reply tokens.
It shows elapsed time during the first batch and average input speed after
each batch. Once the answer starts, the speed refers to generated tokens.

Stopping takes effect at an inference boundary. During a long prompt this can
take a full batch. Interrupting a partially committed prompt can reset the
context, which is marked in the transcript. A queued question starts once
the active response stops. Ctrl+G and `/stop` apply to generation and prompt
processing only. Ctrl+C still exits.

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
errors go to standard error. If a generation fails, the process continues
reading questions and returns a nonzero exit code when it finishes.
You can put `/help`, `/model`, `/new`, `/status`,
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
reply limit and generation metrics. The chat chooses a context budget at model load. It uses Linux
`MemAvailable` and the smallest remaining allowance under finite cgroup v2
memory limits, including ancestors. Charged file cache counts as used in
this conservative estimate.

| Available memory | Default context | Automatic NextN |
| --- | ---: | --- |
| Below 4 GiB | 4,096 | Off |
| 4 to under 8 GiB | 8,192 | Off |
| 8 to under 12 GiB | 16,384 | On |
| 12 GiB or more, or unknown | 32,000 | On |

These thresholds are heuristics. They do not guarantee the model fits.
The benchmark keeps its own explicit settings.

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
marks a rebuild. The engine replays up to 16 recent complete exchanges
within 512 tokens, keeping space for the new question and a reply. If the
latest exchange does not fit, only the system prompt and new question remain.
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
until unload on a cache miss. If the layout differs or the packer cannot allocate its
buffer, chat uses the original weights. See the [measurements](optimization/README.md).

### Optional disk cache

With OpenSSL development files available at configure time on Linux,
the engine can reuse converted Q4 matrices for the standard two-shard
model. Choose a private directory on a fast local disk.

```sh
mkdir -p -m 700 "$HOME/.cache/mini-q4"
MINI_Q4_CACHE="$HOME/.cache/mini-q4" ./build/qwen4-35b-on-cpu
```

The first conversion writes about 1.27 GB and requires room for a
temporary copy when replacing an entry. Each read checks SHA-256 over
the data, tensor layout and shard metadata. A hit maps the Q4 data
read-only until unload. Linux can reclaim file-backed pages. Never edit
or truncate a mapped entry in place. The writer replaces files by rename.
An unusable entry falls
back to conversion. Leave the variable unset to avoid disk writes.
The benchmark accepts the same variable.

## NextN verification

Chat uses speculative decoding by default on the
two-shard Qwen4-35B-A3B UD-IQ3_XXS. The existing model supplies the
draft layer. The full target model checks each proposal. When the two highest
draft logits differ by less than 1.5 after applying the chat history
penalty, the engine processes only the
confirmed token and updates the draft on the next step. This uses
extra memory after loading and can slow down prompts where few
proposals match. After each group of 16 attempts (including confidence
skips), fewer than three matches disable speculation until the next turn.
The paired Q4 kernel requires AVX-512 VNNI and DQ.

```sh
./build/qwen4-35b-on-cpu
```

Set `MINI_MTP=0` to use ordinary decoding or `MINI_MTP=1` to try NextN
even under memory pressure. If context setup fails with NextN, chat
releases the model and retries once without NextN. Cancellation skips
the retry. Add `--mtp` to the benchmark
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

Each completed turn reports `Prefill` on standard error. This measures the new
input tokens processed per second, including chat delimiters, any pending reply
tokens, NextN preparation and sampler setup. It excludes loading, tokenization
and the first output sample. The first-token timer includes tokenization and
sampling. Both timers exclude loading. The Python benchmark also displays
prefill measurements when available.

Pass `--prompt` multiple times to reuse the context across turns. To compare
builds, save the baseline executable and run both binaries with identical
arguments, alternating which one runs first. Compare the median decode rates
and use `cmp` on the captured standard output to check for identical replies.

The benchmark defaults to original weights. Pass `--pack-q4 q8+q6` to
match chat on the supported model or `--pack-q4 q8` for Q8_0 matrices only. The conversion time printed on standard
error precedes the first-token timer. Compare seeded text within each
precision mode, as different precisions can produce different answers.


## Automatic CPU selection and quality checks

On Linux the engine counts physical cores available to the process,
up to eight workers, subject to affinity and cgroup quotas. The measured
eight-thread Tiger Lake configuration keeps five workers. Without
topology data the fallback cap is four. The benchmark accepts an
explicit worker count through `--threads`.

After building the benchmark, compare the original model and the chat
conversion with the first UD-IQ3_XXS shard in `$model`.

```sh
python3 tests/bench_quality.py --model "$model"
```

Each side uses greedy decoding, independent questions and a 32-token
answer limit. The report shows both outputs, strict scores and a second
score allowing Markdown fences around JSON.


## Memory regression checks

With the standalone welcome screen and Python 3, run
`ctest --test-dir build -R memory-startup --output-on-failure`.
The test uses a pseudo-terminal and checks that the welcome screen and
editor stay within 1 and 8 MiB RSS respectively without loading the engine.

Run `python3 tests/check_memory.py --model "$model"` with the first
UD-IQ3_XXS shard to include three load/unload cycles and one short reply.
The test reads Linux `smaps_rollup`, checks that model mappings disappear,
and limits anonymous growth after the first unload to 4 MiB. Set
`MINI_Q4_CACHE` to a populated private cache to check the mapped path too.
