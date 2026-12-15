# Checking the 10 tok/s target

On the i7-1195G7 (15 GiB RAM), measure the original-weight workload with
Qwen4-35B-A3B UD-IQ3_XXS, native Release, one conversation, four workers
and 32,000 context positions. The benchmark normally defaults to 4,096
positions, so the script explicitly sets 32,000. It uses automatic threads,
seed 2026 and a 64-token cap. Each prompt starts a fresh process. The rate
covers the intervals after the first token. Input is Linux block input,
including reads during loading. No cache eviction or forced warm-up.

```sh
cmake --build build --target qwen4-35b-on-cpu-bench
python3 tests/bench_decode.py --model "$model"
```

Set `model` to the first shard as in the [original protocol](#measurement-protocol).
For comparisons, pass `--baseline /path/to/previous-bench` to run both
orders for each prompt and check byte equality. Use `--tokens 256` for
a longer run. The minimum checks for slow prompts that an average can hide.
A short run with a large context budget does not measure a full context.

With automatic threads after rebuilding, the three independent 64-token
runs measured 6.75 tok/s for code, 6.83 for the explanation and 7.14 for
prose. Block input was 1,791, 343 and 218 MiB respectively. All missed the
target. The runs below with more cached data also missed it.

## Direct dispatch of the eight selected experts

During single-token decode, workers share a queue of 128-row tiles.
The first eight tiles each start a different expert. Each tile reads
the selected ID and writes its own F32 output rows directly. This avoids
initializing 256 counters, grouping rows and copying through a temporary
output array. Preserve all eight experts, their weights and the original
dot products. Prompt batches use the existing path.

The Q4 packer now requests transparent huge pages for its
private allocation and marks the converted source pages cold on Linux.
The kernel may ignore both hints. No cache eviction is required.
The existing `q8+q6` conversion replaces 2,095,177,728 bytes with
1,271,218,176 bytes in RAM. It changes replies relative to the original
weights. Chat now applies it automatically on the supported layout.
The benchmark keeps the original weights unless explicitly configured.

On the same i7-1195G7, native Release, four workers, 32,000 positions,
seed 2026, 96 tokens per turn, run the three script prompts in order
followed by “Comment les abeilles communiquent-elles ?” in one process.
Each row starts a new process. Input includes loading, in GiB.

| Build | C | Linux | Prose | Bees | Input |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous Q4 q8+q6 | 7.73 | 9.15 | 9.32 | 9.59 | 4.87 |
| Previous original weights | 7.79 | 8.07 | 7.91 | 8.10 | 2.95 |
| Q4 with page hints | 8.27 | 9.69 | 9.89 | 10.22 | 4.78 |
| Hints, Q4 F16C unroll, CPUs 0–3 | 8.67 | 9.34 | 9.42 | 9.50 | 3.90 |
| Hints, Q4 paired AVX-512 blocks | 7.74 | 8.84 | 8.24 | 8.24 | 6.16 |
| Hints, Q4 direct expert dispatch | 9.21 | 9.86 | 10.22 | 10.36 | 4.08 |

The Q4 outputs matched byte for byte. The paired kernel also matched
1,000 randomized Q4_0 × Q8_0 tests. Drop both Q4 arithmetic trials.
Disk activity varied, and some compilation and diagnostic work overlapped
the trials. These are exploratory measurements, not isolated effect sizes.

For a longer test, concatenate the architecture, native API and Linux
guides in that order. With the F16C prototype and no CPU pinning, asking
about memory management after the document, then C and prose produced
8.43, 7.87 and 8.29 tok/s at 4,583, 4,706 and 4,828 positions.
The first answer took 147.42 seconds to start.

### Short and long conversations

Use the following command to measure three consecutive questions in a new
session for each length. The document is sent once in the second session.
Without `--session` every question starts a process and the script sends
the document separately with each long question. Check the actual final
context counts. The script rejects a context reset.

```sh
cat docs/architecture.md docs/native-api.md docs/linux.md > /tmp/qwen-context.md
python3 tests/bench_decode.py --model "$model" --session \
    --document /tmp/qwen-context.md --pack-q4 q8+q6
```

With a 64-token cap, direct dispatch and page hints, the 17,022-byte
document took 148.66 s to first token including chat prompt processing.
The short session read 3,170.7 MiB and the long one 8,445.5 MiB. All rates
exclude the first token. The 32,000-position budget is not a measurement
at 32,000 used positions.

| Prompt | Short positions | Short tok/s | Long positions | Long tok/s |
| --- | ---: | ---: | ---: | ---: |
| C sorting | 183 | 10.52 | 4,562 | 8.69 |
| Linux page cache | 272 | 9.52 | 4,651 | 9.07 |
| Station scene | 362 | 9.97 | 4,741 | 9.17 |

### Reusing selected keys and values

One Qwen query has 16 attention heads sharing two KV heads. A prototype
assigned four adjacent query heads to each worker. Each worker visited the
selected rows once for those heads, preserving the online softmax order
and the F16 cache. Using the standard vector helpers, the short session
above measured 9.45, 9.32 and 9.75 tok/s (5,341.8 MiB input). The long
session measured 9.03, 9.62 and 9.76 tok/s (8,905.2 MiB input). The
prototype gained 0.34 to 0.59 tok/s on long prompts but lost ground on
short ones where input increased by 2,171 MiB.

The AVX-512 implementation also shares each F16 to F32 conversion across
the four heads and preserves the reduction order. It falls back to ggml
for other shapes or more than four workers. With the same 64-token cap,
short turns measured 9.12, 9.30 and 9.60 tok/s (5,155.4 MiB input).
Long turns measured 9.17, 9.42 and 9.81 tok/s (8,846.6 MiB input) with
145.28 s to the first token. The results support grouping on this CPU.
They do not resolve a speed difference between the two grouped kernels.

Build and run the numerical checks with
`cmake --build build --target check-decode && ./build/check-decode`.
Eight routed matrix and twelve attention comparisons matched the generic
paths byte for byte with one to four workers. Inputs cover shared and
per-expert vectors, repeated and missing IDs, and fully masked rows.

### Comparing the existing and revised Q4 implementations

Save the previous Q4-capable binary before rebuilding. To compare the
same precision and check reply equality, use

```sh
python3 tests/bench_decode.py --model "$model" --session \
    --baseline /path/to/previous-bench --baseline-pack-q4 q8+q6 --pack-q4 q8+q6
```

Four launches, 64 tokens per turn. The session rate divides all timed
token intervals by their combined duration, estimated from the rounded
per-turn rates. Inputs include reading the original weights for conversion.

| Build | C | Linux | Prose | Session tok/s | Input MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 8.81 | 8.63 | 9.08 | 8.84 | 5,971.9 |
| Revised | 9.19 | 10.49 | 10.47 | 10.01 | 2,349.4 |
| Revised | 10.10 | 9.34 | 9.42 | 9.61 | 2,595.9 |
| Previous | 8.82 | 8.70 | 9.79 | 9.08 | 3,188.1 |

All replies matched. Five of six adjacent comparisons improved. The
second prose pair regressed by 3.78%. The minimum rose from 8.63 to
9.19 tok/s. Disk reads differed substantially, so the timings include
cache effects. Keep direct dispatch, the Linux hints and the grouped
AVX-512 attention path. Use the full Q4 conversion by default in chat.

Without Q4 conversion, the revised four-turn 96-token check measured
7.62, 8.17, 7.91 and 8.26 tok/s with 4.62 GiB block input. Replies
matched the previous original-weight build. No consistent speedup was
established at original precision.

### Six topics, 160 tokens each

Run the revised Q4 binary on two six-turn conversations. Use the same
document as above, four workers, seed 2026 and 32,000 positions. Keep
the first turn in each measurement, including any page faults during
generation. The time to first token excludes model loading and packing.

```sh
python3 tests/bench_decode.py --model "$model" --session --extended \
    --tokens 160 --document /tmp/qwen-context.md --pack-q4 q8+q6
```

| Topic | Short positions | Short tok/s | Long positions | Long tok/s |
| --- | ---: | ---: | ---: | ---: |
| Rain and clouds | 282 | 9.77 | 4,656 | 9.57 |
| Harbour reunion | 475 | 10.48 | 4,849 | 10.02 |
| C word count | 665 | 10.15 | 5,039 | 9.93 |
| Violin and guitar | 854 | 10.31 | 5,228 | 10.12 |
| Library scene | 1,040 | 10.22 | 5,414 | 10.13 |
| Soup recipe | 1,225 | 10.38 | 5,599 | 10.07 |

All twelve replies reached 160 tokens. For 159 intervals per turn,
divide 1,908 by the sum of the twelve durations estimated from the
rounded rates. That gives 10.09 tok/s overall, 10.21 short and 9.97
long. Nine of twelve turns reached 10. First-token times were 4.86 and
145.02 s for the two initial questions. Total block input was 6,691.6
and 8,071.3 MiB. These sessions reached the aggregate target but do
not establish 10 tok/s for every topic or context length.

A final trial prefetched the first cache line of the key and value four
selected rows ahead. The same six long turns measured 9.48, 9.88, 9.78,
9.96, 10.07 and 10.00 tok/s, all below the corresponding controls despite
lower input (7,061 MiB). Text matched exactly. Discard the prefetch.

## Comparing gains across workloads

Use `--warmup --baseline /path/to/previous-bench` with the script above
for steady-state comparisons. Warm-up uses the baseline once per prompt
and checks its output without including its rate. Keep cold-start runs
separate. Inspect both adjacent paired changes for each prompt and the
worst change. A positive average can hide a regression on another prompt.
Small changes in either direction need repeated measurements.

On the same machine and model, a temporary prototype split each of eight
experts into four row ranges during decode. Workers shared a single queue
of 32 jobs instead of scanning 256 expert slots and scheduling each expert
separately. Four threads, 32,000 positions, seed 2026, 40 generated tokens.
Each row shows execution order in tok/s. Output matched byte for byte
including warm-up. Warm-up read 1,070, 914 and 225 MiB respectively.
Measured runs each read under 2 MiB.

| Prompt | Warm-up | Default | Queue | Queue | Default |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linux page cache | 7.07 | 8.20 | 8.20 | 8.28 | 8.20 |
| Railway station scene | 7.04 | 8.37 | 8.55 | 8.58 | 8.69 |
| C sorting function | 7.97 | 8.43 | 8.58 | 8.56 | 8.41 |

Worst paired change was −1.27% on prose. The minimum stayed at 8.20
tok/s and none reached 10. Keep the existing scheduler.

### Per-token CPU profile

A separate instrumented build timed worker zero around graph operations
including the following barrier where present. Fused work is attributed
to its first node. Mean milliseconds over 38 decode intervals per prompt,
omitting prefill and the first transition to avoid counting prompt work.
Same settings and replies, no block input. These approximate graph timings
omit sampling and work outside the graph.

| Prompt | Output | Other Q6_K | Q8_0 | Routed experts | Other matmuls | Remaining nodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux page cache | 14.51 | 21.44 | 41.75 | 22.47 | 4.87 | 11.00 |
| Railway station scene | 14.68 | 22.19 | 42.56 | 22.43 | 4.93 | 11.14 |
| C sorting function | 14.79 | 22.71 | 44.27 | 23.71 | 5.09 | 11.45 |

A diagnostic build streamed each contiguous single-token Q8_0 matrix
immediately before its real multiplication. Four workers read disjoint
64-byte lines with AVX-512 integer accumulation and synchronized. This
extra pass over 1,058,684,928 bytes per token alone took 39.20, 39.59 and
39.02 ms respectively, over the same 38 intervals. Subsequent Q8_0
operations took 26.32, 26.91 and 26.41 ms with some data now cached.
The total rate dropped to 6.85, 6.75 and 6.84 tok/s. All replies matched
and no run needed block input. Do not add a separate pre-read.

The original Q8_0 operation times were only 2.55–5.25 ms above this
streaming read reference. This comparison across builds is indicative,
not a bound. At 8.20 tok/s, reaching 100 ms/token requires saving about
22 ms. Prioritize reducing weight traffic or sharing reads across useful
tokens over tuning Q8_0 arithmetic in isolation. At the observed effective
rate, that corresponds to about 0.49 GB less traffic per token if cost
scaled proportionally. Any approach must also pass the natural prose
and explanation tests, including its own prediction and rollback costs.

## Short thread and polling check

Same machine, model, Linux page cache prompt, context and seed as above,
with 40 generated tokens and explicit thread counts. In order, 4, 8, 4, 6
and 4 threads gave 6.14, 2.40, 6.85, 8.38 and 8.88 tok/s. Block input fell
from 3,941 MiB to 190, 19, under 1 and zero respectively. All replies
matched. The six-thread run also took 3.47 s to first token versus 2.63 s
for the last four-thread run. Cache conditions varied too much to estimate
a precise thread effect. Keep four workers on this CPU.

Using the last run as the first control, a four-thread comparison with
zero block input gave 8.88 (default), 8.31 and 8.72 (temporary build with
`pool.poll = 1`), then 8.14 tok/s (default). Replies matched byte for byte.
The mean difference was just 0.005 tok/s using the displayed rates.
Keep `pool.poll = 0` to avoid extra busy waiting. This short check covers
one explanation only and does not establish a sustained rate.

## Output projection and expert scheduling

On the same 40-token explanation, four workers, 32,000 positions and
seed 2026, temporary builds timed the 248,320-row Q6_K output projection.
The timer covers worker zero inside the matrix operation, excluding the
final synchronization. It approximates elapsed time because workers
dynamically share the rows. Exclude the first token from both means.

| Rows per chunk | Decode tok/s | Projection ms/token |
| ---: | ---: | ---: |
| 64 | 6.54 | 17.82 |
| 1,024 | 7.55 | 15.07 |
| 1,024 | 6.21 | 18.26 |
| 64 | 7.44 | 15.78 |

At the default chunk size this is about 12% of the decode interval.
Even halving that time would save only 8–9 ms per token on these runs.
Larger chunks saved 0.14 ms on average, well within run-to-run variation.
Keep 64 rows. All four outputs matched the uninstrumented control.

A second prototype assigned two of the eight selected experts to each
worker during single-token decode, skipping shared chunk counters and
the scan of 256 expert slots. Prompt processing stayed unchanged.
On the 40-token explanation it scored 7.40 and 7.92 tok/s around two
instrumented controls at 6.69 and 7.33. To check that apparent gain,
repeat without timing the projection in either build, using 32 tokens
per prompt and the same settings. Each row is in execution order.

| Prompt | Default | Prototype | Prototype | Default |
| --- | ---: | ---: | ---: | ---: |
| Linux page cache | 6.99 | 6.92 | 6.77 | 7.23 |
| Railway station scene | 5.37 | 6.49 | 7.17 | 7.67 |
| C sorting function | 5.05 | 7.43 | 8.28 | 7.22 |

All replies matched within each prompt. The first prose and code runs
incurred 1,574 and 1,843 MiB of block input respectively, biasing a simple
average against the default. On the final pair per prompt (under 4 MiB
each), prototype minus default was −0.46, −0.50 and +1.06 tok/s.
Keep the existing scheduler. The code result merits further testing,
but there is no consistent improvement across natural replies.

## Kernel trials

The Q6_K trial used 512-bit unpacking and VNNI multiply-adds, preserving
the eight accumulation lanes. It passed 500 randomized dot-product checks.
The table shows individual decode rates in execution order with four workers
set explicitly. Each group used the same prompt and seed.

| Prompt | Original | Q6_K | Q6_K | Original |
| --- | ---: | ---: | ---: | ---: |
| C sorting function | 8.58 | 8.59 | 8.42 | 8.31 |
| Linux page cache | 7.89 | 8.23 | 8.34 | 8.29 |
| Railway station scene | 7.93 | 8.20 | 8.38 | 8.50 |

All four replies matched byte for byte within each group. Code needed
no block input. The first explanation and prose runs read 422 and 548 MiB
respectively, while the other launches in those groups each read under
16 MiB. On the final pair per prompt the changes were +0.11, +0.05 and
−0.12 tok/s. A separate Q8_0 trial added F16C scale conversions and
four-way loop unrolling to the Q6_K build. It produced 8.24 and 8.32 tok/s
on code versus 8.32 for the original and 8.44 for Q6_K alone.

Keep the existing kernels. Neither trial demonstrated a consistent gain
and no run reached 10 tok/s.

## Memory traffic

An estimate from GGUF tensor offsets gives about 2.70 GB of weights per
decode step. Sum the first 40 blocks and the output head, counting 8 of 256
routed experts and excluding the two embedding tables accessed by row and
the unused NextN block. The output matrix alone is 417 MB. At 10 tok/s this
implies roughly 27 GB/s before context traffic. This is a working estimate,
since CPU caches and repeated reads affect actual DRAM traffic.

A separate sequential read test (four OpenMP workers, 100 passes over a
256 MiB array, 64-byte AVX-512 integer additions, GCC -O3 -march=native)
measured 29.72, 29.74 and 28.53 GB/s. Eight workers measured 25.23 GB/s
once. This leaves little headroom for routing, synchronization, sampling,
and page faults on this machine.

## Speculative decoding feasibility

A temporary harness replayed the same 64 prose tokens after the prompt
and requested all logits. Batches of one, two and four measured 6.57,
12.48 and 17.42 input tokens/s respectively, with 334, 43 and 0 MiB of
block input per launch. These are verification costs only. Replaying a
known answer skips sampling, draft generation and rejection, so none of
these rates qualifies as chat throughput.

A separate probe enabled the GGUF's single NextN layer and fed it the
actual sampled tokens and target hidden states, including the prompt.
It compared each top prediction with the next token from the unchanged
chat sampler. The draft time excludes prompt processing.

| Prompt | Top prediction matches | Draft time per step |
| --- | ---: | ---: |
| Prose | 30/63 | 19.38 ms |
| Explanation | 40/63 | 18.66 ms |
| Code | 53/63 | 18.71 ms |

The probe preserved all three answers. For prose, verifying two tokens
took about 160 ms per pair. Adding 19 ms for one prediction would require
roughly 79% matches to average 10 tok/s even before rollback costs, assuming
these timings and a representative match rate at draft positions. The
observed 48% on prose falls well short. Keep single-token generation.
These probes do not measure an integrated speculative decoder.

# CPU source archive cleanup

Removed non-CPU backends and dependencies for unbundled llama.cpp tools.
The compressed archive went from 6,856,854 to 1,492,199 bytes.

One Release run per build used the [64-token protocol](#measurement-protocol)
with GCC 13.3 and the OS-managed page cache. The replies matched byte for byte.

| Build | Decode tok/s | First token (s) | Wall (s) | Peak RSS (GiB) | Block input (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before cleanup | 5.94 | 6.43 | 17.68 | 9.96 | 6.89 |
| After cleanup | 8.18 | 8.14 | 17.35 | 10.07 | 0.32 |

Keep the smaller archive. The runs read different amounts from disk, so this
comparison only checks output parity and records observed timings.

# Qwen4 CPU optimization 2

V1 is the demand-paged build below. V2 keeps the same model, chat command,
sampling, context limits and F16 cache. During prompt evaluation workers
process independent experts with one to seven routed rows. The larger
groups keep their tiled kernels. The x86 IQ3_S and IQ3_XXS kernels use
AVX-512 VBMI register lookups and VNNI with the original reduction order.
Linux discards whole pages to zero large private CPU allocations on demand.

We used the [same 64-token protocol](#measurement-protocol) on the i7-1195G7.
After requesting eviction of the two shards as described below, we launched
V2 once, then ran three pairs in order V2/V1, V1/V2, V2/V1. The first-token
timer excludes loading. Wall time includes it. Each column has its own median.

| Qwen4 run | Decode tok/s | First token (s) | Wall (s) | Peak RSS (GiB) | Block input (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 cold | 6.79 | 8.78 | 18.60 | 10.11 | 11.14 |
| V1 1 | 7.49 | 3.00 | 12.01 | 10.25 | 0.00 |
| V1 2 | 7.64 | 3.22 | 12.03 | 10.25 | 0.00 |
| V1 3 | 7.98 | 3.32 | 11.79 | 10.25 | 0.00 |
| **V1 median** | 7.64 | 3.22 | 12.01 | 10.25 | 0.00 |
| V2 1 | 8.31 | 2.60 | 10.71 | 10.16 | 0.00 |
| V2 2 | 8.51 | 2.78 | 10.70 | 10.16 | 0.00 |
| V2 3 | 8.60 | 2.79 | 10.63 | 10.16 | 0.00 |
| **V2 median** | 8.51 | 2.78 | 10.70 | 10.16 | 0.00 |

Keep V2. Compared with V1 in this run, median decode improved 11.4%,
first-token latency fell 13.7%, wall time fell 10.9% and peak RSS fell
about 96 MiB. The original pre-optimization median below was 6.08 tok/s,
7.05 s to first token, 25.30 s wall and 13.30 GiB peak RSS. The single V2
cold run finished in 18.60 s versus 21.84 s for V1 in the prior experiment.
These results depend on the CPU, available memory and routed experts.

All seven 64-token outputs matched the original Qwen4 response byte for byte.
With 32,000 positions and an eight-token cap, a separate pair produced
identical text and peak RSS of 9.84 GiB for V1 and 9.08 GiB for V2. This
measures a short conversation with spare capacity. Memory will grow as
the conversation uses more positions. The two-turn chat recalled the
requested word and unloaded successfully.

Run `sh tests/check_iq3.sh` for 500 randomized comparisons per format
against the bundled unmodified x86 kernels. GCC and Clang both passed.
A trial that bypassed tiled operations for every expert changed the
seeded text. We discarded it, as well as unconditional dense weight
prefetch and CPU affinity changes that showed no clear improvement.

# Qwen4 CPU memory and latency

The two GGUF shards total 26.76 GiB on a machine with 15 GiB of RAM. The original loader requested sequential readahead and prefetched mapped weights, including experts the router would skip. The updated Linux build lets the OS fault in weights as needed. It retains the Qwen4 embedding row prefetch, prompt, sampler, F16 cache, 512-token prefill batches and 32,000-position chat default.

The CPU backend also omits runtime weight repacking, already unused by the mapped model. The stripped chat engine module shrank from 4,219,008 to 3,915,680 bytes. The engine requests logits only for the last token when needed. Both sequence slots remain necessary for context reuse and hidden reasoning.

## Comparison

Use the hardware and 64-token command in the [original protocol](#measurement-protocol). For each Qwen4 build, first request eviction of clean pages for just the two model files, run the benchmark once, then launch it three more times without intervening eviction. The optimized build ran first. Each invocation starts a new process. The three follow-up runs measure OS cache reuse across launches. A request to evict pages is advisory.

To reproduce the first launch, set `model` to the first shard as below and run this immediately before each build's first benchmark.

```sh
python3 - "$model" <<'PY'
import os
import sys
first = sys.argv[1]
for path in (first, first.replace("00001-of-00002", "00002-of-00002")):
    with open(path, "rb") as shard:
        os.posix_fadvise(shard.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
PY
```

| Qwen4 run | Decode tok/s | First token (s) | Wall (s) | Peak RSS (GiB) | Block input (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before cold | 6.50 | 8.28 | 27.39 | 13.22 | 23.42 |
| Before 1 | 6.08 | 7.05 | 23.81 | 13.43 | 12.91 |
| Before 2 | 5.92 | 6.81 | 25.30 | 13.26 | 14.76 |
| Before 3 | 6.20 | 7.72 | 26.47 | 13.30 | 16.49 |
| **Before median of relaunches** | 6.08 | 7.05 | 25.30 | 13.30 | 14.76 |
| After cold | 6.24 | 11.14 | 21.84 | 10.21 | 11.18 |
| After 1 | 7.49 | 3.00 | 12.00 | 10.25 | 0.00 |
| After 2 | 7.34 | 3.08 | 12.26 | 10.25 | 0.00 |
| After 3 | 7.80 | 3.33 | 11.98 | 10.25 | 0.00 |
| **After median of relaunches** | 7.49 | 3.08 | 12.00 | 10.25 | 0.00 |

All eight outputs matched the original Qwen4 answer byte for byte. Block input is the Linux input block counter from GNU time multiplied by 512 bytes. All medians are per column.

On relaunch, throughput rose by 23.2%, post-load first-token time fell by 56.3%, wall time fell by 52.6% and peak RSS fell by 22.9%. The single cold run took 21.84 s versus 27.39 s, with lower decode speed (6.24 versus 6.50 tok/s) and more of the reads occurring after model initialization.

## Decision

Keep demand paging and the smaller backend. The old loader could evict useful pages between launches. The first-token timer starts after loading, so a change in when reads happen can shift time into that metric. Wall time includes loading, generation and shutdown. RSS counts resident file-backed pages. The gain depends on free RAM, storage, prompt and the experts routed during generation.

Discard the experimental AVX-512 Q6_K, IQ3_S and IQ3_XXS kernels. They matched the original dot products on 500 random inputs per format but together ran at 6.67 tok/s versus 7.30 tok/s for the standard kernels in a cached trial. An explicit per-expert prefetch during prompt evaluation added complexity with little cold-start benefit. A smaller 128-token prefill batch saved little RSS and would split longer prompts into more passes.

# Qwen4-35B-A3B CPU baseline

The local archive now builds the Qwen4 experimental architecture and its DeltaNet dependency from llama.cpp e0c4891. The engine selects direct answers using the GGUF template and keeps the existing chat sampler, terminal, deferred loading and benchmark commands.

## Measurement protocol

Intel Core i7-1195G7, 15 GiB usable RAM, Linux, native Release CPU builds, four workers, one conversation, 4,096 context positions, seed 2026 and 64 generated tokens. The model was Qwen4-35B-A3B UD-IQ3_XXS. The operating system managed the page cache, with no explicit eviction or warm-up.

```sh
model=/path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
/usr/bin/time -f 'wall %e rss %M io %I' ./build/qwen4-35b-on-cpu-bench \
  --model "$model" --threads 4 --context 4096 --seed 2026 --max-tokens 64 \
  --prompt "Explique en français comment fonctionne le cache de pages de Linux."
```

Decode covers the 63 intervals after the first token. The first-token timer starts after opening the model. Wall time includes loading and shutdown. Peak RSS includes file-backed pages. The two Qwen4 shards total 26.76 GiB and disk traffic varies with available RAM.

| Run | Decode tok/s | First token (s) | Wall (s) | Peak RSS (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6.08 | 7.89 | 25.65 | 13.35 |
| 2 | 6.13 | 6.99 | 26.36 | 13.45 |
| 3 | 6.00 | 8.13 | 27.85 | 13.29 |

Median decode throughput was 6.08 tok/s. The first two runs used the llama_decode compatibility wrapper. The final build calls llama_process directly. All three responses matched byte for byte. A preliminary run measured 6.22 tok/s.

Keep this build as the Qwen4 CPU baseline for the subsequent optimizations above.
