# Checking the 10 tok/s target

On the i7-1195G7 (15 GiB RAM), measure the default chat workload with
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
