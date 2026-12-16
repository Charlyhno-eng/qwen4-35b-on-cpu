# Read-only Q4 cache and adaptive chat memory

On the i7-1195G7 on battery, compare native Release builds with
Qwen4-35B-A3B UD-IQ3_XXS, automatic threads, q8+q6, NextN, 32,000
positions, seed 2026 and 48 output tokens. Use “Explique en français
comment fonctionne le cache de pages de Linux.” and a populated
`MINI_Q4_CACHE`. Sample Linux smaps_rollup every 250 ms.

| First pair | Copied cache | Mapped cache |
| --- | ---: | ---: |
| Q4 preparation | 2.852 s | 1.165 s |
| Peak sampled anonymous memory | 1,717,820 KiB | 476,400 KiB |
| Prefill | 5.208 s | 4.799 s |
| Decode | 9.59 tok/s | 11.59 tok/s |

A reversed pair measured 1,717,664 and 476,416 KiB respectively.
Exclude its timing because the baseline overlapped another test.
All four outputs matched byte for byte with 15 of 22 proposals accepted.
Changing three bytes in the file forced a rebuild in 6.105 s with the
same reply. Keep the mapping for the reduction in anonymous memory.
RSS still includes resident file pages. These trials cannot establish
a decode speedup. Disk caching stays opt-in.

Chat now scales the default 32,000 positions down to 16,384, 8,192
or 4,096 under memory pressure and skips automatic NextN below 8 GiB.
See [Linux usage](../linux.md) for thresholds. With a simulated 3 GiB
available the engine selected 4,096 and initialized one context.
Forcing NextN and injecting a failure in its second context produced
a successful ordinary reload. The thresholds remain heuristics pending
tests on constrained devices. The benchmark keeps its own settings.

The standalone welcome used 16–20 KiB RSS and the editor under 3 MiB.
In a mapped chat run, anonymous memory after three successive unloads
was 1,312, 1,360 and 1,412 KiB. No GGUF or Q4 mappings remained.

# Context rollover, quality and optional Q4 reuse

On the i7-1195G7 on battery, use native Release, Qwen4-35B-A3B
UD-IQ3_XXS and automatic threads. The topology scan counts distinct
physical cores under affinity and caps workers at eight before quota
limits. The local eight-logical-CPU Tiger Lake exception still uses five.
The cap on other CPUs is a heuristic and needs measurements there.
Keep the grouped 512-token prefill described below.

Compare against the local build with progress reporting and grouped
prefill. Use 32,000 positions, seed 2026, q8+q6 and NextN on both
sides, with a 48-token cap and the prompt “Explique en français comment
fonctionne le cache de pages de Linux.” The previous and updated builds
generated identical text at 5.90 and 6.23 tok/s. Both accepted 15 of 22
proposals. Prefill took 7.80 and 8.83 seconds. One pair on battery
cannot establish a speedup. NextN now stops for the current response if
fewer than three of 16 attempts match, counting confidence skips.
The threshold was not triggered in this comparison.

On “Écris un début de roman surréaliste sur une horlogère de Brest qui
découvre un jardin sous la mer.” with the same settings, the updated
build ran first and paused NextN at token 41. Decode was 6.01 before
and 5.49 tok/s after, with the same visible reply. Only the last seven
tokens saw the fallback. Prefill also varied from 6.76 to 7.89 seconds.
Keep the fallback for sustained misses as a heuristic. This trial
verifies the switch and does not demonstrate a throughput improvement.

Conversion took 2.785 seconds without caching, 4.634 seconds on the
first write and 2.730 seconds on a subsequent hit before context setup.
Keep disk reuse opt-in via `MINI_Q4_CACHE` because reading and checking
1.27 GB can cost as much as conversion. The benchmark includes neither
loading nor cache I/O in decode rates. Overwriting three bytes in
the cache caused a rebuild (7.328 seconds) followed by a successful
read (2.717 seconds).

```sh
python3 tests/bench_quality.py --model "$model"
python3 tests/check_context.py --model "$model"
```

With greedy decoding, 32 tokens, no NextN and a reset between French
questions, original and q8+q6 both scored 5/8 strictly and 7/8 allowing
JSON fences. Both missed Python slicing and surrounded two valid JSON
answers with Markdown. Individual strings changed. These narrow checks
do not establish equivalent general quality. Keep both scores and raw
outputs for future comparisons.

At 192 positions, ten reply tokens, greedy decoding and NextN, the
third question triggered a rebuild. The previous policy discarded all
history. The new one replayed the second exchange and recovered “Lucie”.
Retain at most 16 complete recent exchanges in a 512-token buffer,
excluding hidden reasoning. This bounds replay time and adds about
2 KiB to the loaded engine. Explicit resets still discard everything.

# Terminal progress and cancellation

Use the i7-1195G7 on battery, Release, automatic workers, Qwen4-35B-A3B
UD-IQ3_XXS, 32,000 positions and seed 2026. Compare against the local
build that already includes grouped NextN reads.

```sh
python3 tests/bench_decode.py --model "$model" --session --tokens 48 \
  --pack-q4 q8+q6 --mtp --baseline "$previous" --baseline-pack-q4 q8+q6 --baseline-mtp
```

The standard code, explanation and prose sessions in ABBA order gave
8.10, 7.85, 7.57 and 6.23 tok/s. Pooling 282 decode intervals per build
gave 7.04 before and 7.71 after. All transcripts matched. The wide
variation precludes a speedup claim. Keep the optional per-batch callback
and stop controls. The benchmark leaves the callback unset and measures
the shared engine only. A separate pseudo-terminal check exercised the
progress display, Ctrl+G, a second question, /stop and /status with the
same model. The standalone welcome executable is unchanged.

# Last push and CPU power settings

The remote main branch and local HEAD both pointed to 208c53a. Extract
that tree into an empty directory and build Release with GGML_NATIVE=ON.
The patched llama.cpp sources match the working build. Since 7eedc40,
the only earlier change affecting inference was the AVX-512 weight
converter in 194263f. For the last trial, restore pack.cpp from 7eedc40
in the temporary tree and relink to exclude that converter.

On the i7-1195G7 with 15.4 GiB RAM, use Qwen4-35B-A3B UD-IQ3_XXS,
five automatic workers, NextN, q8+q6 packing, seed 2026 and a 32,000
context. Run the standard code, explanation and prose prompts in a
single conversation per trial, capped at 64 tokens per answer. Pool
189 decode intervals per session, excluding prompt and startup time.
Keep the laptop on battery, with the Linux performance setting held
only during the two indicated processes via powerprofilesctl launch.

| Build in test order | Linux setting | Decode (tok/s) |
| --- | --- | ---: |
| Last push 208c53a | Balanced | 7.19 |
| Last push 208c53a | Performance | 7.15 |
| Local changes | Performance | 6.99 |
| Local changes | Balanced | 7.36 |
| 7eedc40 converter and engine | Balanced | 7.13 |

All five transcripts had the same SHA-256 digest. Keep the current
engine and leave the Linux setting at its original balanced value.
Neither rollback recovered 13 tok/s. The earlier prompt tests at
12:28–12:32 ran while charging according to UPower. It recorded battery
discharge by 12:47, before the slower tests. The workload and cache
conditions also differed. A matched run on AC is needed to isolate
the effect of external power.

# Decode regression check after grouped NextN reads

Compare the saved Release executable from before the prompt changes (A)
with the updated executable (B). Use Qwen4-35B-A3B UD-IQ3_XXS on the
i7-1195G7 with 15.4 GiB RAM, automatic workers, 32,000 positions and
seed 2026. Run code, explanation and prose in one conversation per
process, leaving the page cache intact.

```sh
python3 tests/bench_decode.py --model "$model" --session --tokens 96 \
  --pack-q4 q8+q6 --mtp --baseline "$previous" --baseline-pack-q4 q8+q6 --baseline-mtp
```

| Session in order | Decode (tok/s) | Process input (MiB) |
| --- | ---: | ---: |
| A | 5.97 | 12,215 |
| B | 6.27 | 10,582 |
| B | 6.24 | 9,146 |
| A | 6.34 | 8,618 |

Across 570 decode intervals per build, A averaged 6.15 tok/s and B
averaged 6.25 tok/s. All four transcripts matched. Keep the prompt
changes. The paired differences changed direction and reverting did
not recover 13 tok/s. The laptop was on battery with balance_power,
CPU frequency samples typically around 1.7–1.9 GHz during generation
and nearly full swap. These measurements do not separate the effects
of CPU frequency and disk reads. A mains-powered comparison remains open.

# Prompt processing and NextN preparation

On an i7-1195G7 with 15.4 GiB RAM, use the Release build, automatic
workers, Qwen4-35B-A3B UD-IQ3_XXS and the following two-turn session.
Leave the Linux page cache intact. Both replies reached the 24-token cap.
The first turn processed 845 input tokens and the follow-up processed 21.

```sh
build/qwen4-35b-on-cpu-bench --model "$model" --pack-q4 q8+q6 --mtp \
  -c 32000 -s 2026 -n 24 \
  -p "Résume cette architecture en français. $(head -c 3000 docs/architecture.md)" \
  -p "Pourquoi ce choix pour la mémoire ?"
```

Time to first token excludes model loading. Run the first two builds in
ABBA order, followed by one session each for the last two builds.

| Build | Document (s) | Follow-up (s) | Decode (tok/s, document / follow-up) |
| --- | --- | --- | --- |
| Original, 512 rows | 30.51, 31.86 | 0.89, 0.98 | 12.48 / 11.11, 12.26 / 11.53 |
| 1,024 rows | 29.86, 30.16 | 1.04, 1.03 | 11.06 / 10.67, 11.63 / 11.03 |
| 512 rows, whole experts below 64 rows, grouped NextN reads | 32.07 | 1.01 | 12.09 / 11.37 |
| Retained, 512 rows, grouped NextN reads | 30.24 | 0.93 | 12.54 / 11.26 |

Both the larger batch and the higher whole-expert threshold changed the
seeded follow-up. Keep the 512-row batch and the threshold of eight.
Read the contiguous unmasked NextN states once per batch to avoid one
synchronization call per row. Skip draft preparation entirely for grammar
requests and reply budgets below three tokens, where verification cannot
run. The retained build matched both original replies byte for byte.
Its measured prefill rates were 27.94 and 22.52 tok/s. The single session
does not establish a speedup given run-to-run variation. Other builds
on the same machine during parts of the trials may have affected timing.

# [Context capacity](context-capacity.md)

On the i7-1195G7 with 15.4 GiB RAM and 2 GiB swap, test Qwen4-35B-A3B
UD-IQ3_XXS, native Release, automatic workers, q8+q6 packing, NextN,
seed 2026 and 64 output tokens. Temporarily raise the benchmark cap from
32,768 to 1,000,000. With 112 input tokens the warm 32,000 baseline gave
13.29 tok/s and 901,120 gave 13.05 tok/s. Reservations from 917,504
through one million failed at the tested sizes. With real documents in
a 32,768 window, decode went from 11.38 tok/s at 15,776 positions to
10.25 at 29,821. Reading the two inputs took 625 and 657 seconds before
first output. Keep the 32,000 default and 32,768 cap given memory
pressure and input latency.

# Time to first visible token

On the i7-1195G7 with 15 GiB, native Release, five automatic workers,
use Qwen4-35B-A3B UD-IQ3_XXS with the chat weight conversion and NextN.
Start a fresh process for each session, without clearing the Linux file
cache. Time from launch to the first byte on a flushed stdout pipe.
The benchmark's own first-token counter excludes model loading.

```sh
build/qwen4-35b-on-cpu-bench --model "$model" --pack-q4 q8+q6 --mtp \
  -c 32000 -s 2026 -n 32 -p 'Explain why the sky is blue.' \
  -p 'Write a short poem about the sunset.' \
  -p 'Write a Python function to reverse a list.'
```

A denotes the previous build and B the trial. Average startup latency
across sessions. Pool the 31 decode intervals per answer using the
reported rates. Each session produced three full answers.

| Trial | Order | First byte A → B (s) | Decode A → B (tok/s) |
| --- | --- | --- | --- |
| AVX-512 Q4_0 conversion | ABBA | 5.90 → 5.61 | 11.17 → 11.67 |
| Conversion plus MADV_WILLNEED during packing | BAAB | 5.77 → 5.02 | 12.20 → 11.79 |
| AVX-512 conversion alone, repeat | BAAB | 6.37 → 5.77 | 12.00 → 11.61 |

Keep the vector conversion alone. Across both orders packing took
1.80 → 1.31 s and first output took 6.14 → 5.69 s on average.
Decode was 11.57 → 11.64 tok/s over 372 intervals per build. The
direction varied by order, so treat decode as unchanged. First output
ranged from 5.84 to 6.60 s before and 5.06 to 6.49 s after. Disk cache
and system load affect these measurements. Later turns skip packing.
Drop the extra read-ahead thread because the faster startup came with
lower observed decode throughput in its comparison.

A temporary instrumented build compared each packed row against ggml
during loading. All 413 matrices matched byte for byte. All seeded
transcripts matched too. The check-decode target covers random blocks,
zeros and opposite signs tied for the largest magnitude. Builds without
the required CPU support retain the original converter.

A follow-up BAAB run used the retained vector converter as A. In B,
worker zero requested just the next matrix with MADV_WILLNEED during
packing. Under the same conditions first output slowed from 5.64 to
5.96 s and decode fell from 12.08 to 11.39 tok/s. All answers matched.
Discard this variant too.

# Confidence of NextN proposals

Use the compact router build below with Qwen4-35B-A3B UD-IQ3_XXS,
i7-1195G7, 15 GiB, native Release, chat packing, 32,000 positions
and seed 2026. Compare in both orders. Start with four automatic
workers. Only verified tokens contribute to the rate.

## Cost of uncertain proposals

A temporary executable recorded the top 50 draft scores after
penalties and the sampled target token. It always processed one
target position at a time to include inputs normally skipped after
a match. Two conversations, three standard and six extended prompts,
64 tokens per answer, yielded 558 eligible positions. Of these,
122 of 130 predictions with margin at least 6 were correct,
versus 13 of 39 with margin in [1.5, 2).

Walk each answer in order. Skip the following position when a
prediction matches, including the final unpaired input in the
cost when needed. For a rough comparison use 101 ms for single
steps and 130 ms for pairs, including draft time, based on the
earlier timing ranges. These estimates assume independent costs
and identical draft predictions with paired execution.

| Policy | Single steps | Pair steps | Accepted | Estimated tok/s |
| --- | ---: | ---: | ---: | ---: |
| Margin 1.5 | 154 | 244 | 169 | 11.99 |
| Top-50 probability at least 0.80 | 196 | 207 | 164 | 12.14 |
| Only correct pairs with hindsight | 183 | 192 | 192 | 13.05 |

The probability uses unscaled logits and the sum of exp(score
minus best) over the other 49 entries. A sum above 0.25 rules
out 80% mass, so the loop can stop early. The target still
uses its own temperature, penalties and RNG. Keep the existing
margin fallback for greedy decoding and shortlist ties.

## Live comparisons

```sh
python3 tests/bench_decode.py --model "$model" --session --tokens 64 \
  --pack-q4 q8+q6 --mtp --baseline "$previous" --baseline-pack-q4 q8+q6 --baseline-mtp
```

| Trial | Topics × cap | Baseline decode | Trial decode | Baseline incl. startup | Trial incl. startup |
| --- | --- | ---: | ---: | ---: | ---: |
| Five workers, margin 1.5 | 3 × 64 | 10.70 | 11.35 | 6.86 | 7.05 |
| Probability 0.80, four workers | 3 × 64 | 10.79 | 11.29 | 7.01 | 7.13 |
| Probability 0.80, four workers | 6 × 48 | 11.44 | 11.44 | 7.37 | 7.46 |

For five workers use `--threads 5` against four on the same
compact build. Four successive rates were 10.53, 11.05, 11.68
and 10.87 tok/s. The five-worker rate improved in both orders
and on five of six paired turns. Use five automatically on Linux
Tiger Lake with eight available logical CPUs in GCC 11+ builds.
Preserve CPU quotas, explicit overrides and the previous default
on other systems. The six-topic router comparison below used four
workers. It was not repeated with five.

The 80% rule reduced rejections from 27 to 14 on the standard
questions at the cost of one accepted proposal. On the extended
set the mean was unchanged and the minimum dropped from 10.22
to 8.09. The final baseline overlapped a short rebuild. All
seeded transcripts in the live comparisons matched. Drop the
probability trial and retain the original margin of 1.5.

# Lossless router copy and expert read-ahead

Same build, hardware and model as below. Use three prompts, 32
tokens per turn, four automatic workers and both execution orders.
The CPU backend can store the high 16 bits of each FP32 routing
weight in the existing packing allocation. Check every low half
before publishing the copy. A single nonzero bit disables it for
the whole matrix. Reconstruct the original FP32 values and preserve
the four accumulators and reduction order for one or two tokens.
Prefill on larger batches continues to use the original matrix.

All 41 gates on the measured model fit exactly. The copy costs
41 MiB after loading. It saves 1 MiB per gate read compared with
streaming the FP32 matrix once. The existing allocation is retried
without the copy if the larger allocation fails.

| Trial | Baseline decode | Trial decode | Baseline incl. startup | Trial incl. startup |
| --- | ---: | ---: | ---: | ---: |
| Next expert matrix MADV_WILLNEED | 11.66 | 11.83 | 5.66 | 5.86 |
| Paired FP32 router vs generic | 11.12 | 11.75 | 5.65 | 5.54 |
| Compact router vs paired FP32 | 12.03 | 12.74 | 6.04 | 5.94 |

A separate in-process trial assigned gate implementations by
layer number modulo three. Worker zero measured median times
including the graph barrier in microseconds.

| Kernel | Single | Pair |
| --- | ---: | ---: |
| Generic | 67 | 69 |
| Paired FP32, generic for single | 64.5 | 63 |
| Compact | 31 | 32 |

The compact comparison gave 11.36, 12.34, 13.17 and 12.78 tok/s,
with 2,446, 2,125, 1,242 and 793 MiB read. All seeded outputs
matched. File caching favors later sessions.

Discard read-ahead. For every selected expert in a decode layer,
workers requested pages of the next matrix sharing its ID tensor.
On the diagnostic six-topic run described below, throughput fell
from 11.80 to 11.30, with roughly 1,983 MiB read during decode
against 1,098. The OS may already have scheduled nearby reads.

Keep the compact router. Against the previous generic router,
`--extended --tokens 48` gave 11.23 to 11.74 tok/s over 564
intervals per build. Including startup the rates were 7.42 and
7.56. Session rates were 11.14, 11.87, 11.61 and 11.32. Five of
six topics improved in both orders. Harbour lost 2.68% in reverse
order. All transcripts matched. Two of twelve turns per build hit
13 tok/s. The aggregate still needs about 8.26 ms less per interval.

# Decode I/O and shared IQ3 verification

Same hardware and configuration as below. Comparing the previous
split-row build and fused IQ3 with `--extended --tokens 48` gave
11.16 and 11.61 tok/s over 564 intervals each. Including startup
the rates were 7.43 and 7.53. Sessions in time order were 11.30,
11.86, 11.36 and 11.03 tok/s. All seeded transcripts matched.
Two of twelve fused turns reached 13 tok/s. Library and recipe
improved in both orders. The other four topics were mixed.

In a temporary diagnostic, sample Linux getrusage(RUSAGE_SELF)
at each token in one fused session. After the first token of each
answer, 282 intervals took 23.91 seconds (11.80 tok/s). Exclude
85 intervals shorter than 10 ms from the table because they emit
the second token of an already verified pair. Group the remaining
calls by target width before rejection, then sort by block input
and split into quartiles. Values include drafting and sampling.

| Width | Calls | Total input MiB | Mean ms by input quartile, lowest to highest |
| --- | ---: | ---: | --- |
| Single | 77 | 164.5 | 98.31, 101.74, 105.21, 110.50 |
| Pair | 120 | 933.4 | 121.19, 124.36, 134.89, 149.14 |

Only three calls issued no reads. The association with latency
does not measure stall time directly. Using the lowest quartile
means throughout would imply roughly 12.75 tok/s before accounting
for the short intervals. The full process read 5,416 MiB, mostly
outside decode. No diagnostic instrumentation ships in the chat.

# Fused IQ3 expert products and the 13 tok/s target

Qwen4-35B-A3B UD-IQ3_XXS, i7-1195G7, 15 GiB, four automatic
workers, native Release, chat packing, NextN, context 32,000,
seed 2026. Use the command in the next section with the previous
split-row build. The current benchmark defaults to 13 tok/s,
or 76.92 ms per confirmed interval.

When two positions share an IQ3_S or IQ3_XXS expert, decode the
grid indices, signs and scales once. Update two independent Q8_K
products with the original FMA order. Keep the existing single
product for other formats and CPUs. The expert dispatch is now
in `src/backend/qwen_experts.inc`. The decode tests compare both
IQ3 formats to generic routing with shared and per-slot inputs,
duplicate and missing IDs and one to four workers. The isolated
dot test checks 3,500 outputs against the original x86 kernels.

| Trial | Tokens per topic | Baseline decode | Trial decode | Baseline incl. startup | Trial incl. startup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared IQ3 unpacking | 32 | 11.47 | 11.99 | 5.47 | 5.65 |
| Expert tiles 128 to 32 rows | 48 | 11.50 | 11.20 | 6.67 | 6.40 |
| Draft margin 1.5 to 0.9 on CPUs 0–3 | 64 | 10.48 | 10.32 | 6.99 | 6.58 |
| Four output rows at a time in paired Q4 | 32 | 11.52 | 11.46 | 5.60 | 5.35 |

All comparisons used the same three natural prompts in both
orders and produced byte-identical seeded outputs. With fused IQ3
the four successive rates were 10.79, 12.43, 11.58 and 12.24,
with 5,095, 3,841, 3,753 and 3,015 MiB read. The reverse order
lost throughput, so the independent gain remains uncertain.
Keep the shared unpacking for further tests. Use it as baseline
for the remaining rows. Reject the three subsequent trials.
The lower margin made seven more proposals and accepted none
extra per session. A separate six-worker run with `--extended
--tokens 64` reached 11.29 tok/s on 378 intervals and 8.32
including startup. No turn in that session reached 13 tok/s.

# Expert row reuse at a 14 tok/s target

Qwen4-35B-A3B UD-IQ3_XXS, i7-1195G7, 15 GiB, four automatic
workers, native Release, chat packing, NextN, context 32,000,
seed 2026. Compare against the combined DeltaNet and IQ4_XS build
below. The benchmark now defaults to 14 tok/s (71.43 ms per
confirmed interval). Run each comparison in both orders.

```sh
python3 tests/bench_decode.py --model "$model" --session --tokens 32 \
  --pack-q4 q8+q6 --mtp --baseline "$previous" --baseline-pack-q4 q8+q6 --baseline-mtp
```

[llama.cpp MoE cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
describes moving experts between backing storage and a device cache.
[NInfer](https://github.com/iosub/qwen4-ninfer-all/blob/master/docs/qwen4-35b-a3b.md)
also describes GPU residency and MTP. Here both activations already
run on the CPU. When two positions select the same expert, compute
both dot products consecutively while the weight row is hot.

| Trial | Topics | Baseline decode | Trial decode | Baseline incl. startup | Trial incl. startup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared expert, first tile does both products | 3 | 11.08 | 11.95 | 5.40 | 5.71 |
| Single-position Q4, four rows with shared correction | 3 | 11.54 | 11.22 | 5.69 | 5.53 |
| Shared expert, split rows across both tiles | 6 | 11.01 | 11.73 | 6.25 | 6.62 |

Drop the single-position Q4 trial. The first expert prototype
regressed in reverse order and assumed unique IDs. Keep the split
version. It pairs only the first matching slots, leaving duplicates
independent. Tests include shared and per-slot inputs, missing IDs
and duplicates in both positions, with one to four workers.

Use `--extended` for the six-topic comparison. Session rates were
10.67, 11.51, 11.96 and 11.37 tok/s with 5,335, 5,438, 3,597 and
6,577 MiB read. Five topics improved in both orders. Recipe reached
15.82 and 14.21 tok/s, losing 3.07% in the reverse comparison.
All seeded outputs matched byte for byte. The measured gain of
6.5% includes variation in disk activity and is specific to these
short answers. The overall gap is about 13.82 ms per interval.

With the split version on both sides, add `--threads 6` for the
standard three prompts. Four vs six workers gave 11.77 vs 12.06
tok/s and 5.81 vs 5.82 including startup. Only code improved.
Keep four automatic workers given the losses on both other topics
in both orders. All transcripts matched.

# Row-wise DeltaNet and expert projections

Qwen4-35B-A3B UD-IQ3_XXS, i7-1195G7, 15 GiB, four automatic
workers, Release, chat packing, NextN, context 32,000 and seed 2026.
Use the command in the next section with the previous executable.
Each comparison runs baseline, trial, trial, baseline in fresh
processes. Decode aggregates confirmed intervals across all answers.
The startup-inclusive rate also counts the first tokens.

## Where the time goes

Temporary worker-zero timers around graph operations, including the
barrier, on the three standard questions capped at 24 tokens gave
the following medians in ms per target call. Totals include timer
and logging overhead. Component medians need not sum to the total.

| Operation | Single | Pair |
| --- | ---: | ---: |
| Whole target graph | 114.33 | 147.41 |
| IQ3_XXS experts | 11.87 | 24.46 |
| IQ3_S experts | 11.41 | 19.73 |
| IQ4_XS experts | 6.35 | 12.49 |
| Q4_K experts | 2.18 | 4.67 |
| QKV and gate | 17.89 | 19.15 |
| Vocabulary projection | 10.94 | 11.70 |
| SSM output | 9.55 | 9.50 |
| Gated DeltaNet | 4.19 | 5.75 |

For 128-wide states, process one row through pending and current
tokens before moving to the next row. Store the committed state
after replay when rollback is enabled, otherwise after the final
token. The AVX-512 path keeps the reduction order of ggml. Other
shapes, longer batches, vector gates and reference mode retain
the original implementation. The decode test compares both scores
and states byte for byte with reference mode.

A second trial unpacks two IQ4_XS groups together and applies
their separate signed scales with AVX-512. In a separate diagnostic
on 64 tokens per topic, alternate old and new implementations in
groups of target calls in the same process. Worker-zero median
times per operation in microseconds, including synchronization,
were as follows. The output matched the original executable.

| Operation | Original single | Trial single | Original pair | Trial pair |
| --- | ---: | ---: | ---: | ---: |
| DeltaNet | 114 | 91 | 173 | 128 |
| IQ4_XS | 167 | 158 | 353 | 318 |

## Full sessions

| Comparison | Baseline decode | Trial decode | Baseline incl. startup | Trial incl. startup |
| --- | ---: | ---: | ---: | ---: |
| Original vs DeltaNet, 3 × 64 | 10.52 | 10.68 | 7.02 | 7.09 |
| DeltaNet vs both, 3 × 64 | 10.86 | 10.63 | 7.04 | 6.72 |
| Original vs both, 6 × 48 | 10.92 | 11.20 | 7.17 | 7.44 |

Use `--extended --tokens 48` for the final comparison. All output
hashes matched within each comparison. The final session rates were
10.66, 11.24, 11.17 and 11.20 tok/s with 7,521, 5,734, 6,481 and
6,423 MiB of input. The first baseline read substantially more.
The reversed comparison was nearly flat. Word count, music and
library improved in both orders. Weather lost 4.29% and 5.41%.
The fastest modified turn was the recipe at 13.53 tok/s.
No measured turn reached 15.

Keep the two CPU paths for the lower local operation timings
and the combined six-topic result. The isolated IQ4_XS session
comparison regressed, so its independent throughput benefit
remains uncertain. The numerical tests cover 1,500 randomized
quantized products and 14 DeltaNet configurations. No change
to the model, draft settings, target vocabulary or expert count.
At 11.20 tok/s a further 22.62 ms per confirmed interval must
be saved to reach the target.

# Mixed CPU decode at a 15 tok/s target

Use Qwen4-35B-A3B UD-IQ3_XXS, i7-1195G7, 15 GiB, Release,
seed 2026, 32,000 positions and the chat conversion. Run C code,
Linux explanation and fiction in one session, 64 tokens per answer.
The 189 intervals exclude first tokens. Only confirmed tokens count.
The benchmark script now also reports total generated tokens divided
by elapsed process time, including load, prefill and teardown. It
excludes warmups from both totals. The default comparison target is
15 tok/s (66.67 ms per interval).

```sh
python3 tests/bench_decode.py --model "$model" --session --tokens 64 \
  --pack-q4 q8+q6 --mtp --baseline "$previous" --baseline-pack-q4 q8+q6 --baseline-mtp
```

[Qw4](https://github.com/Eric-Lautanen/qw4) uses CPU SIMD kernels
and streams experts when RAM is limited. Its mapping experiments
support keeping the local mapped expert path. The
[Qwen4 engine comparison](https://github.com/sayomiyori/qwen4-35b-a3b-lab)
uses RTX 3090 hardware. Those rates do not predict laptop CPU performance.

## Temporary target approximations

With six workers, project the first 32,768 and last 4,096 rows,
masking the gap before sampling. Change the expert count on both
the target and draft. These exploratory trials change the text and
the number of workers relative to the initial chat run.

| Experts and vocabulary | Code | Explanation | Fiction | Session tok/s |
| --- | ---: | ---: | ---: | ---: |
| 8, full, four workers | 10.65 | 9.52 | 10.13 | 10.08 |
| 8, reduced | 11.46 | 13.29 | 10.91 | 11.80 |
| 4, reduced | 12.52 | 13.09 | 12.08 | 12.55 |
| 2, reduced | 11.68 | 13.36 | 12.02 | 12.31 |

Discard all three approximations. The restricted head excludes
valid French tokens, four experts produced malformed French and
two produced unrelated English responses. Smaller expert counts
also leave the specialized eight-expert dispatch path.

## IQ3 scale multiplication

For each group of four bytes, the greatest grid magnitudes are
62 (XXS) and 15 (S). The signed dot fits in 16 bits even at
4 × 62 × 128 = 31,744. Each scale fits in the low half of a
32-bit lane with zero in the upper half. This allows VPMADDWD
in place of VPMULLD with the same accumulation order.

Four workers, previous / trial / trial / previous. Session rates
were 10.14, 10.45, 10.48 and 10.94 tok/s. All answers matched
byte for byte. Across both orders the rate moved from 10.52 to
10.46 tok/s. Input ranged from 4,939 to 7,007 MiB. Six workers
on the trial reached 10.51 tok/s and 7.06 tok/s including startup
and prompts. Discard the change despite 1,000 successful IQ3
comparisons. Keep four automatic workers.

## Paired Q4 projection

On a pair of positions the 8,192-column kernel reserves 256
activation blocks per worker. Keeping the corrections as signed
16-bit integers and the scales in their original FP16 format cuts
the three arrays from 48 to 32 KiB per worker. Each correction
has magnitude at most 4 × 8 × 128. Expand both vectors inside
the row loop. The local L1 data cache is 48 KiB per core.

The initial session reached 10.33 tok/s. Four-worker comparison
in both orders gave 10.54, 10.27, 10.32, 10.51 tok/s with matching
output. Across 378 intervals per build, decode fell from 10.53 to
10.30 tok/s. Including startup and teardown it fell from 7.05 to
6.90 tok/s. Restore the original paired kernel.

The 15 tok/s target allows 12.60 seconds per 189 intervals, compared
with about 17.95 seconds measured. At the earlier station timings
below, even a hypothetical perfect proposal every round yields
2,000 / (133.47 + 4.52) = 14.49 tok/s before sampling. This is a
cost estimate for those timings. Further work needs to reduce time
per target call as well as improve acceptance.

# French fiction on CPU

Compare the previous chat default (margin 0.5) with history-aware
proposals, margin 1.5, direct routing for two tokens and contiguous
residual updates. All measurements use the local Qwen4-35B-A3B
UD-IQ3_XXS, i7-1195G7, 15 GiB usable RAM, Release, automatic four
workers unless specified, seed 2026, 32,000 positions and the existing
chat packing. Use the previous executable as the baseline.

```sh
python3 tests/bench_decode.py --model "$model" --session --prose --tokens 96 \
  --pack-q4 q8+q6 --mtp --baseline "$previous" --baseline-pack-q4 q8+q6 --baseline-mtp
```

All three turns share conversation history. Each process starts over.
The prompts cover a walk in Lyon, a railway station and a Breton port.
The script checks hashes across all four sessions, including whitespace.
Rates exclude the first token. The session rate uses 285 decode intervals
divided by their total duration.

## Exploration

| Variant | Lyon | Station | Port | Session tok/s |
| --- | ---: | ---: | ---: | ---: |
| Previous | 9.20 | 9.21 | 10.15 | 9.50 |
| Serial | 10.41 | 10.76 | 9.71 | 10.28 |
| Draft with target penalties | 9.73 | 9.15 | 10.70 | 9.82 |
| Penalties and 98,304 draft rows | 9.86 | 9.51 | 8.91 | 9.41 |
| Penalties and direct two-token expert tiles | 10.50 | 9.77 | 10.63 | 10.29 |
| Tiles with margin 2.5 | 9.82 | 10.73 | 9.87 | 10.12 |
| Tiles and contiguous residual updates | 10.97 | 10.11 | 11.04 | 10.69 |
| Same with 131,072 draft rows and margin 1.6 | 10.77 | 9.66 | 10.89 | 10.41 |
| Same with 32,768 rows and four-row paired dot loop | 10.29 | 9.83 | 10.63 | 10.24 |
| Contiguous updates, 32,768 rows, margin 1.5 | 11.12 | 10.53 | 11.37 | 11.00 |
| Also pair identical expert IDs | 10.92 | 10.35 | 11.38 | 10.86 |

Some compiles overlapped these exploratory trials. File reads varied from
tens of MiB to several GiB. Keep the 32,768-row head, 128-row expert
tiles and the original paired Q4 kernel. At margin 1.5 the three turns
accepted 22/41, 15/33 and 18/28 proposals. The previous mode accepted
23/61, 19/59 and 24/50. Skipping uncertain proposals reduces the work
spent evaluating a second position. The target still sees every expert
selected by its router and samples from the same full vocabulary.

Temporary timers around the draft and target calls on the station
answer gave 4.52 ms per draft step, 102.81 ms per one-position target
call and 133.47 ms per two-position call. With six workers they gave
4.45, 94.33 and 126.56 ms. The latter run reached 11.39, 10.58 and
11.32 tok/s. Keep four automatic workers. The six-worker result was
close to the untimed four-worker runs and the timed four-worker run
overlapped compilation. These timers omit sampling and a possible
last unpaired input. At six workers, even the 46 one-position and 33
two-position calls alone total 8.51 seconds, above the 7.31 seconds
available for 95 intervals at 13 tok/s.

The numerical tests compare one and two tokens against generic expert
dispatch with shared and per-expert activations, repeated, missing and
overlapping IDs, and one to four workers. The residual test checks each
element against a separately rounded scalar product and sum.

## Controlled comparison

No compilation during these four consecutive sessions. All twelve
answers matched the corresponding text byte for byte.

| Order | Lyon | Station | Port | Session tok/s | Input MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 9.41 | 8.97 | 10.22 | 9.51 | 5005.4 |
| Current | 10.87 | 10.23 | 11.15 | 10.74 | 424.4 |
| Current | 11.18 | 10.53 | 11.24 | 10.97 | 280.4 |
| Previous | 10.30 | 9.86 | 10.45 | 10.20 | 27.9 |

The overall rate rose from 9.84 to 10.85 tok/s (+10.3%). The first
baseline read much more from disk. In reverse order the previous build
read less and the new build still gained 6.8% to 8.5% by topic.
No measured turn reached 13 tok/s. Results apply to these prompts
and seed. The test does not establish a universal quality guarantee.

A final trial used 12,288 vocabulary rows and four experts only for
the draft. Initially the graph tried to aggregate eight expert outputs
and failed a tensor view bounds check. Limiting the aggregation to the
actual draft count fixed the trial. It gave 11.10, 10.68 and 10.89
tok/s with matching text. Discard this change as it showed no clear
benefit over eight draft experts. Keep all eight on both paths.

## Can a different threshold close the gap?

A temporary diagnostic always decoded one target position while
recording the draft margin and agreement for every eligible input
(94 per answer). All transcripts matched. For each threshold from
0 to 9.99 in steps of 0.01, walk the trace, skipping the next input
after a successful pair. Approximate each draft step by 4.4 ms, each
single target by 94 ms and each pair by 124 ms from the six-worker
timers. Add the final single input if needed. This approximation
omits sampling and assumes that batching does not change predictions.

The best simulated threshold gave 11.22 tok/s. Even selecting only
correct non-overlapping proposals with hindsight gave 12.55 tok/s
(28, 23 and 27 accepted). Neither number is a measured rate or a
limit for different kernels. A live run at margin 1.25 reached
11.39, 10.27 and 11.22 against 11.21, 10.25 and 11.05 at 1.5.
It accepted 24 proposals on Lyon versus 25 estimated and read about
a third as much from disk. Keep 1.5 given the small difference and
the risk of tuning to these particular texts. Removing the margin
entirely gave 10.20, 10.27 and 10.76.

Repeating the single-position trace with the full draft vocabulary
raised the count available with hindsight from 78 to 87 pairs.
At margin 1.5 the predicted counts rose from 55 to 60. The extra
projection work is required on all draft steps, including rejected
ones. Keep the smaller projection. Both traces used the full target
vocabulary.

# Filtering uncertain NextN proposals

Same hardware, model, packing, context, workers and seed as below. Run
the benchmark with `-n 96` and three consecutive prompts in one process.

* Raconte une promenade sous la pluie à Lyon.
* Explique en français comment fonctionne le cache de pages de Linux.
* Écris une fonction C qui inverse une liste chaînée.

Run unfiltered verification, serial, margin 1.5 and margin 0.5, then
reverse the order. Each process starts with a fresh conversation.
Rates are harmonic means of the reported decode rates because all
answers have 95 timed intervals. All eight transcripts matched byte
for byte. The previous default was slower than serial on prose in
both passes. Overall it tied serial.

| Mode | Lyon | Linux | C | Overall tok/s |
| --- | ---: | ---: | ---: | ---: |
| Serial | 9.95 | 10.10 | 10.19 | 10.08 |
| Previous default | 8.97 | 10.33 | 11.18 | 10.08 |
| Margin 0.5 | 9.05 | 10.60 | 11.85 | 10.37 |
| Margin 1.5 | 9.28 | 10.19 | 12.08 | 10.39 |

Cross-check with the C sorting prompt in tests/bench_decode.py, 64
tokens, three prompts with --reset-between in each process. The
previous build ran at 10.39, 14.01 and 13.98 tok/s. Margin 1.5 gave
11.60, 13.80 and 13.66. Margin 0.5 gave 13.91, 14.21 and 14.21.
All three transcripts matched. Run order and file caching can affect
the first answer especially. Two passes cannot establish small gains.

Keep margin 0.5 because it improved the observed aggregate for each
topic versus the previous default and preserved warm sorting speed.
For a smaller gap between the top two draft logits, process only the
confirmed input. Advance the draft cache on the next step as after
a rejected proposal. Target weights, sampling and penalties stay
unchanged. Prose still trailed serial and no universal speedup follows.

# Two-position CPU verification on Qwen4-35B-A3B

## Reproduction

Use Qwen4-35B-A3B UD-IQ3_XXS, native Release, four automatic workers,
32,000 context positions, seed 2026 and the existing chat conversion of
Q8_0 and Q6_K matrices. The machine is an i7-1195G7 with 15 GiB usable
RAM. Decode throughput counts intervals after the first token. A fresh
process starts each independent answer. Linux manages the page cache.

```sh
cmake -S . -B build -DMINI_VERIFY_FOUR=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4 --target qwen4-35b-on-cpu qwen4-35b-on-cpu-bench check-decode
./build/check-decode
model=/path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
bench=build/qwen4-35b-on-cpu-bench
python3 tests/bench_decode.py --model "$model" --mtp --tokens 64 \
  --pack-q4 q8+q6 --baseline "$bench" --baseline-pack-q4 q8+q6
```

Add `--session` for conversation reuse, or `--warmup` for a checked
initial run before the comparison. The script runs both orders and
checks the entire standard output within each packing mode. Interactive and redirected chat enable verification by default.
The benchmark still requires `--mtp` for the same verification path.

## Source review and mechanism

[alexfrih/qwen4-cpu](https://github.com/alexfrih/qwen4-cpu#architecture--the-11-csimd-patches)
describes draft vocabulary reduction, fewer draft experts, local
quantization and vectorized DeltaNet. Its VPS numbers use different
weights and a different CPU. Its target vocabulary filtering and
expert skipping can change replies. [llama-modchip](https://github.com/synchopate/llama-modchip)
also explores reducing draft head traffic. [Qwen4LocalOnCPU](https://github.com/MrTarantoga/Qwen4LocalOnCPU)
packages an existing CPU runtime. None of their reported rates are
used as a baseline here.

Keep all target logits and experts. Block 40 proposes one token from
the first 32,768 vocabulary entries. The draft projection uses a view
of the packed head and pads back to the public logits stride. Only
the draft argmax ignores the padding. Each half of a 512-bit register
computes one token against the same Q4 weight row. The integer bias
subtracts eight times the Q8 activation sum in each lane. Preserve the
eight-lane serial reduction within each half. The ordinary CPU path
remains available without AVX-512 VNNI.

Only seeded target draws reach the user. On rejection remove the
unconfirmed target position. On the next call the draft receives only
confirmed token and residual pairs. Reset the draft cache between
turns and retain the target conversation. This also handles a stopped
answer without retaining speculative history. One rollback slot
suffices. The dot tests compare 2,048 and 8,192 columns, partial row
tiles and batches of one through four positions against serial results.

## Experiments

With a 33-token cap on the C prompt, a temporary 32,768-entry draft
head with ordinary verification reached 10.81, 9.25 and 9.11 tok/s
for one, two and three proposals respectively. Serial controls ran at
10.32 and 10.90. One proposal with the paired kernel and one rollback
slot reached 13.52 tok/s with 14 of 18 proposals accepted. All output
hashes matched.

The following separate 64-token runs used temporary graph timers
in the paired build. Each row matched the corresponding serial answer
byte for byte. The larger draft head had 98,304 entries.

| Prompt | Serial tok/s | Paired tok/s | Accepted | Larger head tok/s | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| C sorting | 11.24 | 13.67 | 29/33 | untested | — |
| Linux page cache | 9.59 | 10.35 | 23/40 | 11.68 | 26/37 |
| Railway station | 9.67 | 10.63 | 21/41 | 10.44 | 21/41 |

Retain the smaller head. The larger one helped only one of the two
French answers. A register-based DeltaNet update took 3.24 ms per
token and local Q8 quantization with static row assignment yielded
10.17 tok/s on code. Neither established an improvement. Restricting
the process to CPUs 0–3 gave 10.76 and 10.69 tok/s with four workers
against 8.36 and 9.54 with three on 24-token turns. Keep automatic
worker placement.

Applying the target repetition penalty to the draft ranking changed
acceptance to 29/33, 24/39 and 22/40 respectively. Those separate
launches ran at 9.83, 9.83 and 9.25 tok/s with 1.5–2.5 GiB of input.
The variation in reads prevents attributing the rates to the penalty.
Keep the simpler draft argmax.

## Integrated build

The three-turn session ran code, explanation and prose, 64 tokens
each, with separate processes in both orders. Hashes matched across
all four sessions. Input includes loading.

| Mode | C | Linux | Prose | Session tok/s | Input MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial | 8.67 | 9.86 | 10.48 | 9.61 | 2795 |
| Paired | 10.97 | 9.84 | 8.84 | 9.81 | 3643 |
| Paired | 11.05 | 9.30 | 9.29 | 9.81 | 4095 |
| Serial | 9.50 | 9.94 | 10.30 | 9.90 | 4314 |

Direct distribution of expert tiles for both positions measured
10.56, 9.61 and 9.66 tok/s on independent answers against 11.05,
9.37 and 9.33 with the existing scheduler. Page reads varied widely.
Discard the change. On independent launches of the C prompt, a paired
warm-up measured 10.31, then serial, paired, paired and serial measured
9.34, 13.25, 13.52 and 10.91 tok/s. The last two processes read under
1 MiB each. Peak RSS for that pair was 12.56 and 11.95 GiB respectively.

### Keeping the model open

For each topic open one process per mode and issue the same question
three times with `--reset-between`. This clears conversation state
before the second and third answers, so every prefill and generation
starts from scratch. No prior output supplies draft tokens. Reproduce
the code trial with the command below and repeat without `--mtp`.

```sh
p='Écris une fonction C qui trie un tableau puis explique son coût.'
"$bench" --model "$model" --context 32000 --seed 2026 --max-tokens 64 \
  --pack-q4 q8+q6 --mtp --reset-between --prompt "$p" --prompt "$p" --prompt "$p"
```

| Prompt | Serial runs (tok/s) | Paired runs (tok/s) | Median change |
| --- | --- | --- | ---: |
| C sorting | 10.82, 10.57, 10.85 | 13.88, 13.69, 13.94 | +28.3% |
| Linux page cache | 9.04, 10.77, 11.05 | 10.42, 11.89, 11.86 | +10.1% |
| Railway station | 9.67, 10.54, 11.02 | 10.94, 11.41, 11.39 | +8.1% |

All 18 outputs matched their independent serial references byte for
byte. The paired C runs accepted 29 of 33 proposals each. Median first
token latency after loading rose from 3.27 to 3.59 seconds for C.
The model remained open across three answers per mode, and serial
ran first for each topic. Page residency can affect both medians.

Chat now uses verification by default, with `MINI_MTP=0` as an
opt-out. This changes the launch default only. The code workload repeatedly exceeded 13
tok/s with cached weights. The French prose and explanation did not.
The shared conversation also showed regressions, especially on prose.
These checks cover the sampled answers at the same packing and seed.
They do not guarantee identical text for every input or equivalence
to the original unconverted tensors.

# Checking 13 tok/s with the existing chat weights

On the i7-1195G7, 15 GiB RAM, native Release with MINI_VERIFY_FOUR,
Qwen4-35B-A3B UD-IQ3_XXS, four automatic workers, 32,000 context,
seed 2026, keep the same Q4 conversion as chat on both sides. The
script reports the slowest turn against 13 tok/s by default. Use
`--target 10` to reproduce the older threshold. Rates come from the
benchmark's two-decimal display.

```sh
python3 tests/bench_decode.py --model "$model" --session --tokens 32 \
  --baseline /path/to/previous-bench --baseline-pack-q4 q8+q6 \
  --pack-q4 q8+q6 --target 13
```

## Decode cost

Temporary worker-zero timers included the graph barrier. On the last
60 decode steps of the 64-token C prompt, a control took 55.62 ms for
Q4 matrices, 21.87 ms for routed experts, 5.06 ms for other matrix
products and 11.04 ms elsewhere in the graph. The corresponding matrix
footprints were 1,271,218,176, 443,023,360 and 152,371,200 bytes per
step, counting eight of 256 experts. These are logical bytes, not DRAM
counters.

A separate pass read the matrices immediately before each operation
with four workers summing disjoint 64-byte chunks using AVX-512,
following the actual expert IDs. Reading alone averaged 49.09 ms for
dense matrices and 15.77 ms for experts. At 13 tok/s the total budget
is 76.92 ms. Subtracting these reads and the control's remaining graph
work leaves about 1 ms for everything else, including sampling. This is
a bandwidth diagnostic, not a hard limit. Computation can overlap reads
and the extra pass affects cache residency.

Discard a four-row Q4 kernel with precomputed Q8 corrections. With
32 tokens per turn on code, explanation and prose, the two session
rates were 9.54 and 9.94 against 9.37 and 10.69 tok/s. All replies
matched. A two-block AVX-512 variant took 59.21 ms for Q4 versus
55.62 ms for the control. Larger chunks, expert prefetch and lighter
barriers together took 9.37 tok/s on code versus controls of 9.08
and 10.54. Fusing DeltaNet row updates increased that operation from
3.03 to 3.32 ms. Drop those trials. The 64-token outputs matched across
all these runs.

## Residual streams

For a single token and identity mixing, traverse each contiguous F32
stream separately. Load its gate once and avoid integer divisions per
element. The first prototype took 0.12 ms per step for HC_POST versus
1.44 ms with the same DeltaNet prototype. It allowed FMA contraction.
Although the code reply matched, a randomized comparison found rounding
differences. Store the products before adding the residuals. The new
`check-decode` test compares all output bytes with the general two-token
operation using uneven worker splits.

| Run | Code | Explanation | Prose | Session tok/s | Input MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 11.32 | 8.95 | 8.55 | 9.46 | 1540.4 |
| Separate operations | 10.74 | 10.68 | 10.51 | 10.64 | 1438.5 |
| Separate operations | 11.01 | 10.84 | 10.96 | 10.94 | 103.9 |
| Reference | 10.75 | 10.90 | 10.92 | 10.86 | 0.1 |

All session stdout hashes matched. The first pair differed in I/O and
speed across turns. In the warmer pair session throughput rose 0.7%,
within likely run-to-run variation. None of the six optimized turns
reached 13 tok/s. The best session would need another 14.5 ms saved per
token. The comparison covers short responses with the existing chat
packing and does not establish equivalence to the unpacked GGUF.

Keep the two-pass implementation for its measured local saving.
On the 64-token code profile, HC_POST averaged 0.144 ms against
1.465 ms before, with identical output. The overall instrumented
rate was 9.57 tok/s versus 10.54 in the earlier control. Expert time
varied from 21.87 to 34.00 ms, exceeding the saving. Remove the timers
and the experimental kernels from the build.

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

## Earlier four-position NextN prototype

The original benchmark implementation of `--mtp` used three recursive
greedy proposals from the full output head and verified four positions
in one target call. It supported one prompt without a grammar. The
current implementation above uses one proposal and supports consecutive
turns. The following measurements refer to the earlier implementation.

On the i7-1195G7 with 15 GiB RAM, native Release, four automatic workers,
Qwen4-35B-A3B UD-IQ3_XXS, the first MTP run measured 4.58 tok/s with
10.01 s to first token. Removing `--mtp` gave 6.05 tok/s and 8.30 s.
A repeat with MTP gave 3.56 tok/s and 5.28 s to first token. All three
outputs matched byte for byte. Eleven speculative rounds accepted 18 of 33
proposals, delivering 29 tokens plus three serial tail tokens after the
initial draw. This is 2.64 useful tokens per round. Cache conditions
were uncontrolled and a small rebuild overlapped the control. Keep
the prototype experimental. This short code sample provides no general
quality guarantee or evidence of a speedup.

## Four-position verification and sampling parity

Use `MINI_VERIFY_FOUR` for experiments comparing four positions in
one forward pass against serial decode. This build setting bypasses
llamafile SGEMM for up to four columns, including short prompt batches.
Only the benchmark flag above enables drafting.
Leave it off for normal builds. The regression test compares F32 router
and Q4_0 projection matrices for batches of two, three and four against
the same columns evaluated separately.

```sh
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release -DMINI_VERIFY_FOUR=ON
cmake --build build-verify --target check-decode qwen4-35b-on-cpu-bench
./build-verify/check-decode
```

A temporary end-to-end harness used the same i7, model and Q4 packing
as below with four workers, context 32,000 and seed 2026. Ask the standard
C, Linux and prose questions in sequence. Request three recurrent rollback
positions and up to four output rows per sequence. For each 49-token
answer, save the first draw's sampler state and the 48 subsequent
full-vocabulary score vectors from normal decode. Restore the prompt and
clone the saved sampler before each replay. Feed the recorded prefix
at every step and draw in order with the chat sampler.

1. Replay one input at a time to control for prompt restoration.
2. Replay four inputs at a time, requesting logits at all four positions.
3. Corrupt the first, second or third proposed token in rotation, keeping
   the first input fixed. Stop sampling each batch at the correction,
   remove the unused suffix with `llama_memory_seq_rm` and resume at the
   corrected token. Compare all retained scores to the clean batch pass.

With default kernels, serial replay was identical. Four-position logits
differed at all 144 positions. Draws differed at 0/48 positions for C,
0/48 for Linux and 6/48 for prose. These are replay counts, not six
independent errors or a measure of prose quality. The restored prefixes
follow the reference text even after a different draw. A first-token
trace showed a difference in the first layer's F32 expert routing logits.
Using the decode dot products restored that layer and the output scores.

With the option enabled, all 144 full score vectors matched serial
decode byte for byte and all 144 draws matched. Across 69 injected
rejections, the retained scores and draws still matched at all 144
positions. Serial text also matched the unmodified benchmark. This
covers three short answers on this build and CPU. Longer contexts,
and other instruction sets remain untested in this replay.

| Replay | Calls | Mean ms per call | Checked positions/s |
| --- | ---: | ---: | ---: |
| Serial | 144 | 94.90 | 10.54 |
| Four positions | 36 | 273.38 | 14.63 |

Times include decode and synchronization, excluding sampler and
comparison work. The initial prototype averaged 261.19 ms per clean
batch. The faster historical four-input test below used different
kernels and no recurrent rollback. At 273.38 ms, even perfect proposals
leave only 59.95 ms per round for drafting, sampling and other work to
reach 12 generated tokens/s. With free proposals a round would still
need to emit more than 3.28 tokens on average. Keep verification opt-in
until a real draft implementation demonstrates an end-to-end gain.

## Checking 12 tok/s with the chat conversion

On the i7-1195G7, 15 GiB RAM, Qwen4-35B-A3B UD-IQ3_XXS, native Release,
four automatic workers, seed 2026, 32,000 positions and Q4 packing of
Q8_0 and Q6_K matrices, test one conversation per process.

```sh
python3 tests/bench_decode.py --model "$model" --session --extended \
  --pack-q4 q8+q6 --tokens 96
```

A temporary AVX-512 VNNI kernel computed four Q4_0 rows at once for
single-column matrix products. For each block it computed the eight
integer corrections for the Q4 zero point once from the Q8_0 input,
then used them as the starting accumulators for four unsigned-nibble
dot products. This retained the original floating-point reduction order.

Each turn reached 96 tokens. Session throughput covers the 570 gaps
after the first tokens. Input includes loading. Discard an earlier
reference run that overlapped another process. A small diagnostic
program was compiled during the prototype run.

| Kernel | Weather | Harbour | C | Music | Library | Soup | Session | Input MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four rows | 9.15 | 9.39 | 8.71 | 9.59 | 9.80 | 9.80 | 9.39 | 5315 |
| Default | 9.79 | 9.93 | 10.23 | 10.50 | 10.54 | 10.34 | 10.21 | 4771 |

The stdout hashes matched. The prototype was slower on every turn in
this pair. Disk input differed, so the 8% gap is descriptive. Discard
the kernel. The control averaged 97.9 ms per decode interval. Exceeding
12 tok/s would require less than 83.33 ms, saving over 14.6 ms per token.

### Verification with Q4 packing

A temporary benchmark first generated each answer normally, recording
the input token IDs. After restoring the prompt from the chat sequence
before each pass, replay the same 48 inputs in batches of one, two and
four, in that order. Request logits for every position and synchronize
before timing the next batch. This measures the cost of checking known
tokens. It excludes draft generation, sampling and rejection handling.
Later passes may benefit from cached data.

Use the standard C, Linux and prose prompts in one process with a
49-token limit and the same model, packing, context, workers and seed.
The table reports milliseconds per batch.

| Prompt | One | Two | Four |
| --- | ---: | ---: | ---: |
| C | 95.06 | 143.59 | 204.22 |
| Linux | 95.12 | 143.01 | 203.56 |
| Prose | 91.64 | 142.75 | 207.74 |

With one draft per round and acceptance probability p, the expected
output is 1 + p tokens per round. At 143 ms for verification alone,
12 tok/s requires p above 71.6%. At an illustrative 19 ms per draft
from the [earlier probe](#speculative-decoding-feasibility), it requires
over 94.4% before rollback. That draft timing and the earlier acceptance
rates came from a different weight configuration. With four inputs and
205 ms per verification, even free drafts require over 2.46 useful tokens
per round. Keep single-token decoding pending evidence of sufficiently
cheap and accurate drafts under Q4 packing.

## CPU engines, worker count and cache hints

The [engine comparison and reproduction steps](qwen4-cpu-engines.md)
cover llama.cpp, ik_llama.cpp and llama-modchip. The benchmark script
now accepts independent worker counts for both builds.

On the i7-1195G7 with 15 GiB RAM, native Release, Qwen4-35B-A3B
UD-IQ3_XXS and chat packing (`q8+q6`), each process answered the three
standard prompts in one conversation. Context budget 32,000, seed 2026,
64 tokens per answer. Session tok/s covers 189 decode intervals and
excludes first tokens. Input includes loading. Rows are in execution
order. Compilation overlapped warm-up and part of the first control.

| Workers and kernel | Code | Linux | Prose | Session | Input MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 warm-up | 8.04 | 8.81 | 8.97 | 8.59 | 7025 |
| 4 default | 7.97 | 10.21 | 10.57 | 9.43 | 5686 |
| 6 default | 10.27 | 10.22 | 9.48 | 9.98 | 2463 |
| 6 default | 9.08 | 9.44 | 10.68 | 9.69 | 3168 |
| 4 default | 10.25 | 10.53 | 9.23 | 9.97 | 2377 |
| 4 Q4 prefetch | 8.64 | 8.64 | 9.06 | 8.78 | 2172 |
| 4 Q4 prefetch | 9.23 | 9.46 | 9.12 | 9.27 | 1226 |
| 4 default | 9.10 | 9.20 | 10.04 | 9.43 | 2929 |

All eight stdout hashes matched. Six workers gained 0.55 tok/s on
the first pair and lost 0.28 on the reverse pair. Disk input varied
substantially. Keep four workers. The last four rows share the final
thread control as the opening control for the cache trial. Non-temporal
Q4 prefetch lost 1.19 and 0.16 tok/s despite lower input. Discard it.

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
