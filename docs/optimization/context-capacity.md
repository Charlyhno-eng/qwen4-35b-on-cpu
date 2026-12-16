# Context capacity on the i7-1195G7

Tested 2026-12-16 on 194263f, 15.4 GiB RAM, 2 GiB swap, Linux
overcommit mode 0. Qwen4-35B-A3B UD-IQ3_XXS declares 1,048,576 positions.
The shipped chat defaults to 32,000 and accepts up to 32,768. A larger
MINI_CONTEXT silently falls back to 32,000. The benchmark rejects it.

In a temporary copy of the Release benchmark, raise MAX_CONTEXT to
1,000,000 in the option parser. Keep the same engine, with extra logging
of buffer sizes and prompt counts from 262,144 onward. Run one fresh
process per row, automatic workers, no page cache flush.

```sh
"$bench" --model "$model" --pack-q4 q8+q6 --mtp -c "$capacity" \
  -s 2026 -n 64 -p 'Explain why the sky is blue.'
```

## Window reservation

Each successful run used only 112 input and 64 output tokens. First token
excludes model loading. Wall time includes it. RSS includes file-backed
weights, measured with GNU time for the first four rows and sampled every
50 ms thereafter. The first run incurred 27,037 major faults, the second
5,662 and the fourth zero. Linux swap usage rose to nearly 2 GiB system-wide.
Use the warm 32,000 repeat for comparison.

| Capacity | First token (s) | Decode (tok/s) | Wall (s) | Peak RSS (GiB) |
| ---: | ---: | ---: | ---: | ---: |
| 32,000 | 10.27 | 9.15 | 19.44 | 9.86 |
| 32,768 | 4.63 | 11.68 | 13.48 | 12.02 |
| 65,536 | 3.34 | 13.27 | 9.41 | 12.04 |
| 131,072 | 3.42 | 13.24 | 9.49 | 12.06 |
| 262,144 | 3.46 | 13.18 | 9.58 | 12.09 |
| 524,288 | 3.75 | 13.26 | 9.88 | 12.14 |
| 1,000,000 | allocation failed | — | 1.16 | 3.40 |
| 32,000 repeat | 3.57 | 13.29 | 9.63 | 12.03 |
| 786,432 | 5.77 | 10.99 | 14.11 | 10.95 |
| 851,968 | 3.97 | 10.83 | 12.35 | 12.15 |
| 917,504 | allocation failed | — | 1.26 | 3.36 |
| 950,272 | allocation failed | — | 1.26 | 3.35 |
| 884,736 | 5.08 | 10.12 | 13.95 | 11.84 |
| 901,120 | 3.68 | 13.05 | 10.14 | 12.13 |
| 892,928 | 3.66 | 13.38 | 9.87 | 12.14 |

All 11 distinct successful window sizes produced byte-identical answers.
The largest successful reservation was 901,120 and the smallest failure
917,504. Single observations with varying page cache warmth cannot establish
a precise cutoff or a speed advantage for larger windows.

## Memory budget

At 262,144 positions the four reported KV buffers occupy 5,120 + 1,280
MiB for the main model and 512 + 128 MiB for NextN. This gives 27.5 KiB
per position across all buffers. Physical pages are populated on demand.
The full buffer footprint scales from 0.84 GiB at 32,000 to 1.72 GiB at
65,536, 3.44 GiB at 131,072 and 13.75 GiB at 524,288. These figures
exclude weights, recurrent state and compute buffers. At one million the
backend rounds up to 1,000,192 positions, implying about 26.23 GiB of KV
buffers alone. The first 20,483,932,160-byte allocation failed before
inference. Even a successful reservation can exceed available RAM once
the user fills the window. Linux allocation thresholds depend on system
load and memory policy.

## Real input

Use the same model, flags and response budget. At commit 194263f concatenate
docs/optimization/README.md, docs/linux.md, docs/architecture.md and
src/engine.c without separators. Take the first N Unicode characters,
prefix with "The project codename is Juniper. Read this performance report."
and append "State the project codename first, then explain the main findings."
Separate these parts with newlines. Use N = 3,700 and 10,800 independently.
For N = 97,000 split the resulting text at character 50,000, append a newline
and "Summarize this section." to the first part, then pass both parts with
two -p options. One message is limited to 65,536 bytes. The two-turn build
also logs progress after each prefill batch. The second turn reuses history.
Input counts include template tokens. The reported first-token delay includes
prompt processing. Decode covers 63 intervals per response.

| Capacity | Input processed | Used after reply | First token (s) | Decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 32,000 | 1,267 | 1,331 | 44.77 | 10.47 |
| 524,288 | 3,570 | 3,634 | 131.21 | 11.26 |
| 32,768 | 15,712 | 15,776 | 625.09 | 11.38 |
| 32,768 | 13,982 more | 29,821 | 657.00 | 10.25 |

The two-turn run took 1,295.39 s with 13.76 GiB peak sampled RSS.
Process read_bytes exceeded 112 GiB by the end of prefill. Effective
input speed fell from 25.1 to 21.3 tok/s. All three requests for the
codename returned Juniper, including the final turn where the first
answer had omitted it. This single recall check cannot establish general
answer quality. No larger occupied history was validated.

Keep 32,000 as the default and 32,768 as the cap. Target at most about
30,000 occupied positions to leave space for the next turn. Prefer small
incremental messages for interactive use. The observed read volume and
latency already make large document ingestion expensive at this size.
