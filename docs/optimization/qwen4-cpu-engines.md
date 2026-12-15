# CPU inference options for Qwen4-35B-A3B

## Which results transfer to this machine?

[llama-modchip](https://github.com/synchopate/llama-modchip) reports
29.54 to 40.20 tok/s on a Ryzen 9 9955HX with MaxQ-16GB and one-bit
screening for the MTP draft head. The authors report 44.02 tok/s when
screening both heads. These figures compare configurations on that CPU.
They do not estimate the effect on UD-IQ3_XXS or on a four-core Tiger Lake.

The screening method ranks the vocabulary using signs and recomputes
256 scores using the actual weights. An omitted token can still belong to
the true top 50 used by our sampler. A safer experiment would restrict
screening to the draft, keep the full target projection and compare each
proposed token with the actual seeded sample. Measure the extra memory
for the sign index, the time to restore state after rejection, and the
acceptance rate separately for each topic. Our [previous probe](README.md#speculative-decoding-feasibility)
matched only 30 of 63 prose tokens. At that rate even a free draft with
the old 160 ms verification time would yield about 9.23 tok/s before
rollback. Verification with the chat's current Q4 conversion needs a new
measurement before investing in the draft head.

The [ik_llama.cpp Qwen4 measurements](https://huggingface.co/ji-farthing/Qwen4-35B-A3B-ik-llama-GGUF)
use GB10 GPU offload and different files. Keeping the per-layer embedding
table on disk is relevant here. Our engine already memory maps the GGUF
and reads embedding rows on demand. A [CPU llama.cpp test](https://www.rakibulinux.com/blogs/qwen4-35b-a3b-self-host-cpu-llama-cpp)
uses UD-Q2_K_XL and six performance cores. This i7 has four physical
cores, so running six workers also uses simultaneous multithreading.

## Local experiments

Use the first UD-IQ3_XXS shard for `model`. Compare thread counts with
the same binary and the chat's in-memory conversion on both sides.

```sh
python3 tests/bench_decode.py --model "$model" --session --warmup \
  --baseline build/qwen4-35b-on-cpu-bench --baseline-threads 4 --threads 6 \
  --baseline-pack-q4 q8+q6 --pack-q4 q8+q6
```

For the cache experiment, llama-modchip uses non-temporal hints during
single-token decoding. Its reported 64 MiB L3 exceeds this i7's 12 MiB.
Our temporary AVX2 Q4_0 × Q8_0 prototype inserted the following line
inside the block loop in `ggml_vec_dot_q4_0_q8_0` before computing scales.
This applies to all calls through that kernel, including any during prefill.
The compiled function contained `prefetchnta`.

```c
if (ib + 16 < nb) __builtin_prefetch(x + ib + 16, 0, 0);
```

The hint requests a block 288 bytes ahead with low cache locality.
The processor can ignore it. The extra instructions and overlapping
requests can also cost more than any reduction in cache misses.
