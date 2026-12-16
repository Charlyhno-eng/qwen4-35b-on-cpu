![qwen4-35b-on-cpu — Local inference on Linux](docs/assets/qwen4-35b-on-cpu-banner.webp)

# qwen4-35b-on-cpu

A lightweight Linux terminal chat that runs Qwen4-35B-A3B locally on the CPU. It loads the model on demand and streams replies.

On an Intel Core i7-1195G7 (4 cores, 8 threads) with 15.4 GiB of RAM and **no GPU acceleration**, Qwen4-35B-A3B UD-IQ3_XXS delivers a reported **13.19 tok/s** on short prompts. The chat defaults to a 32,000-token window and supports up to 32,768 tokens. In our [long-context test](docs/optimization/context-capacity.md), it generated **10.25 tok/s** at 29,821 tokens.

[Download Qwen4-35B-A3B UD-IQ3_XXS GGUF from Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS). Keep both files in the same directory.

## Install on Debian, Ubuntu, or Linux Mint

```sh
sudo apt update
sudo apt install build-essential cmake git libncurses-dev
git clone https://github.com/Charlyhno-eng/qwen4-35b-on-cpu.git
cd qwen4-35b-on-cpu
cmake -S . -B build
cmake --build build --target qwen4-35b-on-cpu --parallel 4
```

## Run

```sh
./build/qwen4-35b-on-cpu
```

Enter `/model` with the path to the first GGUF file. The chat remembers it for future sessions.

```text
/model /path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
```
