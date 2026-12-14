# qwen4-35b-on-cpu

## Project goal

Run the local Qwen4-35B-A3B text model (UD-IQ3_XXS GGUF) in a lightweight Linux chat for IoT hardware. The application is written in C11, runs in the terminal, and calls llama.cpp through its C API.

Keep RAM usage as low as possible, especially at the terminal welcome screen. Defer loading the inference engine and opening the model until the user submits a question or chooses a GGUF.

## Current behavior

- The user can queue the first question while the model loads. Responses stream as they are generated, generation can be stopped, and the context is reused across turns.
- The interface reports tokens per second, resident memory, and process CPU usage.
- The application takes no launch arguments. Use interactive chat in a terminal or redirect input and output for scripting. Use the separate `qwen4-35b-on-cpu-bench` target for performance experiments.
- Run model performance experiments only with Qwen4-35B-A3B UD-IQ3_XXS.
- Optimize single-conversation decode throughput in tokens per second on natural responses. Use ordinary prompts such as explanations, prose, and code. Exclude forced repetition workloads and optimizations whose benefit depends on repeated phrases.

## Local testing

- Use `/model <path>` to select and remember a local GGUF. Set `MINI_MODEL` to override that choice at launch. Pass the Qwen4-35B-A3B UD-IQ3_XXS test model explicitly with `--model` to `qwen4-35b-on-cpu-bench`.

## Documentation

- Keep the root `README.md` limited to the banner, the project title, a brief description, the model download link, the installation and launch commands in that order, and the `/model` command.
- Store all other project documentation as Markdown under `docs/`.
- Use the [documentation index](docs/README.md) to find the Linux usage and architecture guides.
- For performance work, read [the optimization summary](docs/optimization/README.md) first. Open individual reports only when their experiment is relevant. Keep performance notes under `docs/optimization/` and update the summary with the change, benchmark conditions, before/after results and decision.
