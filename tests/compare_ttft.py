"""Alternate two qwen4-35b-on-cpu-bench builds and check both turns byte for byte."""

import argparse
from pathlib import Path
import subprocess
import tempfile
import time


def measure(binary, model, prompt):
    command = [binary.resolve(), "--model", model, "-c", "32768", "-t", "4", "-s", "412",
               "-n", "144", "-p", prompt, "-p", "Donne un exemple concret."]
    # Keep diagnostics separate without blocking on a full stderr pipe.
    with tempfile.TemporaryFile() as log:
        start = time.monotonic()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log,
                              bufsize=0) as process:
            first = process.stdout.read(1)
            visible = time.monotonic() - start
            rest, _ = process.communicate()
        wall = time.monotonic() - start
        log.seek(0)
        stats = log.read().decode().strip()
    if process.returncode or not first:
        raise RuntimeError(f"{binary} failed or returned no text\n{stats}")
    print(f"{binary}   stdout {visible:.3f} s   wall {wall:.3f} s\n{stats}", flush=True)
    return first + rest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Qwen4-35B-A3B UD-IQ3_XXS GGUF")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    prompts = [
        ("C", "Write a C function to merge two sorted lists and explain it."),
        ("French", "Explique pourquoi il fait plus chaud en ville la nuit."),
    ]
    for repeat in range(2):
        for i, (name, prompt) in enumerate(prompts):
            print(f"{name}, pair {repeat + 1}", flush=True)
            order = [args.baseline, args.candidate]
            if (i + repeat) % 2 == 0:
                order.reverse()
            first, second = [measure(binary, args.model, prompt) for binary in order]
            if first != second:
                raise RuntimeError(f"Different output for {name}, pair {repeat + 1}")


if __name__ == "__main__":
    main()
