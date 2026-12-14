"""Measure single-conversation decode with the chat context and automatic threads."""

import argparse
import hashlib
import re
import resource
import subprocess
from pathlib import Path

PROMPTS = {
    "code": "Écris une fonction C qui trie un tableau puis explique son coût.",
    "explanation": "Explique en français comment fonctionne le cache de pages de Linux.",
    "prose": "Écris une scène de roman dans une gare au petit matin.",
}


def run(binary, model, prompt, tokens):
    command = [str(binary.resolve()), "--model", str(model), "--context", "32000",
               "--seed", "2026", "--max-tokens", str(tokens), "--prompt", prompt]
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_inblock
    result = subprocess.run(command, capture_output=True)
    reads = resource.getrusage(resource.RUSAGE_CHILDREN).ru_inblock - before
    report = result.stderr.decode(errors="replace")
    stats = re.search(r"(\d+) tokens \| ([\d.]+) tok/s \| first token ([\d.]+) s", report)
    if result.returncode or not stats or int(stats[1]) < 2 or float(stats[2]) <= 0:
        raise SystemExit(f"Invalid benchmark result from {binary}\n{report}")
    print(f"{stats[1]} tokens  {stats[2]} tok/s  first {stats[3]} s  "
          f"input {reads / 2048:.1f} MiB", flush=True)
    return float(stats[2]), hashlib.sha256(result.stdout).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Qwen4-35B-A3B UD-IQ3_XXS first shard")
    parser.add_argument("--bench", type=Path, default=Path("build/qwen4-35b-on-cpu-bench"))
    parser.add_argument("--baseline", type=Path, help="compare two builds in both orders")
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    builds = {"current": args.bench}
    if args.baseline:
        builds = {"baseline": args.baseline, **builds}
    order = list(builds)
    if args.baseline:
        order += order[::-1]
    rates = {name: [] for name in builds}
    for topic, prompt in PROMPTS.items():
        outputs = set()
        for name in order:
            print(f"{topic:12} {name:9}", end=" ", flush=True)
            rate, digest = run(builds[name], args.model, prompt, args.tokens)
            outputs.add(digest)
            rates[name].append(rate)
        if len(outputs) != 1:
            raise SystemExit(f"Seeded replies differ for {topic}")
    for name, values in rates.items():
        hits = sum(rate >= 10 for rate in values)
        print(f"{name} minimum {min(values):.2f} tok/s, {hits}/{len(values)} runs at 10 tok/s or higher")


if __name__ == "__main__":
    main()
