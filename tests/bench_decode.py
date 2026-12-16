"""Measure single-conversation decode with the chat context."""

import argparse
import hashlib
import math
import re
import resource
import subprocess
import time
from pathlib import Path

PROMPTS = {
    "code": "Écris une fonction C qui trie un tableau puis explique son coût.",
    "explanation": "Explique en français comment fonctionne le cache de pages de Linux.",
    "prose": "Écris une scène de roman dans une gare au petit matin.",
}

EXTENDED_PROMPTS = {
    "weather": "Explique en termes simples comment les nuages se forment et pourquoi la pluie tombe.",
    "harbour": "Raconte une scène de retrouvailles entre deux amis sur le quai d'un port breton.",
    "word-count": "Écris une fonction C qui compte les mots dans un fichier et explique son coût.",
    "music": "Pourquoi les violons et les guitares ont-ils des timbres différents ?",
    "library": "Décris une journée dans une bibliothèque municipale vue par un chat.",
    "recipe": "Donne une recette de soupe au potiron pour quatre personnes.",
}


PROSE_PROMPTS = {
    "lyon": "Raconte une promenade sous la pluie à Lyon.",
    "station": PROMPTS["prose"],
    "harbour": EXTENDED_PROMPTS["harbour"],
}


def run(binary, model, questions, tokens, pack=None, threads=None, mtp=False):
    command = [str(binary.resolve()), "--model", str(model), "--context", "32000",
               "--seed", "2026", "--max-tokens", str(tokens)]
    if mtp:
        command.append("--mtp")
    if threads is not None:
        command.extend(["--threads", str(threads)])
    for prompt in questions.values():
        command.extend(["--prompt", prompt])
    if pack:
        command.extend(["--pack-q4", pack])
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_inblock
    start = time.monotonic()
    result = subprocess.run(command, capture_output=True)
    wall = time.monotonic() - start
    reads = resource.getrusage(resource.RUSAGE_CHILDREN).ru_inblock - before
    report = result.stderr.decode(errors="replace")
    stats = re.findall(r"(\d+) tokens \| ([\d.]+) tok/s \| first token ([\d.]+) s \| Context (\d+/\d+)", report)
    if (result.returncode or len(stats) != len(questions) or "Conversation context reset" in report
            or any(int(count) < 2 or float(rate) <= 0 for count, rate, _, _ in stats)):
        raise SystemExit(f"Invalid benchmark result from {binary}\n{report}")
    print(f"input {reads / 2048:.1f} MiB", flush=True)
    proposals = re.findall(r"MTP: (\d+)/(\d+) proposals accepted", report)
    if mtp and len(proposals) != len(questions):
        raise SystemExit(f"Missing draft statistics from {binary}\n{report}")
    prefill = re.findall(r"Prefill (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)", report)
    if prefill and len(prefill) != len(questions):
        raise SystemExit(f"Incomplete prefill statistics from {binary}\n{report}")
    rates = {}
    for turn, (topic, (count, rate, first, context)) in enumerate(zip(questions, stats)):
        if prefill:
            inputs, elapsed, speed = prefill[turn]
            print(f"  {topic:16} prefill {inputs} tokens in {elapsed} s ({speed} tok/s)")
        if mtp:
            accepted, attempted = proposals[turn]
            print(f"  {topic:16} {accepted}/{attempted} proposals accepted")
        print(f"  {topic:16} {count} tokens  {rate} tok/s  first {first} s  Context {context}", flush=True)
        rates[topic] = float(rate)
    # Only the gaps after each first token contribute to decode throughput.
    gaps = sum(int(count) - 1 for count, *_ in stats)
    seconds = sum((int(count) - 1) / float(rate) for count, rate, *_ in stats)
    if len(rates) > 1:
        print(f"  session ~{gaps / seconds:.2f} tok/s, minimum {min(rates.values()):.2f}", flush=True)
    return rates, hashlib.sha256(result.stdout).digest(), (gaps, seconds, gaps + len(stats), wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Qwen4-35B-A3B UD-IQ3_XXS first shard")
    parser.add_argument("--bench", type=Path, default=Path("build/qwen4-35b-on-cpu-bench"))
    parser.add_argument("--baseline", type=Path, help="compare two builds in both orders")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, help="current build worker count (default automatic)")
    parser.add_argument("--baseline-threads", type=int, help="baseline worker count (default automatic)")
    parser.add_argument("--pack-q4", choices=["q8", "q8+q6"],
                        help="use lossy packing for the current build")
    parser.add_argument("--baseline-pack-q4", choices=["q8", "q8+q6"],
                        help="also configure packing for a baseline that supports it")
    parser.add_argument("--warmup", action="store_true",
                        help="run each prompt once before measuring, checking the reply too")
    parser.add_argument("--document", type=Path,
                        help="also test each prompt after this UTF-8 document")
    parser.add_argument("--session", action="store_true",
                        help="ask consecutive questions in one process per context length")
    topics = parser.add_mutually_exclusive_group()
    topics.add_argument("--prose", action="store_true", help="measure three French fiction prompts")
    topics.add_argument("--extended", action="store_true",
                        help="use six additional topics instead of the standard three")
    parser.add_argument("--mtp", action="store_true",
                        help="verify NextN proposals on the current build")
    parser.add_argument("--baseline-mtp", action="store_true",
                        help="verify NextN proposals on the baseline build")
    parser.add_argument("--target", type=float, default=13.0,
                        help="decode target in tokens per second (default 13)")
    args = parser.parse_args()
    if not math.isfinite(args.target) or args.target <= 0:
        parser.error("--target must be finite and positive")
    if args.baseline_threads is not None and not args.baseline:
        parser.error("--baseline-threads requires --baseline")
    threads = {"current": args.threads, "baseline": args.baseline_threads}
    for name, count in threads.items():
        if count is not None and not 1 <= count <= 128:
            parser.error(f"{name} thread count must be between 1 and 128")
    if args.baseline_pack_q4 and not args.baseline:
        parser.error("--baseline-pack-q4 requires --baseline")
    if args.baseline_mtp and not args.baseline:
        parser.error("--baseline-mtp requires --baseline")
    verification = {"current": args.mtp, "baseline": args.baseline_mtp}
    modes = {"current": args.pack_q4, "baseline": args.baseline_pack_q4}
    prompts = EXTENDED_PROMPTS if args.extended else PROMPTS
    if args.prose:
        prompts = PROSE_PROMPTS
    groups = {"short": prompts}
    if args.document:
        document = args.document.read_text(encoding="utf-8").strip()
        if not document:
            parser.error("--document must contain text")
        if not args.extended:
            document = f"Document de contexte :\n{document}"
        groups["long"] = {}
        for i, (topic, question) in enumerate(prompts.items()):
            prompt = f"{document}\n\nNouvelle question : {question}"
            groups["long"][f"long-{topic}"] = question if args.session and i else prompt
    if not args.session:
        groups = {key: {key: question} for batch in groups.values() for key, question in batch.items()}
    builds = {"current": args.bench}
    if args.baseline:
        builds = {"baseline": args.baseline, **builds}
    order = list(builds)
    if args.baseline:
        order += order[::-1]
    rates = {name: [] for name in builds}
    totals = {name: [] for name in builds}
    deltas = {}
    for topic, questions in groups.items():
        outputs = {}

        def measure(name):
            mode = modes[name]
            measured, digest, timing = run(
                builds[name], args.model, questions, args.tokens, mode, threads[name], mtp=verification[name]
            )
            if outputs.setdefault(mode, digest) != digest:
                raise SystemExit(f"Seeded replies differ for {topic} in {mode or 'original'} mode")
            return measured, timing

        if args.warmup:
            print(f"{topic:12} {'warmup':9}", end=" ", flush=True)
            measure(order[0])
            if args.baseline and args.pack_q4 != args.baseline_pack_q4:
                print(f"{topic:12} {'warmup 2':9}", end=" ", flush=True)
                measure("current")
        trials = {name: [] for name in builds}
        for name in order:
            print(f"{topic:12} {name:9}", end=" ", flush=True)
            result, timing = measure(name)
            totals[name].append(timing)
            trials[name].append(result)
            rates[name].extend(result.values())
        if len(set(outputs.values())) > 1:
            print(f"{topic:12} reply changed after lossy packing")
        if args.baseline:
            # Compare adjacent runs in both orders, keeping each workload separate.
            for key in questions:
                deltas[key] = [100 * (new[key] / old[key] - 1) for new, old in
                               zip(trials["current"], trials["baseline"])]
    for name, values in rates.items():
        gaps, seconds, tokens, wall = map(sum, zip(*totals[name]))
        print(f"{name} overall decode ~{gaps / seconds:.2f} tok/s ({gaps} intervals), "
              f"including startup, prompts and shutdown {tokens / wall:.2f} tok/s ({tokens} tokens)")
        hits = sum(rate >= args.target for rate in values)
        minimum = min(values)
        excess_ms = max(0.0, 1000 / minimum - 1000 / args.target)
        print(f"{name} minimum {minimum:.2f} tok/s, {hits}/{len(values)} runs at "
              f"{args.target:g} tok/s or higher, slowest turn ~{excess_ms:.2f} ms/token over budget")
    if deltas:
        for topic, (first, second) in deltas.items():
            print(f"{topic:12} current vs baseline {first:+.2f}% and {second:+.2f}%")
        worst = min(min(pair) for pair in deltas.values())
        print(f"Worst paired change {worst:+.2f}%")


if __name__ == "__main__":
    main()
