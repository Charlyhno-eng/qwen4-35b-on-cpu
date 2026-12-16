"""Small deterministic French instruction and relevance regression suite."""
import argparse
import json
import subprocess
from pathlib import Path

CASES = [
    ("extraction", "Livraison A lundi, B jeudi, C mardi. Quel jour arrive B ? Un mot.", "jeudi"),
    ("calcul", "Un bus transporte 23 personnes. 7 descendent et 4 montent. Combien restent à bord ? Donne uniquement le nombre.", "20"),
    ("tri", "Trie 13, 2 et 8 en ordre croissant. Réponds uniquement par un tableau JSON.", [2, 8, 13]),
    ("correction", "Le colis était prévu à Nantes. Rectification : il part à Lille. Donne seulement la destination finale.", "lille"),
    ("inconnu", "Le rapport indique la température mais aucune humidité. Quel est le taux d’humidité ? Si absent, écris seulement INCONNU.", "inconnu"),
    ("code", "En Python, que renvoie 'abcdef'[1:5:2] ? Donne uniquement les caractères, sans guillemets.", "bd"),
    ("structure", "Écris uniquement un objet JSON avec la clé ville valant Lyon et la clé stock valant le nombre 7.", {"ville": "Lyon", "stock": 7}),
    ("logique", "Ana est plus grande que Lou. Lou est plus grande que Tom. Qui est le plus petit ? Donne seulement le prénom.", "tom"),
]


def correct(answer, expected):
    if isinstance(expected, str):
        return answer.strip().rstrip(".").casefold() == expected
    try:
        actual = json.loads(answer)
    except ValueError:
        return False
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def content_correct(answer, expected):
    lines = answer.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```", "```json") and lines[-1] == "```":
        answer = "\n".join(lines[1:-1])
    return correct(answer, expected)


def evaluate(args, packed):
    command = [args.binary, "--model", args.model, "--context", "32000",
               "--seed", "2026", "--greedy", "--max-tokens", "32", "--reset-between", "--framed"]
    if packed:
        command.extend(["--pack-q4", args.pack])
    for _, prompt, _ in CASES:
        command.extend(["--prompt", prompt])
    output = subprocess.check_output(command).decode(errors="replace").split("\x1e")
    if len(output) != len(CASES) + 1 or output[-1].strip():
        raise ValueError("Invalid benchmark framing")
    return [s.strip() for s in output[:-1]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/qwen4-35b-on-cpu-bench"))
    parser.add_argument("--pack", choices=["q8", "q8+q6"], default="q8+q6")
    args = parser.parse_args()
    original = evaluate(args, False)
    converted = evaluate(args, True)
    before = after = content_before = content_after = 0
    for (name, _, expected), a, b in zip(CASES, original, converted):
        left, right = correct(a, expected), correct(b, expected)
        before += left
        after += right
        content_before += content_correct(a, expected)
        content_after += content_correct(b, expected)
        print(f"{name}: {int(left)} -> {int(right)} | {a!r} -> {b!r}")
    print(f"Strict: original {before}/{len(CASES)}, {args.pack} {after}/{len(CASES)}")
    print(f"Allow JSON fences: original {content_before}/{len(CASES)}, {args.pack} {content_after}/{len(CASES)}")
