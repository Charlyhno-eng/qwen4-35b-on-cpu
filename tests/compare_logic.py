"""Show changes in a small greedy reasoning probe, separately from speed tests."""

import argparse
import difflib
import subprocess
import sys
from pathlib import Path


FIRST = (
    ("Paul a 17 billes, en donne 6 et en gagne 4. Combien lui en reste-t-il ?", "15"),
    ("Zoé arrive avant Léa, Léa arrive avant Tom. Qui arrive en dernier ?", "Tom"),
    ("Toutes les tulipes du jardin sont rouges. Une fleur du jardin est rouge. "
     "Est-ce forcément une tulipe ?", "Non"),
    ("Que vaut en Python sum(range(1, 5)) ?", "10"),
    ("Combien de minutes entre 9 h 45 et 10 h 20 ?", "35"),
)
SECOND = (
    ("Un livre coûte 40 euros puis son prix baisse de 25 %. Quel est le nouveau prix ?", "30"),
    ("Alice est plus âgée que Benoît. Clara est plus jeune que Benoît. Qui est la plus jeune ?", "Clara"),
    ("Que vaut en Python len([2,4,2]) ?", "3"),
    ("Le bus part à 14 h 50 et le trajet dure 35 minutes. Heure d’arrivée ?", "15 h 25"),
    ("Chaque carré est un rectangle. Un rectangle quelconque est-il nécessairement un carré ?", "Non"),
)
CASES = (
    ("Réponds aux cinq questions en une liste numérotée, sans explication.", FIRST),
    ("Donne une réponse courte par question dans une liste numérotée.", SECOND),
)


def answer(binary, model, prompt):
    command = [str(binary.resolve()), "--model", str(model), "-c", "32768", "-t", "4",
               "-s", "412", "-n", "224", "-g", "-p", prompt]
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, encoding="utf-8")
    if not result.stdout.strip():
        raise ValueError(f"{binary} returned no visible answer")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Qwen4-35B-A3B UD-IQ3_XXS GGUF")
    parser.add_argument("baseline", type=Path, help="Reference qwen4-35b-on-cpu-bench executable")
    parser.add_argument("candidate", type=Path, help="Experimental qwen4-35b-on-cpu-bench executable")
    args = parser.parse_args()
    changed = False
    for instruction, questions in CASES:
        prompt = instruction + " " + " ".join(
            f"{i}. {question}" for i, (question, _) in enumerate(questions, 1)
        )
        before = answer(args.baseline, args.model, prompt)
        after = answer(args.candidate, args.model, prompt)
        print(prompt)
        print("Expected answers in order", [key for _, key in questions])
        print("Reference reply")
        print(before)
        # Compare explanations and formatting too. Review correctness separately.
        if before != after:
            changed = True
            sys.stdout.writelines(difflib.unified_diff(
                before.splitlines(True), after.splitlines(True), "baseline", "candidate"))
        else:
            print("Identical visible replies")
    return int(changed)


if __name__ == "__main__":
    sys.exit(main())
