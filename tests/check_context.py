"""Exercise the small-context rollover on the two-shard UD-IQ3_XXS model."""
import argparse
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", required=True)
args = parser.parse_args()
questions = [
    "Les oiseaux migrateurs parcourent de grandes distances au printemps et en automne, "
    "certains franchissent les montagnes et les océans pour trouver des conditions favorables "
    "à leur survie. Résume en trois mots.",
    "Mon prénom est Lucie. Réponds OK.",
    "Peux-tu me rappeler mon prénom ? Réponds seulement par le prénom.",
]
command = ["build/qwen4-35b-on-cpu-bench", "--model", args.model, "--context", "192",
           "--max-tokens", "10", "--pack-q4", "q8+q6", "--mtp", "--seed", "2026", "--greedy", "--framed"]
for question in questions:
    command.extend(["--prompt", question])
run = subprocess.run(command, capture_output=True, check=True, text=True)
print(run.stderr)
answers = run.stdout.split("\x1e")
if (len(answers) != 4 or "Lucie" not in answers[2]
        or "Conversation context reset" not in run.stderr.partition("Turn 3/3")[2]):
    raise SystemExit(f"Recent exchange lost or no rollover: {answers}")
print("Recent exchange recovered:", answers[2].strip())
