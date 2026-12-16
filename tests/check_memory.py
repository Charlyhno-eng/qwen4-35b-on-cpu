"""Linux memory regression checks. Supply the UD-IQ3_XXS first shard for load cycles."""
import argparse
import fcntl
import os
from pathlib import Path
import pty
import select
import struct
import subprocess
import tempfile
import termios
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", default="build/qwen4-35b-on-cpu")
parser.add_argument("--model")
args = parser.parse_args()


def snapshot(process, label, ceiling=None):
    proc = Path("/proc") / str(process.pid)
    fields = {}
    for line in (proc / "smaps_rollup").read_text().splitlines():
        if line.startswith(("Rss:", "Anonymous:")):
            key, value, _ = line.split()
            fields[key] = int(value)
    rss = fields["Rss:"]
    anon = fields["Anonymous:"]
    print(f"{label}: RSS {rss} KiB, anonymous {anon} KiB", flush=True)
    maps = (proc / "maps").read_text()
    if ceiling is not None:
        if rss > ceiling or any(name in maps for name in ("-engine.so", ".gguf", "/mini-q4-")):
            raise SystemExit(f"{label} exceeded {ceiling} KiB or retained inference mappings")
    if "/mini-q4-" in maps and anon > 1024 * 1024:
        raise SystemExit(f"{label} exceeded 1 GiB anonymous memory with mapped weights")
    return anon


def terminal(env):
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 100, 0, 0))
    with subprocess.Popen([args.binary], stdin=slave, stdout=slave, stderr=slave, env=env) as chat:
        try:
            for label, limit in (("welcome", 1024), ("editor", 8192)):
                if not select.select([master], [], [], 5)[0]:
                    raise SystemExit(f"No {label} output")
                os.read(master, 65536)
                time.sleep(.15)
                snapshot(chat, label, limit)
                if label == "welcome":
                    while select.select([master], [], [], 0)[0]:
                        os.read(master, 65536)
                    os.write(master, b"x")
            os.write(master, b"\x15/quit\r")
            if chat.wait(timeout=5):
                raise SystemExit("Terminal exit failed")
        finally:
            chat.kill()
            os.close(slave)
            os.close(master)


def cycles(env):
    env["MINI_MODEL"] = str(Path(args.model).resolve(strict=True))
    with subprocess.Popen([args.binary], env=env, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                          stdout=subprocess.DEVNULL, bufsize=0) as chat:
        def command(text, marker):
            chat.stdin.write((text + "\n").encode())
            deadline = time.monotonic() + 300
            while select.select([chat.stderr], [], [], max(0, deadline - time.monotonic()))[0]:
                line = chat.stderr.readline()
                if not line:
                    break
                if marker in line:
                    return
                if b"Could not" in line or b"required" in line:
                    raise SystemExit(line.decode())
            raise SystemExit(f"No response to {text}")

        try:
            for i in range(3):
                command("/model\n/status", b"KV cache")
                snapshot(chat, "loaded")
                if i == 0:
                    command("Quelle est la capitale du Japon ? Réponds en un mot.", b" | CPU ")
                    snapshot(chat, "first answer")
                command("/unload", b"No model loaded")
                anon = snapshot(chat, "unloaded", 32768)
                if i == 0:
                    baseline = anon
                elif anon > baseline + 4096:
                    raise SystemExit("Anonymous memory grew by more than 4 MiB")
            chat.stdin.close()
            if chat.wait(timeout=10):
                raise SystemExit("Chat failed")
        finally:
            chat.kill()


with tempfile.TemporaryDirectory() as config:
    env = dict(os.environ, XDG_CONFIG_HOME=config, TERM="xterm-256color")
    terminal(env)
    if args.model:
        cycles(env)
