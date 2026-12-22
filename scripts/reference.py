#!/usr/bin/env python3
"""Produce reference tokens and logits in models/reference/, using the original run.c."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from settings import MODELS, ROOT

OUT = MODELS / "reference"
STEPS = {"stories260k": 512, "stories15m": 256}  # the full context of each model


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exe = OUT / "reference"
    subprocess.run(["gcc", "-O2", "-w", "-I", MODELS / "llama2c", "-o", exe,
                    ROOT / "scripts" / "reference.c", "-lm"], check=True)
    strings = json.loads((ROOT / "tests" / "strings.json").read_text(encoding="utf-8"))
    stdin = b"".join(s.encode() + b"\0" for s in strings)

    jobs = []
    for model, steps in STEPS.items():
        paths = [MODELS / model / "model.bin", MODELS / model / "tokenizer.bin"]
        out = subprocess.run([exe, "tokens", *paths], input=stdin, stdout=subprocess.PIPE, check=True)
        ids = [[int(i) for i in line.split()] for line in out.stdout.decode().splitlines()]
        assert len(ids) == len(strings)
        (OUT / f"{model}-tokens.json").write_text(json.dumps(ids))
        for name, temp in [("greedy", "0"), ("sampled", "1")]:
            jobs.append([exe, "logits", *paths, str(steps), temp, OUT / f"{model}-{name}.bin"])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda j: subprocess.run(j, check=True), jobs))
    print(f"Wrote {len(strings)} token lists and {len(jobs)} logit files to {OUT}")


if __name__ == "__main__":
    main()
