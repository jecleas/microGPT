#!/usr/bin/env python3
"""Produce reference tokens and logits in models/reference/.

    python3 scripts/reference.py stories260k stories15m   # original run.c; needs gcc
    python3 scripts/reference.py smollm2-135m gpt2 qwen2.5-0.5b   # Hugging Face; needs torch, transformers

Each .bin file holds N int32 input tokens, then N * vocabulary float32 logits.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from settings import MODELS, ROOT

OUT = MODELS / "reference"
STORIES = {"stories260k": 512, "stories15m": 256}  # steps: the full context of each model
STEPS = 200
HF = {
    "smollm2-135m": "Why is the sky blue?",
    "qwen2.5-0.5b": "Why is the sky blue?",
    "gpt2": "The old lighthouse keeper opened the door and",
}


def read_json(name):
    return json.loads((ROOT / "tests" / name).read_text(encoding="utf-8"))


def stories(models):
    exe = OUT / "reference"
    subprocess.run(["gcc", "-O2", "-w", "-I", MODELS / "llama2c", "-o", exe,
                    ROOT / "scripts" / "reference.c", "-lm"], check=True)
    strings = read_json("strings.json")
    stdin = b"".join(s.encode() + b"\0" for s in strings)
    jobs = []
    for model in models:
        paths = [MODELS / model / "model.bin", MODELS / model / "tokenizer.bin"]
        out = subprocess.run([exe, "tokens", *paths], input=stdin, stdout=subprocess.PIPE, check=True)
        ids = [[int(i) for i in line.split()] for line in out.stdout.decode().splitlines()]
        assert len(ids) == len(strings)
        (OUT / f"{model}-tokens.json").write_text(json.dumps(ids))
        for name, temp in [("greedy", "0"), ("sampled", "1")]:
            jobs.append([exe, "logits", *paths, str(STORIES[model]), temp, OUT / f"{model}-{name}.bin"])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda j: subprocess.run(j, check=True), jobs))


def hugging_face(model_id):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = MODELS / model_id
    raw = Tokenizer.from_file(str(folder / "tokenizer.json"))
    raw.encode_special_tokens = True  # special tokens typed as text stay text
    ids = [raw.encode(s, add_special_tokens=False).ids for s in read_json("strings.json")]
    (OUT / f"{model_id}-tokens.json").write_text(json.dumps(ids))

    prompt = raw.encode(HF[model_id], add_special_tokens=False).ids
    if (folder / "tokenizer_config.json").exists():
        tok = AutoTokenizer.from_pretrained(folder)

        def render(messages):
            text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            return tok(text, add_special_tokens=False)["input_ids"]
        (OUT / f"{model_id}-chats.json").write_text(json.dumps([render(c) for c in read_json("chats.json")]))
        prompt = render([{"role": "user", "content": HF[model_id]}])

    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
    assert all(p.dtype == torch.float32 for p in model.parameters())
    torch.manual_seed(1234)
    with torch.inference_mode():
        for name, sampling in [("greedy", {"do_sample": False}),
                               ("sampled", {"do_sample": True, "temperature": 1.0, "top_p": 0.9, "top_k": 0})]:
            tokens = model.generate(torch.tensor([prompt]), max_length=STEPS, min_length=STEPS,
                                    repetition_penalty=1.0, **sampling)
            logits = model(tokens).logits[0]
            assert tokens.shape[1] == STEPS
            with open(OUT / f"{model_id}-{name}.bin", "wb") as f:
                f.write(tokens[0].numpy().astype("<i4").tobytes())
                f.write(logits.numpy().astype("<f4").tobytes())


def main():
    names = sys.argv[1:] or [*STORIES, *HF]
    if unknown := set(names) - set(STORIES) - set(HF):
        raise SystemExit(f"Unknown: {', '.join(unknown)}")
    OUT.mkdir(parents=True, exist_ok=True)
    if chosen := [n for n in names if n in STORIES]:
        stories(chosen)
    for name in names:
        if name in HF:
            hugging_face(name)
    print(f"Wrote references for {', '.join(names)} to {OUT}")


if __name__ == "__main__":
    main()
