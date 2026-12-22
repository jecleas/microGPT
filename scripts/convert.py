#!/usr/bin/env python3
"""Quantise a model and split it into files no bigger than MAX_BYTES.

    python3 scripts/convert.py stories15m
    python3 scripts/convert.py stories15m --dtype f32 --out models/f32   # for tests

Weight matrices become symmetric int8 with one float32 scale per row. Norms stay
float32. A tensor's rows can be spread over several files; the manifest lists each
part as {file, offset, rows: [start, end]}, plus scale_offset for int8 parts.
All float32 data starts on a 4-byte boundary.
"""
import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np

from settings import DIST_MODELS, MAX_BYTES, MODELS

KARPATHY = "https://huggingface.co/karpathy/tinyllamas"
MODEL_INFO = {
    "stories260k": {
        "name": "TinyStories 260K",
        "license": "MIT",
        "source": f"{KARPATHY}/tree/main/stories260K",
        "expect": {"dim": 64, "n_layers": 5, "n_heads": 8, "context": 512, "vocab_size": 512},
    },
    "stories15m": {
        "name": "TinyStories 15M",
        "license": "MIT",
        "source": f"{KARPATHY}/blob/main/stories15M.bin",
        "expect": {"dim": 288, "n_layers": 6, "n_heads": 6, "context": 256, "vocab_size": 32000},
    },
}


def read_llama2c(path):
    """Return (config, tensors) from a llama2.c checkpoint. Order follows run.c."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    dim, hidden, layers, heads, kv_heads, vocab, ctx = struct.unpack("<7i", data[:28].tobytes())
    tied, vocab = vocab > 0, abs(vocab)
    floats = data[28:].view("<f4")
    head = dim // heads
    kv = head * kv_heads
    pos = 0

    def take(*shape):
        nonlocal pos
        n = int(np.prod(shape))
        out = floats[pos:pos + n].reshape(shape)
        if out.size != n:
            raise SystemExit(f"{path} is too short")
        pos += n
        return out

    t = {"embed": take(vocab, dim)}
    grouped = {}
    # Grouped by type across all layers, not layer by layer.
    for name, shape in [
        ("attn_norm", (dim,)), ("wq", (dim, dim)), ("wk", (kv, dim)), ("wv", (kv, dim)),
        ("wo", (dim, dim)), ("ffn_norm", (dim,)), ("w1", (hidden, dim)),
        ("w2", (dim, hidden)), ("w3", (hidden, dim)),
    ]:
        grouped[name] = take(layers, *shape)
    for i in range(layers):
        for name, arr in grouped.items():
            t[f"layers.{i}.{name}"] = arr[i]
    t["norm"] = take(dim)
    take(ctx, head)  # legacy RoPE tables: cos then sin, ctx * head / 2 each
    if not tied:
        t["output"] = take(vocab, dim)
    if pos != floats.size:
        raise SystemExit(f"{path}: {floats.size - pos} floats left over; layout not understood")

    config = {
        "dim": dim, "hidden_dim": hidden, "n_layers": layers, "n_heads": heads,
        "n_kv_heads": kv_heads, "vocab_size": vocab, "context": ctx,
        "norm_eps": 1e-5, "rope_theta": 10000.0, "rope_layout": "pairs",
        "tied_embeddings": tied,
    }
    return config, t


def quantise(w):
    """Symmetric int8, one scale per row."""
    peak = np.abs(w).max(axis=1)
    scale = np.where(peak > 0, peak / 127, 1).astype("<f4")
    q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


class Writer:
    def __init__(self, model, dtype, out, max_bytes):
        self.model, self.dtype, self.out, self.max = model, dtype, out, max_bytes
        self.files, self.tensors = [], {}

    def dtype_of(self, w):
        return "q8" if self.dtype == "q8" and w.ndim == 2 else "f32"

    def row_bytes(self, w):
        cols = w.shape[1] if w.ndim == 2 else 1
        return cols + 4 if self.dtype_of(w) == "q8" else cols * 4

    def write(self, suffix, kind, layer, items):
        """Write one file from [(name, tensor, start_row, end_row)]."""
        name = f"{self.model}-{suffix}.bin"
        buf = bytearray()

        def put(arr):
            buf.extend(b"\0" * (-len(buf) % 4))
            at = len(buf)
            buf.extend(arr.tobytes())
            return at

        for tname, w, a, b in items:
            dtype = self.dtype_of(w)
            entry = self.tensors.setdefault(
                tname, {"name": tname, "shape": list(w.shape), "dtype": dtype, "parts": []})
            part = {"file": name, "rows": [a, b]}
            if dtype == "q8":
                q, scale = quantise(np.asarray(w[a:b]))
                part["scale_offset"] = put(scale)
                part["offset"] = put(q)
            else:
                part["offset"] = put(np.asarray(w[a:b], dtype="<f4"))
            entry["parts"].append(part)
        if len(buf) > self.max:
            raise SystemExit(f"{name} is {len(buf):,} bytes, over the limit of {self.max:,}")
        (self.out / name).write_bytes(buf)
        info = {"name": name, "size": len(buf), "sha256": hashlib.sha256(buf).hexdigest(),
                "kind": kind}
        if layer is not None:
            info["layer"] = layer
        self.files.append(info)

    def write_table(self, suffix, kind, tname, w):
        """Split one big tensor evenly by whole rows."""
        per_file = self.max // self.row_bytes(w)
        n = -(-w.shape[0] // per_file)
        edges = [w.shape[0] * i // n for i in range(n + 1)]
        for i in range(n):
            self.write(f"{suffix}-{i}", kind, None, [(tname, w, edges[i], edges[i + 1])])

    def write_layer(self, layer, tensors):
        """One file if it fits. Otherwise split by whole tensors, then by rows."""
        groups, room = [[]], self.max
        pad = 8  # worst-case alignment padding per item
        for tname, w in tensors:
            row, rows = self.row_bytes(w), w.shape[0]
            if rows * row + pad > room and rows * row + pad <= self.max:
                groups.append([])
                room = self.max
            a = 0
            while a < rows:
                b = min(rows, a + max(0, room - pad) // row)
                if b == a:
                    if room == self.max:
                        raise SystemExit(f"One row of {tname} does not fit in {self.max:,} bytes")
                    groups.append([])
                    room = self.max
                    continue
                groups[-1].append((tname, w, a, b))
                room -= (b - a) * row + pad
                a = b
        for i, items in enumerate(groups):
            part = f"-part-{i}" if len(groups) > 1 else ""
            self.write(f"layer-{layer}{part}", "layer", layer, items)


def convert(model, dtype="q8", out=DIST_MODELS, max_bytes=MAX_BYTES):
    info, src, out = MODEL_INFO[model], MODELS / model, Path(out)
    config, tensors = read_llama2c(src / "model.bin")
    for key, want in info["expect"].items():
        if config[key] != want:
            raise SystemExit(f"{model}: {key} is {config[key]}, expected {want}. Stopping.")

    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{model}-*"):
        old.unlink()
    w = Writer(model, dtype, out, max_bytes)
    w.write_table("embed", "embed", "embed", tensors["embed"])
    if "output" in tensors:
        w.write_table("output", "output", "output", tensors["output"])
    last = config["n_layers"] - 1
    for i in range(config["n_layers"]):
        prefix = f"layers.{i}."
        layer = [(n, t) for n, t in tensors.items() if n.startswith(prefix)]
        w.write_layer(i, layer + ([("norm", tensors["norm"])] if i == last else []))

    tok_name = f"{model}-tokenizer.bin"
    shutil.copyfile(src / "tokenizer.bin", out / tok_name)
    tok = (out / tok_name).read_bytes()
    w.files.append({"name": tok_name, "size": len(tok),
                    "sha256": hashlib.sha256(tok).hexdigest(), "kind": "tokenizer"})
    manifest = {
        "format": 1, "id": model, "name": info["name"], "architecture": "llama",
        "license": info["license"], "source": info["source"],
        "parameters": int(sum(t.size for t in tensors.values())),
        "config": config,
        "tokenizer": {"type": "llama2c", "file": tok_name, "bos": 1, "eos": 2},
        "chat_template": "story",
        "files": w.files, "tensors": list(w.tensors.values()),
    }
    path = out / f"{model}-manifest.json"
    path.write_text(json.dumps(manifest, separators=(",", ":")))
    for f in out.glob(f"{model}-*"):
        if f.stat().st_size > max_bytes:
            raise SystemExit(f"{f.name} is {f.stat().st_size:,} bytes, over {max_bytes:,}")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+", choices=list(MODEL_INFO))
    ap.add_argument("--dtype", choices=["q8", "f32"], default="q8")
    ap.add_argument("--out", default=DIST_MODELS)
    ap.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    a = ap.parse_args()
    for model in a.models:
        m = convert(model, a.dtype, a.out, a.max_bytes)
        kinds = [f["kind"] for f in m["files"]]
        print(f"{model} ({a.dtype}): {kinds.count('embed')} embedding + {kinds.count('layer')} layer"
              f" files, {sum(f['size'] for f in m['files']):,} bytes, largest"
              f" {max(f['size'] for f in m['files']):,}")


if __name__ == "__main__":
    main()
