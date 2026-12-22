#!/usr/bin/env python3
"""Quantise a model and split it into files no bigger than MAX_BYTES.

    python3 scripts/convert.py stories15m
    python3 scripts/convert.py smollm2-135m gpt2 qwen2.5-0.5b
    python3 scripts/convert.py stories15m --dtype f32 --out models/f32   # for tests

Weight matrices become symmetric int8 (one float32 scale per row) or group-32
symmetric int4 (two nibbles per byte, one float16 scale per 32 weights). Norms
and biases stay float32. A tensor's rows can be spread over several files; the
manifest lists each part as {file, offset, rows: [start, end]}, plus
scale_offset for quantised parts. All float32/float16 data starts on a 4-byte
boundary.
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
HF = "https://huggingface.co"
Q4_GROUP = 32

MODEL_INFO = {
    "stories260k": {
        "name": "TinyStories 260K",
        "format": "llama2c",
        "default_dtype": "q8",
        "chat_template": "story",
        "license": "MIT",
        "source": f"{KARPATHY}/tree/main/stories260K",
        "expect": {"dim": 64, "n_layers": 5, "n_heads": 8, "context": 512, "vocab_size": 512},
    },
    "stories15m": {
        "name": "TinyStories 15M",
        "format": "llama2c",
        "default_dtype": "q8",
        "chat_template": "story",
        "license": "MIT",
        "source": f"{KARPATHY}/blob/main/stories15M.bin",
        "expect": {"dim": 288, "n_layers": 6, "n_heads": 6, "context": 256, "vocab_size": 32000},
    },
    "smollm2-135m": {
        "name": "SmolLM2 135M",
        "format": "hf",
        "default_dtype": "q8",  # int4 agrees with float32 on only 67-71% of top tokens, int8 on 94-96%
        "chat_template": "chatml",
        "pre_tokenizer": "gpt2_digits",
        "normalizer": None,
        "system_prompt": "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
        "license": "Apache-2.0",
        "source": f"{HF}/HuggingFaceTB/SmolLM2-135M-Instruct",
        "expect": {"dim": 576, "n_layers": 30, "n_heads": 9, "n_kv_heads": 3, "hidden_dim": 1536,
                   "vocab_size": 49152, "rope_theta": 100000, "tied_embeddings": True},
    },
    "gpt2": {
        "name": "GPT-2 small",
        "format": "gpt2",
        "default_dtype": "q8",
        "chat_template": "text",
        "pre_tokenizer": "gpt2",
        "normalizer": None,
        "license": "MIT",
        "source": f"{HF}/openai-community/gpt2",
        "expect": {"dim": 768, "n_layers": 12, "n_heads": 12, "context": 1024, "vocab_size": 50257},
    },
    "qwen2.5-0.5b": {
        "name": "Qwen2.5 0.5B",
        "format": "hf",
        "default_dtype": "q8",  # int4 agrees with float32 on only 72-80% of top tokens, int8 on 96-97%
        "chat_template": "chatml",
        "pre_tokenizer": "qwen2",
        "normalizer": "nfc",
        "system_prompt": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        "license": "Apache-2.0",
        "source": f"{HF}/Qwen/Qwen2.5-0.5B-Instruct",
        "expect": {"dim": 896, "n_layers": 24, "n_heads": 14, "n_kv_heads": 2, "hidden_dim": 4864,
                   "vocab_size": 151936, "rope_theta": 1000000, "tied_embeddings": True},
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


def _decode_safetensor(buf, info):
    a, b = info["data_offsets"]
    raw = buf[a:b]
    dtype = info["dtype"]
    shape = tuple(info["shape"])
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        arr = (u16.astype(np.uint32) << 16).view("<f4")
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4")
    else:
        raise SystemExit(f"Unsupported safetensors dtype: {dtype}")
    return arr.reshape(shape)


def open_safetensors(path):
    """Return (tensor names, function that reads one tensor as float32)."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    header_len = struct.unpack("<Q", data[:8].tobytes())[0]
    header = json.loads(data[8:8 + header_len].tobytes().decode("utf-8"))
    header.pop("__metadata__", None)
    body = data[8 + header_len:]

    def get(key):
        if key not in header:
            raise SystemExit(f"{path}: missing tensor {key}")
        return _decode_safetensor(body, header[key])

    return set(header), get


def read_hf(src):
    """Return (config, tensors) from a HuggingFace safetensors directory."""
    cfg = json.loads((src / "config.json").read_text())
    path = src / "model.safetensors"
    header, get = open_safetensors(path)

    n_layers = int(cfg["num_hidden_layers"])
    tied = bool(cfg.get("tie_word_embeddings", False))
    t = {"embed": get("model.embed_tokens.weight")}
    layer_map = [
        ("attn_norm", "input_layernorm.weight", True),
        ("wq", "self_attn.q_proj.weight", True),
        ("bq", "self_attn.q_proj.bias", False),
        ("wk", "self_attn.k_proj.weight", True),
        ("bk", "self_attn.k_proj.bias", False),
        ("wv", "self_attn.v_proj.weight", True),
        ("bv", "self_attn.v_proj.bias", False),
        ("wo", "self_attn.o_proj.weight", True),
        ("ffn_norm", "post_attention_layernorm.weight", True),
        ("w1", "mlp.gate_proj.weight", True),
        ("w2", "mlp.down_proj.weight", True),
        ("w3", "mlp.up_proj.weight", True),
    ]
    for i in range(n_layers):
        for local, hf_name, required in layer_map:
            key = f"model.layers.{i}.{hf_name}"
            if key in header:
                t[f"layers.{i}.{local}"] = get(key)
            elif required:
                raise SystemExit(f"{path}: missing tensor {key}")
    t["norm"] = get("model.norm.weight")
    if not tied or "lm_head.weight" in header:
        if "lm_head.weight" in header:
            t["output"] = get("lm_head.weight")
            tied = False

    config = {
        "dim": int(cfg["hidden_size"]),
        "hidden_dim": int(cfg["intermediate_size"]),
        "n_layers": n_layers,
        "n_heads": int(cfg["num_attention_heads"]),
        "n_kv_heads": int(cfg.get("num_key_value_heads", cfg["num_attention_heads"])),
        "vocab_size": int(cfg["vocab_size"]),
        "context": int(cfg.get("max_position_embeddings", 2048)),
        "norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
        "rope_theta": float(cfg.get("rope_theta", 10000.0)),
        "rope_layout": "half",
        "tied_embeddings": tied,
    }
    return config, t


def read_gpt2(folder):
    c = json.loads((folder / "config.json").read_text())
    if (c["model_type"], c["activation_function"]) != ("gpt2", "gelu_new"):
        raise SystemExit("config.json does not describe a GPT-2 model with gelu_new. Stopping.")
    names, get = open_safetensors(folder / "model.safetensors")
    src = {name: get(name) for name in names}
    t = {"embed": src.pop("wte.weight"), "positions": src.pop("wpe.weight")}
    for i in range(c["n_layer"]):
        src.pop(f"h.{i}.attn.bias")  # the causal mask, not a weight
        layer = {}
        for ours, theirs in {"norm1": "ln_1", "norm2": "ln_2"}.items():
            layer[ours] = src.pop(f"h.{i}.{theirs}.weight")
            layer[ours + "_bias"] = src.pop(f"h.{i}.{theirs}.bias")
        # Conv1D weights are stored as (inputs, outputs), so transpose them. Queries,
        # keys and values share one matrix.
        qkv = src.pop(f"h.{i}.attn.c_attn.weight").T
        bias = src.pop(f"h.{i}.attn.c_attn.bias")
        for j, name in enumerate(("wq", "wk", "wv")):
            part = slice(j * c["n_embd"], (j + 1) * c["n_embd"])
            layer[name], layer[name + "_bias"] = qkv[part], bias[part]
        for ours, theirs in {"wo": "attn.c_proj", "w_in": "mlp.c_fc", "w_out": "mlp.c_proj"}.items():
            layer[ours] = src.pop(f"h.{i}.{theirs}.weight").T
            layer[ours + "_bias"] = src.pop(f"h.{i}.{theirs}.bias")
        t |= {f"layers.{i}.{k}": v for k, v in layer.items()}
    t["norm"], t["norm_bias"] = src.pop("ln_f.weight"), src.pop("ln_f.bias")
    if src:
        raise SystemExit(f"Unused tensors: {', '.join(src)}")
    config = {
        "dim": c["n_embd"], "hidden_dim": 4 * c["n_embd"], "n_layers": c["n_layer"],
        "n_heads": c["n_head"], "vocab_size": c["vocab_size"], "context": c["n_positions"],
        "norm_eps": c["layer_norm_epsilon"],
    }
    return config, t


# The pre-tokenisers in tokenizer.json that src/tokenizer-bpe.js implements, with their normalisers.
_BYTE_LEVEL = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True}
PRE_TOKENIZERS = {
    "gpt2": (None, _BYTE_LEVEL),
    "gpt2_digits": (None, {"type": "Sequence", "pretokenizers": [
        {"type": "Digits", "individual_digits": True}, {**_BYTE_LEVEL, "use_regex": True}]}),
    "qwen2": ({"type": "NFC"}, {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "behavior": "Isolated", "invert": False, "pattern": {"Regex":
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
            r"|\s*[\r\n]+|\s+(?!\S)|\s+"}},
        {**_BYTE_LEVEL, "trim_offsets": False, "use_regex": False}]}),
}


def _gpt2_unicode_to_bytes():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def convert_bpe_tokenizer(src, out_path, info):
    """Pack a HuggingFace Byte-Level BPE tokenizer.json into a compact binary file."""
    tok = json.loads((src / "tokenizer.json").read_text())
    cfg = json.loads((src / "config.json").read_text())
    if (tok["normalizer"], tok["pre_tokenizer"]) != PRE_TOKENIZERS[info["pre_tokenizer"]]:
        raise SystemExit(f"{src}/tokenizer.json is not a {info['pre_tokenizer']} tokenizer. Stopping.")
    vocab_map = tok["model"]["vocab"]
    added = tok.get("added_tokens", [])
    u2b = _gpt2_unicode_to_bytes()

    max_id = max(
        max(vocab_map.values(), default=0),
        max((a["id"] for a in added), default=0),
    )
    vocab_bytes = [b""] * (max_id + 1)
    added_ids = {a["id"] for a in added}

    for piece, tid in vocab_map.items():
        if tid in added_ids:
            continue
        vocab_bytes[tid] = bytes(u2b[c] for c in piece)
    for a in added:
        vocab_bytes[a["id"]] = a["content"].encode("utf-8")

    # Single-byte tokens (SmolLM2 omits 21 unused control/invalid-UTF-8 bytes).
    single_bytes = {b[0]: i for i, b in enumerate(vocab_bytes) if len(b) == 1 and i not in added_ids}
    if not single_bytes:
        raise SystemExit(f"{src}: no single-byte tokens found")

    merges = []
    for entry in tok["model"]["merges"]:
        a, b = entry.split(" ") if isinstance(entry, str) else entry
        ia, ib = vocab_map[a], vocab_map[b]
        im = vocab_map[a + b]
        merges.append((ia, ib, im))

    # Special / added tokens sorted longest-first for greedy matching.
    specials = sorted(added, key=lambda x: (-len(x["content"]), x["id"]))
    special_by_str = {a["content"]: a["id"] for a in added}

    buf = bytearray()
    buf.extend(b"MBPE")
    buf.extend(struct.pack("<3I", len(vocab_bytes), len(merges), len(specials)))
    for b in vocab_bytes:
        buf.extend(struct.pack("<H", len(b)))
        buf.extend(b)
    for ia, ib, im in merges:
        buf.extend(struct.pack("<3I", ia, ib, im))
    for a in specials:
        raw = a["content"].encode("utf-8")
        buf.extend(struct.pack("<IHB", a["id"], len(raw), 1 if a.get("special") else 0))
        buf.extend(raw)

    out_path.write_bytes(buf)

    meta = {"type": "bpe", "file": out_path.name,
            "normalizer": info["normalizer"], "pre_tokenizer": info["pre_tokenizer"]}
    if info["chat_template"] != "chatml":
        return {**meta, "eos": cfg["eos_token_id"]}, bytes(buf)

    im_start = special_by_str["<|im_start|>"]
    im_end = special_by_str["<|im_end|>"]
    eos = cfg.get("eos_token_id", im_end)
    if isinstance(eos, list):
        eos = eos[0]
    stop_ids = []
    for sid in (im_end, eos, special_by_str.get("<|endoftext|>")):
        if sid is not None and sid not in stop_ids:
            stop_ids.append(sid)

    return {
        **meta,
        "bos": cfg.get("bos_token_id"),
        "eos": im_end,
        "im_start": im_start,
        "im_end": im_end,
        "stop_ids": stop_ids,
        "system_prompt": info["system_prompt"],
    }, bytes(buf)


def quantise_q8(w):
    """Symmetric int8, one float32 scale per row."""
    peak = np.abs(w).max(axis=1)
    scale = np.where(peak > 0, peak / 127, 1).astype("<f4")
    q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


def quantise_q4(w):
    """Symmetric int4 in groups of Q4_GROUP, two nibbles per byte, float16 scale per group."""
    rows, cols = w.shape
    if cols % Q4_GROUP != 0:
        raise SystemExit(f"q4 requires cols divisible by {Q4_GROUP}, got {cols}")
    groups = cols // Q4_GROUP
    g = w.reshape(rows, groups, Q4_GROUP)
    peak = np.abs(g).max(axis=-1)
    scale_f16 = np.where(peak > 0, np.maximum(peak / 7.0, 6e-5), 1.0).astype("<f2")
    scale_f32 = scale_f16.astype(np.float32)
    q = np.clip(np.rint(g / scale_f32[:, :, None]), -7, 7).astype(np.int16) + 8
    q_flat = q.reshape(rows, cols)
    packed = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale_f16.reshape(rows, groups)


class Writer:
    def __init__(self, model, dtype, out, max_bytes):
        self.model, self.dtype, self.out, self.max = model, dtype, out, max_bytes
        self.files, self.tensors = [], {}

    def dtype_of(self, w):
        if w.ndim != 2 or self.dtype == "f32":
            return "f32"
        if self.dtype == "q4" and w.shape[1] % Q4_GROUP == 0:
            return "q4"
        return "q8"

    def row_bytes(self, w):
        cols = w.shape[1] if w.ndim == 2 else 1
        dt = self.dtype_of(w)
        if dt == "q4":
            return (cols // 2) + (cols // Q4_GROUP) * 2
        if dt == "q8":
            return cols + 4
        return cols * 4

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
                tname,
                {"name": tname, "shape": list(w.shape), "dtype": dtype,
                 **({"group_size": Q4_GROUP} if dtype == "q4" else {}),
                 "parts": []},
            )
            part = {"file": name, "rows": [a, b]}
            if dtype == "q4":
                packed, scale = quantise_q4(np.asarray(w[a:b], dtype=np.float32))
                part["scale_offset"] = put(scale)
                part["offset"] = put(packed)
            elif dtype == "q8":
                q, scale = quantise_q8(np.asarray(w[a:b], dtype=np.float32))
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
        per_file = (self.max - 8) // self.row_bytes(w)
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


def load_source(model):
    """Return (config, tensors) for a downloaded model."""
    info, src = MODEL_INFO[model], MODELS / model
    if info["format"] == "llama2c":
        config, tensors = read_llama2c(src / "model.bin")
    elif info["format"] == "gpt2":
        config, tensors = read_gpt2(src)
    else:
        config, tensors = read_hf(src)
    return config, tensors


def convert(model, dtype=None, out=DIST_MODELS, max_bytes=MAX_BYTES):
    info, src, out = MODEL_INFO[model], MODELS / model, Path(out)
    dtype = dtype or info["default_dtype"]
    config, tensors = load_source(model)
    for key, want in info["expect"].items():
        if config[key] != want:
            raise SystemExit(f"{model}: {key} is {config[key]}, expected {want}. Stopping.")

    parameters = int(sum(t.size for t in tensors.values()))
    if dtype == "q8" and model == "gpt2":
        # A few columns of GPT-2's embeddings are much larger than the rest and would use up
        # every row's int8 range. Divide each column by its peak; the engine multiplies it back.
        # This lifts top-1 agreement with the float32 model from 79% to 96% on sampled text.
        columns = np.abs(tensors["embed"]).max(axis=0)
        tensors["embed"] = tensors["embed"] / columns
        tensors["embed_columns"] = columns

    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{model}-*"):
        old.unlink()
    w = Writer(model, dtype, out, max_bytes)
    for name in ("embed", "positions", "output"):
        if name in tensors:
            w.write_table(name, name, name, tensors[name])
    last = config["n_layers"] - 1
    for i in range(config["n_layers"]):
        prefix = f"layers.{i}."
        final = ("norm", "norm_bias", "embed_columns") if i == last else ()
        w.write_layer(i, [(n, t) for n, t in tensors.items() if n.startswith(prefix) or n in final])

    tok_name = f"{model}-tokenizer.bin"
    if info["format"] == "llama2c":
        shutil.copyfile(src / "tokenizer.bin", out / tok_name)
        tok = (out / tok_name).read_bytes()
        tok_meta = {"type": "llama2c", "file": tok_name, "bos": 1, "eos": 2}
    else:
        tok_meta, tok = convert_bpe_tokenizer(src, out / tok_name, info)

    w.files.append({"name": tok_name, "size": len(tok),
                    "sha256": hashlib.sha256(tok).hexdigest(), "kind": "tokenizer"})
    manifest = {
        "format": 1, "id": model, "name": info["name"], "architecture": "gpt2" if info["format"] == "gpt2" else "llama",
        "license": info["license"], "source": info["source"],
        "parameters": parameters,
        "config": config,
        "tokenizer": tok_meta,
        "chat_template": info["chat_template"],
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
    ap.add_argument("--dtype", choices=["q4", "q8", "f32"], default=None)
    ap.add_argument("--out", default=DIST_MODELS)
    ap.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    a = ap.parse_args()
    for model in a.models:
        dt = a.dtype or MODEL_INFO[model]["default_dtype"]
        m = convert(model, dt, a.out, a.max_bytes)
        kinds = [f["kind"] for f in m["files"]]
        print(f"{model} ({dt}): {kinds.count('embed')} embedding + {kinds.count('layer')} layer"
              f" files, {sum(f['size'] for f in m['files']):,} bytes, largest"
              f" {max(f['size'] for f in m['files']):,}")


if __name__ == "__main__":
    main()
