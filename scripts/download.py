#!/usr/bin/env python3
"""Fetch model sources into models/<model>/.

    python3 scripts/download.py                 # the two stories models
    python3 scripts/download.py smollm2-135m    # a named model
"""
import hashlib
import os
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from settings import MODELS

HF = "https://huggingface.co"
TINY = f"{HF}/karpathy/tinyllamas/resolve/main"
SMOL = f"{HF}/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main"
QWEN = f"{HF}/Qwen/Qwen2.5-0.5B-Instruct/resolve/main"
LLAMA2C = "https://raw.githubusercontent.com/karpathy/llama2.c/master"

# model -> {local name: (url, pinned sha256 or None)}
SOURCES = {
    "stories260k": {
        "model.bin": (f"{TINY}/stories260K/stories260K.bin",
                      "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"),
        "tokenizer.bin": (f"{TINY}/stories260K/tok512.bin",
                      "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312"),
    },
    "stories15m": {
        "model.bin": (f"{TINY}/stories15M.bin",
                      "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a"),
        "tokenizer.bin": (f"{LLAMA2C}/tokenizer.bin",
                      "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361"),
    },
    "smollm2-135m": {
        n: (f"{SMOL}/{n}", None)
        for n in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")
    },
    "qwen2.5-0.5b": {
        n: (f"{QWEN}/{n}", None)
        for n in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")
    },
    # Reference implementation, used only by the tests.
    "llama2c": {"run.c": (f"{LLAMA2C}/run.c",
                      "9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd")},
}
DEFAULT = ["stories260k", "stories15m", "llama2c"]


def _ssl_context():
    paths = ssl.get_default_verify_paths()
    if paths.cafile or paths.capath:
        return None
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    if os.path.exists("/etc/ssl/cert.pem"):
        return ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    return None


SSL_CONTEXT = _ssl_context()


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(model, name, url, pinned):
    dest = MODELS / model / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".part")
        for attempt in range(1, 13):
            try:
                existing = tmp.stat().st_size if tmp.exists() else 0
                headers = {"Range": f"bytes={existing}-"} if existing else {}
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=60, context=SSL_CONTEXT) as r:
                    resumed = existing > 0 and r.status == 206
                    cr = r.headers.get("Content-Range")
                    cl = r.headers.get("Content-Length")
                    if resumed and cr and "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                        want = int(cr.rsplit("/", 1)[1])
                    elif cl:
                        want = (existing if resumed else 0) + int(cl)
                    else:
                        want = None
                    with open(tmp, "ab" if resumed else "wb") as f:
                        while chunk := r.read(1 << 20):
                            f.write(chunk)
                if want and tmp.stat().st_size != want:
                    raise OSError(f"got {tmp.stat().st_size} of {want} bytes")
                break
            except urllib.error.HTTPError as e:
                if e.code == 416 and tmp.exists():
                    tmp.unlink()
                elif attempt == 12:
                    raise SystemExit(f"{url}: {e}")
                time.sleep(min(30, 2 ** attempt))
            except OSError as e:
                if attempt == 12:
                    raise SystemExit(f"{url}: {e}")
                time.sleep(min(30, 2 ** attempt))
        os.replace(tmp, dest)
    digest = sha256(dest)
    if pinned and digest != pinned:
        raise SystemExit(f"{dest}: SHA-256 is {digest}, expected {pinned}. Delete it and retry.")
    return f"{model}/{name}  {dest.stat().st_size:,} bytes  {digest}"


def main():
    names = sys.argv[1:] or DEFAULT
    if unknown := set(names) - set(SOURCES):
        raise SystemExit(f"Unknown: {', '.join(unknown)}. Choose from: {', '.join(SOURCES)}")
    jobs = [(m, n, u, s) for m in names for n, (u, s) in SOURCES[m].items()]
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(lambda j: fetch(*j), jobs):
            print(line)


if __name__ == "__main__":
    main()
