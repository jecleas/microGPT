#!/usr/bin/env python3
"""Inline src/ into one HTML fragment, dist/confluence.html.

    python3 build.py
    python3 build.py --base-url "https://files.example/models/"

The page contains each model's manifest hash, so rebuild it after converting a model.
"""
import argparse
import base64
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from settings import DIST_MODELS, MAX_BYTES  # noqa: E402

SRC = ROOT / "src"
ENGINE = [
    "sampler.js", "math.js", "llama.js", "llama-gpu.js", "weights.js",
    "tokenizer-llama2c.js", "tokenizer-bpe.js", "text-stream.js",
    "story.js", "chat.js", "host.js",
]
PAGE = ["sha256.js", "cache.js", "loader.js", "engine-client.js", "modes.js", "app.js"]


def bundle(names):
    """Join modules into one scope by dropping their import and export keywords."""
    out, seen = [], {}
    for name in names:
        code = (SRC / name).read_text()
        for top in re.findall(r"^(?:export )?(?:async )?(?:function|class|const|let) (\w+)", code, re.M):
            if top in seen:
                sys.exit(f"{top} is defined in both {seen[top]} and {name}")
            seen[top] = name
        code = re.sub(r"^import .*;.*\n", "", code, flags=re.M)
        code = re.sub(r"^export ", "", code, flags=re.M)
        if re.search(r"^(import|export)\b", code, re.M):
            sys.exit(f"{name} has an import or export that build.py can't inline")
        out.append(code.strip())
    return "\n\n".join(out)


def catalogue(models, folder):
    entries = []
    for model in models:
        path = Path(folder) / f"{model}-manifest.json"
        if not path.exists():
            sys.exit(f"{path} is missing. Run scripts/convert.py {model} first.")
        raw = path.read_bytes()
        m = json.loads(raw)
        entries.append({
            "id": model, "name": m["name"], "parameters": m["parameters"],
            "mode": m["chat_template"], "system": m["tokenizer"].get("system_prompt", ""),
            "bytes": sum(f["size"] for f in m["files"]),
            "manifest": {"name": path.name, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()},
        })
    return entries


def check(html):
    """Things that break when pasted into a wiki macro."""
    if not html.isascii():
        bad = next(c for c in html if not c.isascii())
        sys.exit(f"The page contains {bad!r}. Use an escape so no encoding can damage it.")
    for pattern in (r"<!doctype", r"</?(html|head|body)\b", r"\]\]>"):
        if re.search(pattern, html, re.I):
            sys.exit(f"The page must not contain {pattern}")
    if html.count("</script") != 2:
        sys.exit("A script contains </script, which would end it early")
    css = re.sub(r"/\*.*?\*/", "", (SRC / "style.css").read_text(), flags=re.S)
    css = re.sub(r'url\("[^"]*"\)', "", css)
    for selector in re.findall(r"([^{};]+)\{", css):
        if not selector.strip().startswith("@") and not all("#microgpt" in s for s in re.split(r",(?![^(]*\))", selector)):
            sys.exit(f"CSS selector is not limited to #microgpt: {selector.strip()}")


PAGES_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>microGPT by Jeremy Wong</title>
<link rel="icon" href="icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<meta name="theme-color" content="#ff6a48">
<style>
body {{ margin: 0; background: #ffffff; }}
#microgpt {{ display: flex; flex-direction: column; min-height: 100vh; min-height: 100dvh; }}
#microgpt footer {{ margin-top: auto; }}
@media (prefers-color-scheme: dark) {{ body {{ background: #1a1817; }} }}
</style>
</head>
<body>
{fragment}
</body>
</html>
"""


def build_fragment(models, folder=DIST_MODELS, base_url=""):
    js = "\n".join([
        "(function () {", '"use strict";', "",
        "// Engine. Its source also becomes the Web Worker.",
        "function engineModule() {", '"use strict";', bundle(ENGINE),
        "return { createHost, runWorker, storyOpening, storyLine };", "}", "",
        bundle(PAGE), "",
        f"boot({json.dumps(catalogue(models, folder), indent=2)});", "})();",
    ])
    font = base64.b64encode((SRC / "font.woff2").read_bytes()).decode()
    icon = (SRC / "icon.svg").read_text().strip().replace(' xmlns="http://www.w3.org/2000/svg"', ' aria-hidden="true"')
    parts = {"CSS": (SRC / "style.css").read_text().strip().replace("{{FONT}}", font), "ICON": icon, "JS": js, "MODELS": json.dumps(models),
             "BASE_URL": json.dumps(base_url)[1:-1].replace("<", "\\u003c")}
    html = re.sub(r"\{\{(\w+)\}\}", lambda m: parts[m[1]], (SRC / "page.html").read_text())
    check(html)
    return html


def build(models, folder=DIST_MODELS, out=ROOT / "dist" / "confluence.html", base_url=""):
    html = build_fragment(models, folder, base_url)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    for f in [out, *(ROOT / "dist").rglob("*")]:
        if f.is_file() and f.stat().st_size > MAX_BYTES:
            sys.exit(f"{f} is {f.stat().st_size:,} bytes, over the limit of {MAX_BYTES:,}")
    return out


def build_pages(models, folder=DIST_MODELS, out=ROOT / "dist" / "index.html", base_url="models/"):
    fragment = build_fragment(models, folder, base_url)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGES_TEMPLATE.format(fragment=fragment))
    # The tab icon: the mark on a coral square.
    mark = re.search(r"<path.*?/>", (SRC / "icon.svg").read_text())[0]
    (out.parent / "icon.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="12" fill="#ff6a48"/>'
        f'<g fill="#1b1716" transform="translate(6.4 4.8) scale(.8)">{mark}</g></svg>')
    shutil.copyfile(SRC / "apple-touch-icon.png", out.parent / "apple-touch-icon.png")
    return out


def main():
    default_out = ROOT / "dist" / "confluence.html"
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=["stories15m", "smollm2-135m", "qwen2.5-0.5b"])
    ap.add_argument("--model-dir", default=DIST_MODELS)
    ap.add_argument("--base-url", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = build(a.models, a.model_dir, a.out or default_out, a.base_url)
    print(f"{out}: {out.stat().st_size:,} bytes")
    if a.out is None:
        pages_out = build_pages(a.models, a.model_dir, ROOT / "dist" / "index.html", a.base_url or "models/")
        print(f"{pages_out}: {pages_out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
