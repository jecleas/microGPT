# microGPT

Tiny language models that run entirely in the browser, delivered as one HTML file
plus model files of at most 5,000,000 bytes each. No server and no runtime libraries.

**Models:** includes a model switcher supporting local chat with **SmolLM2 135M** and **Qwen2.5 0.5B** (group-32 int4), plus local storytelling with **TinyStories 15M** (int8) on the CPU.

## Build

Needs Python 3.11+ with numpy. The tests also need Node 22+ and gcc.

```sh
python3 scripts/download.py smollm2-135m qwen2.5-0.5b   # chat models into models/
python3 scripts/download.py                             # stories models into models/
python3 scripts/convert.py smollm2-135m qwen2.5-0.5b stories15m stories260k
python3 build.py                                        # the page, dist/confluence.html
```

The size limit is `MAX_BYTES` in `scripts/settings.py`. The build stops if any file is over it.
Raw model sources in `models/` are gitignored; converted <= 5 MB chunks live in `dist/models/`.

The page holds the hash of each manifest, so rebuild it whenever you convert a model again.

## Publish

### GitHub Pages

1. In your GitHub repo go to **Settings → Pages** and set **Source** to **GitHub Actions**.
2. Push to `main` (or allow `feature/gem` in **Settings → Environments → github-pages**). The workflow in `.github/workflows/pages.yml` deploys `dist/` directly (`dist/index.html` loads models from `models/`).
3. To preview locally: `python3 -m http.server 8000 -d dist` and open `http://localhost:8000/`.

### Confluence / static host

1. Upload the `dist/models/<model>-*` files for every model included in the build. Keep the names unchanged.
2. Open `dist/confluence.html` and edit the settings at the top:
   - `baseUrl` if all the files share one address, such as `/download/attachments/<page id>/`
   - `fileUrls` if each file has its own address. Include each manifest.
   - `defaultModel` (optional) to choose which model loads first.
3. Paste the whole file into the HTML macro, or host it as it is.

If the files are on a different site from the page, that site must allow the page to read them (CORS).
The Confluence login is only sent to files on the same site as the page.

## Test

```sh
python3 scripts/reference.py    # reference tokens and logits from the original run.c
python3 scripts/convert.py stories260k stories15m --dtype f32 --out models/f32
python3 scripts/convert.py stories260k --out models/split --max-bytes 20000
npm test                        # browser tests need Playwright with Chromium
```

## Layout

| Path | Purpose |
| --- | --- |
| `scripts/download.py` | Fetch sources, checking pinned SHA-256 hashes |
| `scripts/convert.py` | Quantise (int8 / group-32 int4), pack BPE tokenizers, split <= 5 MB, and write manifests |
| `scripts/reference.py` | Run llama2.c to get expected results for the tests |
| `src/llama.js` | CPU engine (Llama & Qwen2: pairs/half RoPE, Q/K/V biases, q4/q8/f32) |
| `src/weights.js` | Copies each file into its final buffers |
| `src/tokenizer-llama2c.js` | SentencePiece tokenizer for the stories models |
| `src/tokenizer-bpe.js` | Byte-level BPE tokenizer for SmolLM2 and Qwen2.5 |
| `src/sampler.js` | Temperature, top-p, repetition penalty, seed |
| `src/story.js` | Story openings, turn endings, and trimming |
| `src/chat.js` | ChatML multi-turn prompt builder and context trimming |
| `src/host.js` | Runs the model in a worker, or on the main thread |
| `src/loader.js`, `src/cache.js` | Download, check, retry and save model files |
| `src/app.js`, `src/page.html`, `src/style.css` | Chat/story page and model switcher |
| `build.py` | Inlines everything into one HTML fragment |
