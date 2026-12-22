# microGPT

Tiny language models that run entirely in the browser, delivered as one HTML file
plus model files of at most 5,000,000 bytes each. No server and no runtime libraries.

## Use it

The page and its models are ready in `dist/`. Nothing needs downloading or building first:

```sh
python3 -m http.server 8000 -d dist    # then open http://localhost:8000/
```

| Model | What it does | Size | Same top token as the original |
| --- | --- | --- | --- |
| TinyStories 15M (default) | Takes turns telling a story | 16 MB | 98.5-99.5% |
| SmolLM2 135M | Chat | 136 MB | 94-96% |
| Qwen2.5 0.5B | Chat. The best answers, and the slowest | 499 MB | 96.5-97% |

The last column compares the int8 weights here with the float32 originals, over 200 tokens.

The page uses the visitor's graphics card if the browser supports WebGPU, and the CPU if not. "Runs
on" shows which. WebGPU needs an https address (or localhost).

## Publish

### GitHub Pages

1. In the repository, open **Settings > Pages** and set **Source** to **GitHub Actions**. The
   deployment fails with "Get Pages site failed" until this is done.
2. Push to `main`. Other branches don't deploy.

### Confluence or another host

1. Upload the `dist/models/<model>-*` files for each model you want. Keep the names unchanged.
2. Open `dist/confluence.html` and edit the settings at the top:
   - `baseUrl` if all the files share one address, such as `/download/attachments/<page id>/`
   - `fileUrls` if each file has its own address. Include each manifest.
   - `models` to list only the models you uploaded
   - `defaultModel` to choose which one loads first
   - `systemPrompt` to change what chat models are told before every chat
   - `backend` to turn the GPU off
3. Paste the whole file into the HTML macro, or host it as it is.

If the files are on a different site from the page, that site must allow the page to read them (CORS).
The Confluence login is only sent to files on the same site as the page.

## Change it

Needs Python 3.11+ with numpy. After editing `src/`, rebuild the page:

```sh
python3 build.py    # dist/confluence.html and dist/index.html
```

To convert the models again from the originals (about 1.3 GB of downloads):

```sh
python3 scripts/download.py
python3 scripts/convert.py stories260k stories15m smollm2-135m qwen2.5-0.5b
python3 build.py    # the page holds each manifest's hash, so always rebuild it
```

`MAX_BYTES` in `scripts/settings.py` limits every output file to 5,000,000 bytes. The build stops if
one is over.

GitHub Pages allows 1 GB per site, and `dist/` is about 650 MB.

## Test

Needs Node 22+, gcc, and Playwright with Chromium. The SmolLM2 and Qwen references also need torch
and transformers.

```sh
python3 scripts/reference.py    # expected results from the original implementations
python3 scripts/convert.py stories260k stories15m smollm2-135m qwen2.5-0.5b --dtype f32 --out models/f32
python3 scripts/convert.py stories260k --out models/split --max-bytes 20000
npm test
```

## Layout

| Path | Purpose |
| --- | --- |
| `src/math.js` | Matrix, lookup and attention code used by the engine |
| `src/llama.js` | CPU engine for Llama-style models, including Qwen2 |
| `src/llama-gpu.js` | The same model on the GPU, through WebGPU |
| `src/weights.js` | Copies each file into its final buffers |
| `src/tokenizer-llama2c.js`, `src/tokenizer-bpe.js` | Tokenizers |
| `src/sampler.js` | Temperature, top-p, repetition penalty, seed |
| `src/story.js`, `src/chat.js` | Prompts, turn endings and trimming for each kind of model |
| `src/host.js` | Runs a model in a worker, or on the main thread |
| `src/loader.js`, `src/cache.js` | Download, check, retry and save model files |
| `src/app.js`, `src/modes.js`, `src/page.html`, `src/style.css` | The page, with the privacy policy text in `page.html` |
| `src/icon.svg`, `src/apple-touch-icon.png` | The icon: a µ, for "micro", drawn as a speech bubble |
| `src/font.woff2` | [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), under the licence in `licences/` |
| `build.py` | Inlines everything into one HTML fragment |
| `scripts/` | Download, convert, and make test references |
