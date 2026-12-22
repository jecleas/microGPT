# microGPT

Tiny language models that run entirely in the browser, delivered as one HTML file
plus model files of at most 5,000,000 bytes each. No server and no runtime libraries.

**Status:** the storytelling page works with TinyStories 15M on the CPU. SmolLM2 chat and WebGPU are still to come.

## Build

Needs Python 3.11+ with numpy. The tests also need Node 22+ and gcc.

```sh
python3 scripts/download.py                          # sources into models/
python3 scripts/convert.py stories260k stories15m    # files to upload, into dist/models/
python3 build.py                                     # the page, dist/confluence.html
```

The size limit is `MAX_BYTES` in `scripts/settings.py`. The build stops if any file is over it.
`models/` and `dist/models/` are never committed.

The page holds the hash of each manifest, so rebuild it whenever you convert a model again.

## Publish

1. Upload every `dist/models/stories15m-*` file (10 files). Keep the names unchanged.
2. Open `dist/confluence.html` and edit the settings at the top:
   - `baseUrl` if all the files share one address, such as `/download/attachments/<page id>/`
   - `fileUrls` if each file has its own address. Include the manifest.
3. Paste the whole file into the HTML macro, or host it as it is.

If the files are on a different site from the page, that site must allow the page to read them (CORS).
The Confluence login is only sent to files on the same site as the page.

## Test

```sh
python3 scripts/reference.py    # reference tokens and logits from the original run.c
python3 scripts/convert.py stories260k stories15m --dtype f32 --out models/f32
python3 scripts/convert.py stories260k --out models/split --max-bytes 20000
npm test                        # needs Playwright with Chromium
```

## Layout

| Path | Purpose |
| --- | --- |
| `scripts/download.py` | Fetch sources, checking pinned SHA-256 hashes |
| `scripts/convert.py` | Quantise to int8, split, and write the manifest |
| `scripts/reference.py` | Run llama2.c to get expected results for the tests |
| `src/llama.js` | CPU engine, configured by the manifest |
| `src/weights.js` | Copies each file into its final buffers |
| `src/tokenizer-llama2c.js` | Tokenizer for the stories models |
| `src/sampler.js` | Temperature, top-p, repetition penalty, seed |
| `src/story.js` | Story openings, turn endings, and trimming to fit the context |
| `src/host.js` | Runs the model in a worker, or on the main thread |
| `src/loader.js`, `src/cache.js` | Download, check, retry and save model files |
| `src/app.js`, `src/page.html`, `src/style.css` | The page |
| `build.py` | Inlines everything into one HTML fragment |
