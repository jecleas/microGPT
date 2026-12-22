# microGPT

Tiny language models that run entirely in the browser, delivered as one HTML file
plus model files of at most 5,000,000 bytes each. No server and no runtime libraries.

**Status:** the converter and the CPU engine work and are tested. The HTML page is next.

## Build

Needs Python 3.11+ with numpy. The tests also need Node 22+ and gcc.

```sh
python3 scripts/download.py                          # sources into models/
python3 scripts/convert.py stories260k stories15m    # files to upload, into dist/models/
```

The size limit is `MAX_BYTES` in `scripts/settings.py`. The build stops if any file is over it.
`models/` and `dist/models/` are never committed.

## Test

```sh
python3 scripts/reference.py    # reference tokens and logits from the original run.c
python3 scripts/convert.py stories260k stories15m --dtype f32 --out models/f32
python3 scripts/convert.py stories260k --out models/split --max-bytes 20000
npm test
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
