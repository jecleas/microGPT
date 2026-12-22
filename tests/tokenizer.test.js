import test from "node:test";
import assert from "node:assert/strict";
import { Llama2cTokenizer } from "../src/tokenizer-llama2c.js";
import { read, readJSON } from "./helpers.js";

const strings = readJSON("tests/strings.json");

for (const id of ["stories260k", "stories15m"]) {
  const { config, tokenizer } = readJSON(`dist/models/${id}-manifest.json`);
  const tok = new Llama2cTokenizer(read(`dist/models/${tokenizer.file}`), config.vocab_size);

  test(`${id}: tokens match run.c on ${strings.length} strings`, () => {
    assert.ok(strings.length >= 50);
    const want = readJSON(`models/reference/${id}-tokens.json`);
    strings.forEach((s, i) => assert.deepEqual(tok.encode(s), want[i], JSON.stringify(s)));
  });

  test(`${id}: decoding gives the text back`, () => {
    for (const s of strings) {
      if (s === "<0x0A>") continue; // spells out a raw byte token, so it decodes to a newline
      const push = tok.streamDecoder();
      const [bos, ...rest] = tok.encode(s);
      push(bos);
      assert.equal(rest.map(push).join(""), s);
    }
  });
}
