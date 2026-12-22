import test from "node:test";
import assert from "node:assert/strict";
import { chatFormat } from "../src/chat.js";
import { streamDecoder } from "../src/text-stream.js";
import { BpeTokenizer } from "../src/tokenizer-bpe.js";
import { Llama2cTokenizer } from "../src/tokenizer-llama2c.js";
import { read, readJSON } from "./helpers.js";

const strings = readJSON("tests/strings.json");
const manifestOf = (id) => readJSON(`dist/models/${id}-manifest.json`);

function load(id) {
  const { config, tokenizer: t } = manifestOf(id);
  const buffer = read(`dist/models/${t.file}`);
  return t.type === "llama2c" ? new Llama2cTokenizer(buffer, config.vocab_size) : new BpeTokenizer(buffer, t);
}

for (const id of ["stories260k", "stories15m", "smollm2-135m", "gpt2", "qwen2.5-0.5b"]) {
  test(`${id}: tokens match the reference on ${strings.length} strings`, () => {
    assert.ok(strings.length >= 50);
    const tok = load(id);
    const want = readJSON(`models/reference/${id}-tokens.json`);
    strings.forEach((s, i) => assert.deepEqual(tok.encode(s), want[i], JSON.stringify(s)));
  });

  test(`${id}: decoding gives the text back`, () => {
    const tok = load(id);
    for (const s of strings) {
      if (s === "<0x0A>" && id.startsWith("stories")) continue; // spells out a raw byte token
      const push = streamDecoder(tok);
      const tokens = tok.encode(s);
      if (tokens[0] === 1 && id.startsWith("stories")) push(tokens.shift());
      // Like the original, Qwen's tokenizer first joins letters and accents (NFC).
      const want = manifestOf(id).tokenizer.normalizer === "nfc" ? s.normalize("NFC") : s;
      assert.equal(tokens.map(push).join(""), want);
    }
  });
}

const SYSTEM = {
  "smollm2-135m": "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
  "qwen2.5-0.5b": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
};
for (const [id, system] of Object.entries(SYSTEM)) {
  test(`${id}: chat prompts match apply_chat_template`, () => {
    const { tokenizer: ids } = manifestOf(id);
    assert.equal(ids.system_prompt, system);
    const tok = load(id);
    const want = readJSON(`models/reference/${id}-chats.json`);
    readJSON("tests/chats.json").forEach((chat, i) => {
      const own = chat[0].role === "system" ? chat[0].content : undefined;
      const turns = chat.filter((m) => m.role !== "system").map((m) => ({ role: m.role, text: m.content }));
      const { tokens } = { ...chatFormat, ids }.buildPrompt(tok, turns, 1024, own);
      assert.deepEqual(tokens, want[i]);
    });
  });
}
