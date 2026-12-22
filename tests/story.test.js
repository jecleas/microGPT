import test from "node:test";
import assert from "node:assert/strict";
import { createHost } from "../src/host.js";
import { chatFormat } from "../src/chat.js";
import { textFormat, textPiece } from "../src/free-text.js";
import { storyFormat, storyLine, storyOpening } from "../src/story.js";
import { streamDecoder } from "../src/text-stream.js";
import { Llama2cTokenizer } from "../src/tokenizer-llama2c.js";
import { read, readJSON } from "./helpers.js";

test("ideas become story openings", () => {
  const cases = {
    "a dragon who is afraid of the dark": "Once upon a time, there was a dragon who was afraid of the dark.",
    "  A   cat  ": "Once upon a time, there was a cat.",
    "dragons": "Once upon a time, there were dragons.",
    "brave cats who can fly": "Once upon a time, there were brave cats who could fly.",
    "octopus": "Once upon a time, there was an octopus.",
    "princess with a sword": "Once upon a time, there was a princess with a sword.",
    "two frogs and a boat": "Once upon a time, there were two frogs and a boat.",
    "Tell me a story about a sad robot": "Once upon a time, there was a sad robot.",
    "please write a short story about Lily": "Once upon a time, Lily.",
    "Lily finds a key!": "Once upon a time, Lily finds a key!",
    "One day, Tom woke up late": "One day, Tom woke up late.",
    "once upon a time there was a pig": "Once upon a time there was a pig.",
    "a story": "Once upon a time, there was a story.",
  };
  for (const [idea, want] of Object.entries(cases)) assert.equal(storyOpening(idea), want);
  assert.equal(storyLine(" then it\nrained "), "Then it rained.");
  assert.equal(storyLine('"No!"'), '"No!"');
});

const manifest = readJSON("dist/models/stories260k-manifest.json");
const context = manifest.config.context;

function newHost() {
  let wake;
  const events = [];
  const handle = createHost((m) => { events.push(m); if (["done", "error"].includes(m.type) && wake) wake(m); });
  handle({ type: "load", manifest });
  for (const f of manifest.files) handle({ type: "file", file: f.name, buffer: read(`dist/models/${f.name}`) });
  assert.equal(events.at(-1).type, "ready");
  return {
    events, handle,
    generate(turns, options = { seed: 1 }) {
      const done = new Promise((resolve) => { wake = resolve; });
      handle({ type: "generate", turns, options });
      return done;
    },
  };
}

test("a long story keeps going, and reusing the cache changes nothing", async () => {
  const host = newHost();
  const turns = [{ role: "user", text: storyOpening("a cat") }];
  let forgot = false;
  for (let i = 0; i < 9; i++) {
    const reply = await host.generate(turns, { seed: i });
    assert.notEqual(reply.type, "error", reply.message);
    assert.ok(reply.used <= context);
    assert.ok(reply.tokens.length <= storyFormat.maxNew);
    const fresh = await newHost().generate(turns, { seed: i });
    assert.deepEqual(reply.tokens, fresh.tokens);
    turns.push({ role: "model", text: reply.text, tokens: reply.tokens }, { role: "user", text: "Then the cat ran away to the big park." });
    forgot = reply.forgot;
  }
  assert.ok(forgot, "the story should have outgrown the context");
});

test("trimming keeps the newest text and starts at a sentence", () => {
  const tok = new Llama2cTokenizer(read("dist/models/stories260k-tokenizer.bin"), 512);
  const text = Array.from({ length: 80 }, (_, i) => `Tom saw ${i} red cats.`).join(" ");
  const { tokens, forgot } = { ...storyFormat, ids: { bos: 1, eos: 2 } }.buildPrompt(tok, [{ text }], context);
  assert.ok(forgot && tokens.length <= context - storyFormat.maxNew);
  const push = streamDecoder(tok);
  const kept = tokens.map(push).join("").replace("\n<s>\n", "").trimStart();
  assert.ok(text.endsWith(kept), kept);
  assert.ok(kept.startsWith("Tom saw"), kept);
});

test("stop ends a turn early, and the next turn still works", async () => {
  const host = newHost();
  const turns = [{ role: "user", text: storyOpening("a cat") }];
  const reply = host.generate(turns);
  await new Promise((r) => setTimeout(r, 10));
  host.handle({ type: "stop" });
  const stopped = await reply;
  assert.equal(stopped.reason, "stopped");
  assert.ok(stopped.tokens.length < 45);
  assert.notEqual((await host.generate(turns)).reason, "stopped");
});

// One token per character, so sizes are easy to work out.
const letters = { encode: (s) => Array.from(s, (c) => c.charCodeAt(0) + 100) };
const spell = (tokens) => tokens.map((t) => (t > 100 ? String.fromCharCode(t - 100) : `<${t}>`)).join("");

test("chat trimming drops whole old turns and keeps the system message", () => {
  const format = { ...chatFormat, ids: { im_start: 1, im_end: 2, stop_ids: [2, 0], system_prompt: "Be nice" } };
  const turns = [];
  for (let i = 0; i < 9; i++) {
    turns.push({ role: "user", text: `question ${i} ${"x".repeat(60)}` });
    if (i < 8) turns.push({ role: "model", text: `answer ${i} ${"y".repeat(60)}` });
  }
  const { tokens, droppedTurns } = format.buildPrompt(letters, turns, 1024);
  assert.ok(droppedTurns > 0 && droppedTurns % 2 === 0);
  assert.ok(tokens.length <= 512);
  const text = spell(tokens);
  assert.ok(text.startsWith(`<1>system\nBe nice<2>\n<1>user\nquestion ${droppedTurns / 2} `), text);
  assert.ok(text.endsWith("<2>\n<1>assistant\n"));
  assert.match(text, /question 8/);
  assert.equal(format.buildPrompt(letters, turns.slice(droppedTurns), 1024).droppedTurns, 0);
  assert.deepEqual(format.buildPrompt(letters, [{ role: "user", text: "z".repeat(900) }], 1024), { tooLong: true });
});

test("free text keeps the newest pieces and joins them with one space", () => {
  assert.equal(textPiece("the end ", true), " the end");
  assert.equal(textPiece(", and then", true), ", and then");
  assert.equal(textPiece("It was", false), "It was");
  const format = { ...textFormat, ids: { eos: 0 } };
  const turns = Array.from({ length: 12 }, (_, i) => ({ role: "user", text: `[${i}]${"x".repeat(97)}` }));
  const { tokens, droppedTurns } = format.buildPrompt(letters, turns, 1024);
  assert.ok(droppedTurns > 0 && tokens.length <= 512);
  assert.ok(spell(tokens).startsWith(`<0>[${droppedTurns}]`));
  assert.ok(format.buildPrompt(letters, [{ text: "z".repeat(1000) }], 1024).tooLong);
});
