// Runs a model and answers messages. The same code runs inside a Web Worker or, if
// workers are blocked, on the main thread.
import { Sampler } from "./sampler.js";
import { LlamaCPU } from "./llama.js";
import { Weights } from "./weights.js";
import { Gpt2CPU } from "./gpt2.js";
import { Llama2cTokenizer } from "./tokenizer-llama2c.js";
import { BpeTokenizer } from "./tokenizer-bpe.js";
import { streamDecoder } from "./text-stream.js";
import { storyFormat } from "./story.js";
import { chatFormat } from "./chat.js";
import { textFormat } from "./free-text.js";

const PENALTY_WINDOW = 64;
const MODELS = { llama: LlamaCPU, gpt2: Gpt2CPU };
const FORMATS = { story: storyFormat, chatml: chatFormat, text: textFormat };

// Let other events (such as Stop) run. Unlike setTimeout, this is not slowed down.
function pause() {
  return new Promise((resolve) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => { port1.close(); resolve(); };
    port2.postMessage(0);
  });
}

export function createHost(send) {
  let manifest, weights, tokenizer, model, format, maxContext;
  let cached = []; // tokens currently in the key/value cache
  let run = 0; // increases to cancel the generation in progress

  function finishLoading() {
    if (!tokenizer || weights.missing.size) return;
    model = new MODELS[manifest.architecture](manifest.config, weights.tensors, maxContext);
    weights = null;
    send({ type: "ready", context: model.context });
    if (format.opening) readAhead(format.opening(tokenizer));
  }

  function feed(token, wantLogits) {
    const logits = model.forward(token, cached.length, wantLogits);
    cached.push(token);
    return logits;
  }

  // Read the start of every prompt while the user is still typing.
  async function readAhead(tokens) {
    const mine = ++run;
    for (const token of tokens) {
      if (run !== mine) return;
      feed(token, false);
      await pause();
    }
  }

  async function generate({ turns, options }) {
    const mine = ++run;
    const prompt = format.buildPrompt(tokenizer, turns, model.context, options.systemPrompt);
    if (prompt.tooLong) return send({ type: "toolong" });
    const all = prompt.tokens;
    const promptLength = all.length;
    const generated = [];
    let text = "";
    let started = 0;
    const rate = () => (generated.length > 1 ? (generated.length - 1) / ((performance.now() - started) / 1000) : 0);
    const finish = (reason) => send({
      type: "done", reason, tokens: generated, text, rate: rate(),
      used: cached.length, forgot: Boolean(prompt.forgot), droppedTurns: prompt.droppedTurns || 0,
    });

    // Reuse the part of the cache that matches; the last token always runs again,
    // because its logits are needed.
    let shared = 0;
    while (shared < promptLength - 1 && cached[shared] === all[shared]) shared++;
    cached.length = shared;
    let logits;
    for (let i = shared; i < promptLength; i++) {
      if (run !== mine) return finish("stopped");
      logits = feed(all[i], i === promptLength - 1);
      send({ type: "reading", share: (i + 1 - shared) / (promptLength - shared) });
      await pause();
    }

    const sampler = new Sampler(options);
    const decode = streamDecoder(tokenizer, all[promptLength - 1]);
    const penaltyStart = format.penalisePrompt ? 0 : promptLength;
    for (;;) {
      if (run !== mine) return finish("stopped");
      if (generated.length >= format.maxNew || cached.length >= model.context) return finish("length");
      const next = sampler.sample(logits, all.slice(Math.max(penaltyStart, all.length - PENALTY_WINDOW)));
      if (prompt.stopIds.includes(next)) return finish("end");
      const piece = decode(next);
      if (format.shouldStop(text, piece, generated.length)) return finish("turn");
      if (!generated.length) started = performance.now();
      generated.push(next);
      all.push(next);
      text += piece;
      send({ type: "token", token: next, text: piece, rate: rate(), used: cached.length + 1 });
      logits = feed(next, true);
      await pause();
    }
  }

  const handlers = {
    load(message) {
      manifest = message.manifest;
      if (manifest.format !== 1 || !MODELS[manifest.architecture] || !FORMATS[manifest.chat_template]) {
        throw new Error("This page is too old for these model files.");
      }
      weights = new Weights(manifest);
      maxContext = message.maxContext;
      format = { ...FORMATS[manifest.chat_template], ids: manifest.tokenizer };
    },
    file({ file, buffer }) {
      const { type, file: tokenizerFile } = manifest.tokenizer;
      if (file !== tokenizerFile) weights.place(file, buffer);
      else if (type === "bpe") tokenizer = new BpeTokenizer(buffer, manifest.tokenizer);
      else tokenizer = new Llama2cTokenizer(buffer, manifest.config.vocab_size);
      send({ type: "placed", file });
      finishLoading();
    },
    generate,
    stop() { run++; },
  };

  return async (message) => {
    try {
      await handlers[message.type](message);
    } catch (error) {
      send({ type: "error", message: String((error && error.message) || error) });
    }
  };
}

// Entry point inside a worker.
export function runWorker() {
  const handle = createHost((message) => self.postMessage(message));
  self.onmessage = (event) => handle(event.data);
  self.postMessage({ type: "hello" });
}
