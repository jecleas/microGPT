// Runs a model and answers messages. The same code runs inside a Web Worker or, if
// workers are blocked, on the main thread.
import { Sampler } from "./sampler.js";
import { LlamaCPU } from "./llama.js";
import { Weights } from "./weights.js";
import { Llama2cTokenizer } from "./tokenizer-llama2c.js";
import { BpeTokenizer } from "./tokenizer-bpe.js";
import { storyFormat } from "./story.js";
import { chatFormat } from "./chat.js";

const PENALTY_WINDOW = 64;
const MAX_RUNTIME_CONTEXT = 2048;

// Let other events (such as Stop) run. Unlike setTimeout, this is not slowed down.
function pause() {
  return new Promise((resolve) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => { port1.close(); resolve(); };
    port2.postMessage(0);
  });
}

export function createHost(send) {
  let manifest, weights, tokenizer, model, format;
  let cached = []; // tokens currently in the key/value cache
  let run = 0; // increases to cancel the generation in progress

  function finishLoading() {
    if (!tokenizer || weights.missing.size) return;
    model = new LlamaCPU(manifest.config, weights.tensors, Math.min(manifest.config.context, MAX_RUNTIME_CONTEXT));
    weights = null;
    send({
      type: "ready",
      context: model.context,
      chatTemplate: manifest.chat_template,
      systemPrompt: (manifest.tokenizer && manifest.tokenizer.system_prompt) || "",
    });
  }

  async function generate({ turns, options }) {
    const mine = ++run;
    const prompt = format.buildPrompt(tokenizer, turns, model.context, options && options.systemPrompt);
    const all = prompt.tokens;
    const promptLength = all.length;
    const generated = [];
    let text = "";
    let started = 0;
    const rate = () => (generated.length > 1 ? (generated.length - 1) / ((performance.now() - started) / 1000) : 0);
    const finish = (reason) => send({
      type: "done", reason, tokens: generated, text, rate: rate(),
      used: cached.length, dropped: prompt.dropped,
    });

    // Reuse the part of the cache that matches; the last token always runs again,
    // because its logits are needed.
    let shared = 0;
    while (shared < promptLength - 1 && cached[shared] === all[shared]) shared++;
    cached.length = shared;
    let logits;
    const feed = (token, wantLogits) => {
      logits = model.forward(token, cached.length, wantLogits);
      cached.push(token);
    };
    const toPrefill = promptLength - shared;
    const reportPrefill = manifest.config.dim >= 512 && toPrefill > 4;
    for (let i = shared; i < promptLength; i++) {
      if (run !== mine) return finish("stopped");
      feed(all[i], i === promptLength - 1);
      if (reportPrefill) send({ type: "prefill", done: i - shared + 1, total: toPrefill });
      await pause();
    }

    const sampler = new Sampler(options);
    const decode = tokenizer.streamDecoder(all[promptLength - 1]);
    for (;;) {
      if (run !== mine) return finish("stopped");
      if (generated.length >= format.maxNew || cached.length >= model.context) return finish("length");
      const next = sampler.sample(logits, all.slice(-PENALTY_WINDOW));
      if (prompt.stopIds.includes(next)) return finish("end");
      const piece = decode(next);
      if (format.shouldStop(text, piece, generated.length)) return finish("turn");
      if (!generated.length) started = performance.now();
      generated.push(next);
      all.push(next);
      text += piece;
      send({ type: "token", text: piece, rate: rate(), used: cached.length + 1 });
      feed(next, true);
      await pause();
    }
  }

  const handlers = {
    load(message) {
      manifest = message.manifest;
      if (manifest.format !== 1 || manifest.architecture !== "llama" ||
          (manifest.chat_template !== "story" && manifest.chat_template !== "chatml")) {
        throw new Error("This page is too old for these model files.");
      }
      weights = new Weights(manifest);
      const base = manifest.chat_template === "chatml" ? chatFormat : storyFormat;
      format = { ...base, ids: manifest.tokenizer };
    },
    file({ file, buffer }) {
      if (file === manifest.tokenizer.file) {
        tokenizer = manifest.tokenizer.type === "bpe"
          ? new BpeTokenizer(buffer, manifest.tokenizer)
          : new Llama2cTokenizer(buffer, manifest.config.vocab_size);
      } else {
        weights.place(file, buffer);
      }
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
