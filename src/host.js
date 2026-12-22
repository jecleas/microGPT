// Runs a model and answers messages. The same code runs inside a Web Worker or, if
// workers are blocked, on the main thread.
import { Sampler } from "./sampler.js";
import { LlamaCPU } from "./llama.js";
import { openGpu } from "./llama-gpu.js";
import { Weights } from "./weights.js";
import { Llama2cTokenizer } from "./tokenizer-llama2c.js";
import { BpeTokenizer } from "./tokenizer-bpe.js";
import { streamDecoder } from "./text-stream.js";
import { storyFormat } from "./story.js";
import { chatFormat } from "./chat.js";

const PENALTY_WINDOW = 64;
const FORMATS = { story: storyFormat, chatml: chatFormat };

// Let other events (such as Stop) run. Unlike setTimeout, this is not slowed down.
function pause() {
  return new Promise((resolve) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => { port1.close(); resolve(); };
    port2.postMessage(0);
  });
}

export function createHost(send) {
  let manifest, weights, tokenizer, model, format, maxContext, systemPrompt;
  let gpu = null; // the engine in llama-gpu.js, if it is in use
  let opening; // settles once it is known whether it is
  let cached = []; // tokens currently in the key/value cache
  let run = 0; // increases to cancel the generation in progress
  let last = Promise.resolve(); // the latest job that feeds the model

  // Jobs take turns, because the GPU answers later and two must not mix their tokens.
  function inTurn(job) {
    const mine = ++run;
    const result = last.then(() => job(mine));
    last = result.catch(() => {});
    return result;
  }

  async function finishLoading() {
    if (!tokenizer || weights.missing.size) return;
    model = gpu ? await gpu.finish() : new LlamaCPU(manifest.config, weights.tensors, maxContext);
    weights = null;
    send({ type: "ready", context: model.context, gpu: Boolean(gpu) });
    if (format.opening) await inTurn((mine) => readAhead(mine, format.opening(tokenizer, systemPrompt)));
  }

  async function feed(token, wantLogits) {
    const logits = await model.forward(token, cached.length, wantLogits);
    cached.push(token);
    return logits;
  }

  // Read the start of every prompt while the user is still typing.
  async function readAhead(mine, tokens) {
    for (const token of tokens) {
      if (run !== mine) return;
      await feed(token, false);
      await pause();
    }
  }

  async function generate(mine, { turns, options }) {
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
      logits = await feed(all[i], i === promptLength - 1);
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
      logits = await feed(next, true);
      await pause();
    }
  }

  const handlers = {
    async load(message) {
      manifest = message.manifest;
      if (manifest.format !== 1 || manifest.architecture !== "llama" || !FORMATS[manifest.chat_template]) {
        throw new Error("This page is too old for these model files.");
      }
      maxContext = message.maxContext;
      systemPrompt = message.systemPrompt;
      format = { ...FORMATS[manifest.chat_template], ids: manifest.tokenizer };
      opening = message.backend === "cpu" ? Promise.resolve(null) : openGpu(manifest, maxContext, {
        software: message.backend === "gpu",
        onLost: () => send({ type: "gpufailed" }),
      });
      gpu = await opening;
      weights = gpu || new Weights(manifest);
    },
    async file({ file, buffer }) {
      await opening;
      const { type, file: tokenizerFile } = manifest.tokenizer;
      if (file !== tokenizerFile) weights.place(file, buffer);
      else if (type === "bpe") tokenizer = new BpeTokenizer(buffer, manifest.tokenizer);
      else tokenizer = new Llama2cTokenizer(buffer, manifest.config.vocab_size);
      send({ type: "placed", file });
      await finishLoading();
    },
    generate: (message) => inTurn((mine) => generate(mine, message)),
    stop() { run++; },
    close() {
      run++;
      if (gpu) gpu.close();
    },
  };

  return async (message) => {
    try {
      await handlers[message.type](message);
    } catch (error) {
      // The CPU may still manage. If not, it reports the error itself.
      if (gpu) send({ type: "gpufailed" });
      else send({ type: "error", message: String((error && error.message) || error) });
    }
  };
}

// Entry point inside a worker.
export function runWorker() {
  const handle = createHost((message) => self.postMessage(message));
  self.onmessage = (event) => handle(event.data);
  self.postMessage({ type: "hello" });
}
