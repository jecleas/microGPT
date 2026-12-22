import { readFileSync, existsSync } from "node:fs";
import { Weights } from "../src/weights.js";
import { LlamaCPU } from "../src/llama.js";
import { Gpt2CPU } from "../src/gpt2.js";

const root = new URL("../", import.meta.url);

export function read(path) {
  const url = new URL(path, root);
  if (!existsSync(url)) throw new Error(`${path} is missing. Run the build steps in README.md first.`);
  const b = readFileSync(url);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}
export const readJSON = (path) => JSON.parse(new TextDecoder().decode(read(path)));

export function loadModel(dir, id) {
  const manifest = readJSON(`${dir}/${id}-manifest.json`);
  const weights = new Weights(manifest);
  for (const file of [...weights.missing]) weights.place(file, read(`${dir}/${file}`));
  return { manifest, model: new { llama: LlamaCPU, gpt2: Gpt2CPU }[manifest.architecture](manifest.config, weights.tensors, 1024) };
}

export function loadReference(id, name, vocab) {
  const buffer = read(`models/reference/${id}-${name}.bin`);
  const steps = buffer.byteLength / 4 / (vocab + 1);
  const tokens = new Int32Array(buffer, 0, steps);
  const logits = (pos) => new Float32Array(buffer, 4 * (steps + pos * vocab), vocab);
  return { steps, tokens, logits };
}
