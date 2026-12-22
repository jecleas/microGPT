// Llama-style model on the CPU, driven entirely by the manifest's config:
// RMSNorm, rotary positions, grouped-query attention, SwiGLU, key/value cache.

import { attend, checkInput, lookUp, matvec } from "./math.js";

function rmsNorm(out, x, weight, eps) {
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
  const k = 1 / Math.sqrt(sum / x.length + eps);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * k * weight[i];
}

export class LlamaCPU {
  constructor(config, tensors, context = config.context) {
    if (!["pairs", "half"].includes(config.rope_layout)) throw new Error("Unsupported rope_layout: " + config.rope_layout);
    const c = (this.config = config);
    this.context = Math.min(context, c.context);
    this.headDim = c.dim / c.n_heads;
    this.shape = { heads: c.n_heads, kvHeads: c.n_kv_heads, headDim: this.headDim };
    this.kvDim = this.headDim * c.n_kv_heads;
    this.embed = tensors.embed;
    this.output = c.tied_embeddings ? tensors.embed : tensors.output;
    this.norm = tensors.norm.data;
    this.layers = [];
    for (let i = 0; i < c.n_layers; i++) {
      const get = (name) => tensors[`layers.${i}.${name}`];
      const bias = (name) => (get(name) ? get(name).data : null); // Qwen2 has these
      this.layers.push({
        attnNorm: get("attn_norm").data, ffnNorm: get("ffn_norm").data,
        wq: get("wq"), wk: get("wk"), wv: get("wv"), wo: get("wo"),
        bq: bias("bq"), bk: bias("bk"), bv: bias("bv"),
        w1: get("w1"), w2: get("w2"), w3: get("w3"),
        keys: new Float32Array(this.context * this.kvDim),
        values: new Float32Array(this.context * this.kvDim),
      });
    }
    this.x = new Float32Array(c.dim);
    this.normed = new Float32Array(c.dim);
    this.q = new Float32Array(c.dim);
    this.attnOut = new Float32Array(c.dim);
    this.delta = new Float32Array(c.dim);
    this.h1 = new Float32Array(c.hidden_dim);
    this.h3 = new Float32Array(c.hidden_dim);
    this.scores = new Float32Array(this.context);
    this.logits = new Float32Array(c.vocab_size);

    const half = this.headDim / 2;
    this.cos = new Float32Array(this.context * half);
    this.sin = new Float32Array(this.context * half);
    for (let pos = 0; pos < this.context; pos++) {
      for (let i = 0; i < half; i++) {
        const angle = pos / Math.pow(c.rope_theta, (2 * i) / this.headDim);
        this.cos[pos * half + i] = Math.cos(angle);
        this.sin[pos * half + i] = Math.sin(angle);
      }
    }
  }

  // Rotate every head of vec, starting at `start`. Which numbers turn together depends
  // on the source: neighbours for llama2.c ("pairs"), or the first half of a head with
  // the second half for Hugging Face ("half").
  rotate(vec, start, length, pos) {
    const { headDim, cos, sin } = this;
    const half = headDim / 2;
    const pairs = this.config.rope_layout === "pairs";
    const step = pairs ? 2 : 1;
    const gap = pairs ? 1 : half;
    for (let head = start; head < start + length; head += headDim) {
      for (let k = 0; k < half; k++) {
        const i = head + k * step;
        const f = pos * half + k;
        const a = vec[i], b = vec[i + gap];
        vec[i] = a * cos[f] - b * sin[f];
        vec[i + gap] = a * sin[f] + b * cos[f];
      }
    }
  }

  attention(layer, pos) {
    const { kvDim, q, attnOut } = this;
    const { keys, values } = layer;
    const at = pos * kvDim;
    matvec(q, layer.wq, this.normed);
    matvec(keys.subarray(at, at + kvDim), layer.wk, this.normed);
    matvec(values.subarray(at, at + kvDim), layer.wv, this.normed);
    if (layer.bq) {
      for (let i = 0; i < q.length; i++) q[i] += layer.bq[i];
      for (let i = 0; i < kvDim; i++) {
        keys[at + i] += layer.bk[i];
        values[at + i] += layer.bv[i];
      }
    }
    this.rotate(q, 0, q.length, pos);
    this.rotate(keys, at, kvDim, pos);
    attend(attnOut, q, keys, values, pos, this.shape, this.scores);
    matvec(this.delta, layer.wo, attnOut);
  }

  feedForward(layer) {
    const { h1, h3 } = this;
    matvec(h1, layer.w1, this.normed);
    matvec(h3, layer.w3, this.normed);
    for (let i = 0; i < h1.length; i++) h1[i] = (h1[i] / (1 + Math.exp(-h1[i]))) * h3[i];
    matvec(this.delta, layer.w2, h1);
  }

  // Run one token at position pos. Positions must be fed in order from 0; feeding an
  // earlier position again overwrites it. Returns the logits, or null when
  // wantLogits is false (all but the last prompt token don't need them).
  // The returned array is reused by the next call.
  forward(token, pos, wantLogits = true) {
    const { dim, norm_eps, vocab_size } = this.config;
    const { x, normed, delta, embed } = this;
    checkInput(token, pos, vocab_size, this.context);
    lookUp(x, embed, token);

    for (const layer of this.layers) {
      rmsNorm(normed, x, layer.attnNorm, norm_eps);
      this.attention(layer, pos);
      for (let i = 0; i < dim; i++) x[i] += delta[i];
      rmsNorm(normed, x, layer.ffnNorm, norm_eps);
      this.feedForward(layer);
      for (let i = 0; i < dim; i++) x[i] += delta[i];
    }
    if (!wantLogits) return null;
    rmsNorm(normed, x, this.norm, norm_eps);
    matvec(this.logits, this.output, normed);
    return this.logits;
  }
}
