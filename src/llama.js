// Llama/Qwen2-style model on the CPU, driven entirely by the manifest's config:
// RMSNorm, rotary positions (pairs or half), grouped-query attention with optional
// Q/K/V biases, SwiGLU, key/value cache, and q4/q8/f32 weights.

// out = w * x. Rows are group-32 int4, per-row int8, or float32.
function matvec(out, w, x) {
  const { rows, cols, data, scale } = w;
  if (w.dtype === "q4") {
    const groups = w.groups;
    for (let r = 0, p = 0, s = 0; r < rows; r++) {
      let sum = 0;
      for (let g = 0, i = 0; g < groups; g++, s++) {
        let gsum = 0;
        for (let k = 0; k < 16; k++, p++) {
          const byte = data[p];
          gsum += ((byte & 15) - 8) * x[i++] + ((byte >> 4) - 8) * x[i++];
        }
        sum += gsum * scale[s];
      }
      out[r] = sum;
    }
    return;
  }
  const tail = cols - (cols % 4);
  for (let r = 0, p = 0; r < rows; r++) {
    let a = 0, b = 0, c = 0, d = 0, i = 0;
    for (; i < tail; i += 4, p += 4) {
      a += data[p] * x[i];
      b += data[p + 1] * x[i + 1];
      c += data[p + 2] * x[i + 2];
      d += data[p + 3] * x[i + 3];
    }
    for (; i < cols; i++, p++) a += data[p] * x[i];
    const sum = a + b + c + d;
    out[r] = scale ? sum * scale[r] : sum;
  }
}

function rmsNorm(out, x, weight, eps) {
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
  const k = 1 / Math.sqrt(sum / x.length + eps);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * k * weight[i];
}

export class LlamaCPU {
  constructor(config, tensors, context = config.context) {
    if (config.rope_layout !== "pairs" && config.rope_layout !== "half") {
      throw new Error("Unsupported rope_layout: " + config.rope_layout);
    }
    const c = (this.config = config);
    this.context = Math.min(context, c.context);
    this.headDim = c.dim / c.n_heads;
    this.kvDim = this.headDim * c.n_kv_heads;
    this.embed = tensors.embed;
    this.output = c.tied_embeddings ? tensors.embed : tensors.output;
    this.norm = tensors.norm.data;
    this.layers = [];
    for (let i = 0; i < c.n_layers; i++) {
      const get = (name) => tensors[`layers.${i}.${name}`];
      const opt = (name) => (get(name) ? get(name).data : null);
      this.layers.push({
        attnNorm: get("attn_norm").data, ffnNorm: get("ffn_norm").data,
        wq: get("wq"), wk: get("wk"), wv: get("wv"), wo: get("wo"),
        bq: opt("bq"), bk: opt("bk"), bv: opt("bv"),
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

  // Rotate every head of vec starting at `start`, using either adjacent pairs
  // (llama2.c) or split halves (HuggingFace Llama / Qwen2).
  rotate(vec, start, length, pos) {
    const { headDim } = this;
    const half = headDim / 2;
    if (this.config.rope_layout === "half") {
      for (let h = 0; h < length; h += headDim) {
        for (let i = 0; i < half; i++) {
          const f = pos * half + i;
          const a = vec[start + h + i];
          const b = vec[start + h + half + i];
          vec[start + h + i] = a * this.cos[f] - b * this.sin[f];
          vec[start + h + half + i] = a * this.sin[f] + b * this.cos[f];
        }
      }
      return;
    }
    for (let i = 0; i < length; i += 2) {
      const f = pos * half + ((i / 2) % half);
      const a = vec[start + i], b = vec[start + i + 1];
      vec[start + i] = a * this.cos[f] - b * this.sin[f];
      vec[start + i + 1] = a * this.sin[f] + b * this.cos[f];
    }
  }

  attention(layer, pos) {
    const { headDim, kvDim, q, attnOut, scores } = this;
    const { n_heads, n_kv_heads } = this.config;
    const { keys, values } = layer;
    const at = pos * kvDim;
    matvec(q, layer.wq, this.normed);
    matvec(keys.subarray(at, at + kvDim), layer.wk, this.normed);
    matvec(values.subarray(at, at + kvDim), layer.wv, this.normed);
    if (layer.bq) for (let i = 0; i < q.length; i++) q[i] += layer.bq[i];
    if (layer.bk) for (let i = 0; i < kvDim; i++) keys[at + i] += layer.bk[i];
    if (layer.bv) for (let i = 0; i < kvDim; i++) values[at + i] += layer.bv[i];
    this.rotate(q, 0, q.length, pos);
    this.rotate(keys, at, kvDim, pos);

    attnOut.fill(0);
    const norm = 1 / Math.sqrt(headDim);
    const share = n_heads / n_kv_heads;
    for (let h = 0; h < n_heads; h++) {
      const qAt = h * headDim;
      const kvAt = Math.floor(h / share) * headDim;
      let max = -Infinity;
      for (let t = 0; t <= pos; t++) {
        const k = t * kvDim + kvAt;
        let s = 0;
        for (let i = 0; i < headDim; i++) s += q[qAt + i] * keys[k + i];
        s *= norm;
        scores[t] = s;
        if (s > max) max = s;
      }
      let sum = 0;
      for (let t = 0; t <= pos; t++) sum += scores[t] = Math.exp(scores[t] - max);
      for (let t = 0; t <= pos; t++) {
        const p = scores[t] / sum;
        const v = t * kvDim + kvAt;
        for (let i = 0; i < headDim; i++) attnOut[qAt + i] += p * values[v + i];
      }
    }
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
    if (pos < 0 || pos >= this.context) throw new RangeError(`Position ${pos} is outside the context`);
    if (!(token >= 0 && token < vocab_size)) throw new RangeError(`Bad token ${token}`);
    if (embed.dtype === "q4") {
      const groups = embed.groups;
      let p = token * (dim >> 1);
      let s = token * groups;
      for (let g = 0, i = 0; g < groups; g++, s++) {
        const sc = embed.scale[s];
        for (let k = 0; k < 16; k++, p++) {
          const byte = embed.data[p];
          x[i++] = ((byte & 15) - 8) * sc;
          x[i++] = ((byte >> 4) - 8) * sc;
        }
      }
    } else {
      const scale = embed.scale ? embed.scale[token] : 1;
      for (let i = 0; i < dim; i++) x[i] = embed.data[token * dim + i] * scale;
    }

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
