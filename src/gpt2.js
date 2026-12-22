// GPT-2 on the CPU: learned positions, LayerNorm, GELU, and biases everywhere.
// Same interface as LlamaCPU.
import { attend, checkInput, lookUp, matvec } from "./math.js";

// out = w * x + b, for w = {weight, bias}
function linear(out, w, x) {
  matvec(out, w.weight, x);
  const { bias } = w;
  for (let i = 0; i < bias.length; i++) out[i] += bias[i];
}

function layerNorm(out, x, w, eps) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (x[i] - mean) ** 2;
  const k = 1 / Math.sqrt(variance / n + eps);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * k * w.weight[i] + w.bias[i];
}

// "gelu_new", the tanh approximation GPT-2 was trained with.
function gelu(x) {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

export class Gpt2CPU {
  constructor(config, tensors, context = config.context) {
    const c = (this.config = config);
    this.context = Math.min(context, c.context);
    this.shape = { heads: c.n_heads, kvHeads: c.n_heads, headDim: c.dim / c.n_heads };
    this.embed = tensors.embed;
    this.positions = tensors.positions;
    // int8 embeddings are stored with each column divided by its peak.
    this.columns = tensors.embed_columns ? tensors.embed_columns.data : null;
    const norm = (name) => ({ weight: tensors[name].data, bias: tensors[name + "_bias"].data });
    const matrix = (name) => ({ weight: tensors[name], bias: tensors[name + "_bias"].data });
    this.norm = norm("norm");
    this.layers = [];
    for (let i = 0; i < c.n_layers; i++) {
      const at = `layers.${i}.`;
      this.layers.push({
        norm1: norm(at + "norm1"), norm2: norm(at + "norm2"),
        wq: matrix(at + "wq"), wk: matrix(at + "wk"), wv: matrix(at + "wv"), wo: matrix(at + "wo"),
        wIn: matrix(at + "w_in"), wOut: matrix(at + "w_out"),
        keys: new Float32Array(this.context * c.dim),
        values: new Float32Array(this.context * c.dim),
      });
    }
    this.x = new Float32Array(c.dim);
    this.normed = new Float32Array(c.dim);
    this.q = new Float32Array(c.dim);
    this.attnOut = new Float32Array(c.dim);
    this.delta = new Float32Array(c.dim);
    this.hidden = new Float32Array(c.hidden_dim);
    this.scores = new Float32Array(this.context);
    this.logits = new Float32Array(c.vocab_size);
  }

  forward(token, pos, wantLogits = true) {
    const { dim, norm_eps, vocab_size } = this.config;
    const { x, normed, delta, q, attnOut, hidden, columns } = this;
    checkInput(token, pos, vocab_size, this.context);
    lookUp(x, this.embed, token);
    if (columns) for (let i = 0; i < dim; i++) x[i] *= columns[i];
    lookUp(x, this.positions, pos, true);
    const at = pos * dim;
    for (const layer of this.layers) {
      layerNorm(normed, x, layer.norm1, norm_eps);
      linear(q, layer.wq, normed);
      linear(layer.keys.subarray(at, at + dim), layer.wk, normed);
      linear(layer.values.subarray(at, at + dim), layer.wv, normed);
      attend(attnOut, q, layer.keys, layer.values, pos, this.shape, this.scores);
      linear(delta, layer.wo, attnOut);
      for (let i = 0; i < dim; i++) x[i] += delta[i];

      layerNorm(normed, x, layer.norm2, norm_eps);
      linear(hidden, layer.wIn, normed);
      for (let i = 0; i < hidden.length; i++) hidden[i] = gelu(hidden[i]);
      linear(delta, layer.wOut, hidden);
      for (let i = 0; i < dim; i++) x[i] += delta[i];
    }
    if (!wantLogits) return null;
    layerNorm(normed, x, this.norm, norm_eps);
    if (columns) for (let i = 0; i < dim; i++) normed[i] *= columns[i];
    matvec(this.logits, this.embed, normed);
    return this.logits;
  }
}
