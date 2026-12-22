// The model in llama.js, on the GPU through WebGPU. Takes the same steps in the same
// order, so compare the two when changing either. Only the logits come back to the CPU.

import { checkInput } from "./math.js";

const GPU_GROUP = 64; // invocations per workgroup, the most every device allows by default

// WGSL for each step. Numbers that never change for a model are written into the code.
//
// A graphics card is fast when thousands of invocations run side by side, each with few
// memory reads, because every read makes its invocation wait. So matvec reads 16 weights
// at a time, and norms and softmax are shared out over a workgroup.
function shaders(c, context) {
  const headDim = c.dim / c.n_heads;
  const half = headDim / 2;
  const kvDim = headDim * c.n_kv_heads;
  const pairs = c.rope_layout === "pairs";
  const together = `@compute @workgroup_size(${GPU_GROUP}) fn main(
        @builtin(local_invocation_index) me: u32, @builtin(workgroup_id) group: vec3u)`;
  const partial = `var<workgroup> partial: array<f32, ${GPU_GROUP}>;`;
  const main = `@compute @workgroup_size(${GPU_GROUP}) fn main(@builtin(global_invocation_id) id: vec3u)`;
  return {
    // One row of the embedding table, copied out beforehand.
    embed: `
      @group(0) @binding(0) var<storage, read> row: array<u32>;
      @group(0) @binding(1) var<storage, read> info: array<vec2f>;
      @group(0) @binding(2) var<storage, read_write> x: array<vec4f>;
      ${main} {
        if (id.x >= ${c.dim / 4}u) { return; }
        x[id.x] = unpack4x8snorm(row[id.x]) * info[0].x;
      }`,
    // out = w * x + bias, for int8 rows. info holds each row's scale and bias.
    [`matvec${c.dim}`]: matvecShader(c.dim, main),
    [`matvec${c.hidden_dim}`]: matvecShader(c.hidden_dim, main),
    // x += delta, then normed = RMSNorm(x)
    addNorm: `
      @group(0) @binding(0) var<storage, read_write> x: array<vec4f>;
      @group(0) @binding(1) var<storage, read> delta: array<vec4f>;
      @group(0) @binding(2) var<storage, read> weight: array<vec4f>;
      @group(0) @binding(3) var<storage, read_write> normed: array<vec4f>;
      ${partial}
      ${together} {
        var sum = 0.0;
        for (var i = me; i < ${c.dim / 4}u; i += ${GPU_GROUP}u) {
          let v = x[i] + delta[i];
          x[i] = v;
          sum += dot(v, v);
        }
        partial[me] = sum;
        workgroupBarrier();
        sum = 0.0;
        for (var i = 0u; i < ${GPU_GROUP}u; i++) { sum += partial[i]; }
        let k = 1.0 / sqrt(sum / ${c.dim}.0 + ${c.norm_eps});
        for (var i = me; i < ${c.dim / 4}u; i += ${GPU_GROUP}u) { normed[i] = x[i] * k * weight[i]; }
      }`,
    // Rotate the query and the key, and store the key and the value.
    store: `
      @group(0) @binding(0) var<uniform> pos: u32;
      @group(0) @binding(1) var<storage, read_write> q: array<f32>;
      @group(0) @binding(2) var<storage, read> k: array<f32>;
      @group(0) @binding(3) var<storage, read> v: array<f32>;
      @group(0) @binding(4) var<storage, read_write> keys: array<f32>;
      @group(0) @binding(5) var<storage, read_write> values: array<f32>;
      @group(0) @binding(6) var<storage, read> turns: array<vec2f>;
      ${main} {
        if (id.x >= ${c.dim / 2}u) { return; }
        let i = id.x % ${half}u;
        let a = id.x / ${half}u * ${headDim}u + i * ${pairs ? 2 : 1}u;
        let b = a + ${pairs ? 1 : half}u;
        let t = turns[pos * ${half}u + i];
        let turn = mat2x2f(t.x, t.y, -t.y, t.x);
        let turned = turn * vec2f(q[a], q[b]);
        q[a] = turned.x;
        q[b] = turned.y;
        if (a < ${kvDim}u) {
          let key = turn * vec2f(k[a], k[b]);
          let at = pos * ${kvDim}u;
          keys[at + a] = key.x;
          keys[at + b] = key.y;
          values[at + a] = v[a];
          values[at + b] = v[b];
        }
      }`,
    // How well each head's query matches each key so far.
    score: `
      @group(0) @binding(0) var<uniform> pos: u32;
      @group(0) @binding(1) var<storage, read> q: array<vec4f>;
      @group(0) @binding(2) var<storage, read> keys: array<vec4f>;
      @group(0) @binding(3) var<storage, read_write> scores: array<f32>;
      ${main} {
        let t = id.x / ${c.n_heads}u;
        let h = id.x % ${c.n_heads}u;
        if (t > pos) { return; }
        let at = t * ${kvDim / 4}u + h / ${c.n_heads / c.n_kv_heads}u * ${headDim / 4}u;
        var sum = 0.0;
        for (var i = 0u; i < ${headDim / 4}u; i++) { sum += dot(q[h * ${headDim / 4}u + i], keys[at + i]); }
        scores[h * ${context}u + t] = sum * ${1 / Math.sqrt(headDim)};
      }`,
    // One workgroup per head.
    softmax: `
      @group(0) @binding(0) var<uniform> pos: u32;
      @group(0) @binding(1) var<storage, read_write> scores: array<f32>;
      ${partial}
      ${together} {
        let start = group.x * ${context}u;
        var peak = -1e30;
        for (var t = me; t <= pos; t += ${GPU_GROUP}u) { peak = max(peak, scores[start + t]); }
        partial[me] = peak;
        workgroupBarrier();
        for (var i = 0u; i < ${GPU_GROUP}u; i++) { peak = max(peak, partial[i]); }
        workgroupBarrier();
        var sum = 0.0;
        for (var t = me; t <= pos; t += ${GPU_GROUP}u) {
          let e = exp(scores[start + t] - peak);
          scores[start + t] = e;
          sum += e;
        }
        partial[me] = sum;
        workgroupBarrier();
        sum = 0.0;
        for (var i = 0u; i < ${GPU_GROUP}u; i++) { sum += partial[i]; }
        for (var t = me; t <= pos; t += ${GPU_GROUP}u) { scores[start + t] /= sum; }
      }`,
    // Each head's values, added up in proportion to the scores.
    mix: `
      @group(0) @binding(0) var<uniform> pos: u32;
      @group(0) @binding(1) var<storage, read> scores: array<f32>;
      @group(0) @binding(2) var<storage, read> values: array<vec4f>;
      @group(0) @binding(3) var<storage, read_write> out: array<vec4f>;
      ${main} {
        if (id.x >= ${c.dim / 4}u) { return; }
        let h = id.x / ${headDim / 4}u;
        let at = h / ${c.n_heads / c.n_kv_heads}u * ${headDim / 4}u + id.x % ${headDim / 4}u;
        var sum = vec4f();
        for (var t = 0u; t <= pos; t++) { sum += scores[h * ${context}u + t] * values[t * ${kvDim / 4}u + at]; }
        out[id.x] = sum;
      }`,
    // h1 = SiLU(h1) * h3
    gate: `
      @group(0) @binding(0) var<storage, read_write> h1: array<vec4f>;
      @group(0) @binding(1) var<storage, read> h3: array<vec4f>;
      ${main} {
        if (id.x >= ${c.hidden_dim / 4}u) { return; }
        let v = h1[id.x];
        h1[id.x] = v / (1.0 + exp(min(-v, vec4f(80.0)))) * h3[id.x];
      }`,
  };
}

function matvecShader(cols, main) {
  const wide = cols % 16 === 0; // false only for the tiny test model
  const sum = [0, 1, 2, 3].map((n) => `dot(unpack4x8snorm(v[${n}]), x[i * 4u + ${n}u])`).join(" + ");
  return `
      @group(0) @binding(0) var<storage, read> w: array<${wide ? "vec4u" : "u32"}>;
      @group(0) @binding(1) var<storage, read> info: array<vec2f>;
      @group(0) @binding(2) var<storage, read> x: array<vec4f>;
      @group(0) @binding(3) var<storage, read_write> out: array<f32>;
      ${main} {
        let r = id.x;
        if (r >= arrayLength(&info)) { return; }
        var sum = 0.0;
        for (var i = 0u; i < ${cols / (wide ? 16 : 4)}u; i++) {
          let v = w[r * ${cols / (wide ? 16 : 4)}u + i];
          sum += ${wide ? sum : "dot(unpack4x8snorm(v), x[i])"};
        }
        out[r] = sum * info[r].x + info[r].y;
      }`;
}

// Returns null if there is no usable GPU, so that the caller can use the CPU. `software`
// also accepts a GPU that is only imitated by the CPU, which is slower than llama.js.
export async function openGpu(manifest, context, { software = false, onLost }) {
  let model = null;
  try {
    const adapter = navigator.gpu && await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter || (!software && adapter.info && adapter.info.isFallbackAdapter)) return null;
    // The defaults allow 256 MB per buffer and 128 MB per binding. Ask for more if needed.
    const largest = Math.max(...manifest.tensors.map((t) => t.shape.reduce((a, b) => a * b)));
    const requiredLimits = {};
    for (const name of ["maxBufferSize", "maxStorageBufferBindingSize"]) {
      requiredLimits[name] = Math.min(adapter.limits[name], Math.max(largest, name === "maxBufferSize" ? 2 ** 28 : 2 ** 27));
    }
    const device = await adapter.requestDevice({ requiredLimits });
    model = new LlamaGPU(device, manifest, context, onLost);
    await model.prepare(shaders(model.config, model.context));
    return model;
  } catch (error) {
    if (model) model.close();
    return null;
  }
}

class LlamaGPU {
  constructor(device, manifest, context, onLost) {
    const c = (this.config = manifest.config);
    if (c.dim / c.n_heads % 4 || c.hidden_dim % 4) throw new Error("Unsupported shape for the GPU");
    this.device = device;
    this.context = Math.min(context, c.context);
    this.closed = false;
    const lost = () => { if (!this.closed) onLost(); };
    device.lost.then(lost);
    device.onuncapturederror = lost;
    this.manifest = manifest;
    this.missing = new Set(manifest.tensors.flatMap((t) => t.parts.map((p) => p.file)));
    this.queued = 0;
  }

  buffer(bytes, usage = 0) {
    return this.device.createBuffer({
      size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | usage,
    });
  }

  upload(data) {
    const buffer = this.buffer(data.byteLength);
    this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  // Run `work`, and throw if the GPU refuses any of it.
  async checked(work) {
    for (const kind of ["validation", "out-of-memory"]) this.device.pushErrorScope(kind);
    const result = await work();
    const errors = await Promise.all([this.device.popErrorScope(), this.device.popErrorScope()]);
    const error = errors.find(Boolean);
    if (error) throw new Error(error.message);
    return result;
  }

  // Claim all the memory and compile the shaders before any file arrives.
  async prepare(code) {
    const { device, config: c, context } = this;
    const kvDim = c.dim / c.n_heads * c.n_kv_heads;
    await this.checked(async () => {
      this.tensors = {};
      for (const { name, dtype, shape: [rows, cols = 0] } of this.manifest.tensors) {
        if (cols && dtype !== "q8") throw new Error(`${name}: the GPU engine only reads int8`);
        // info: scale and bias per row. Kept here until every file has arrived.
        this.tensors[name] = cols
          ? { rows, cols, data: this.buffer(rows * cols), info: new Float32Array(rows * 2) }
          : { rows, values: new Float32Array(rows) };
      }
      const floats = (n) => this.buffer(n * 4);
      this.b = {
        pos: device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
        row: floats(c.dim / 4), rowInfo: floats(2),
        x: floats(c.dim), normed: floats(c.dim), delta: floats(c.dim), mixed: floats(c.dim),
        q: floats(c.dim), k: floats(kvDim), v: floats(kvDim),
        h1: floats(c.hidden_dim), h3: floats(c.hidden_dim),
        scores: floats(c.n_heads * context), logits: floats(c.vocab_size),
        answer: device.createBuffer({ size: c.vocab_size * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      };
      this.caches = Array.from({ length: c.n_layers }, () => ({ keys: floats(context * kvDim), values: floats(context * kvDim) }));
      const made = await Promise.all(Object.entries(code).map(async ([step, wgsl]) => [
        step, await device.createComputePipelineAsync({
          layout: "auto", compute: { module: device.createShaderModule({ code: wgsl }) },
        }),
      ]));
      this.pipelines = Object.fromEntries(made);
    });
  }

  // Send one downloaded file to the GPU. The caller can then drop the buffer.
  place(file, buffer) {
    if (!this.missing.has(file)) throw new Error("Not a weight file: " + file);
    for (const { name, parts } of this.manifest.tensors) {
      const t = this.tensors[name];
      for (const part of parts) {
        if (part.file !== file) continue;
        const [from, to] = part.rows;
        if (!t.cols) {
          t.values.set(new Float32Array(buffer, part.offset, to - from), from);
          continue;
        }
        this.device.queue.writeBuffer(t.data, from * t.cols, buffer, part.offset, (to - from) * t.cols);
        const scale = new Float32Array(buffer, part.scale_offset, to - from);
        for (let r = from; r < to; r++) t.info[r * 2] = scale[r - from] * 127; // the shader reads int8 as n / 127
      }
    }
    this.missing.delete(file);
  }

  // List every step of forward(). Called once all files are in place.
  async finish() {
    const { config: c, context, b, tensors } = this;
    const steps = (this.steps = []);
    const add = (name, buffers, count) => {
      const pipeline = this.pipelines[name];
      steps.push({
        pipeline, count,
        group: this.device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: buffers.map((r, binding) => ({ binding, resource: r.buffer ? r : { buffer: r } })),
        }),
      });
    };
    const groups = (n) => Math.ceil(n / GPU_GROUP);
    const multiply = (out, w, x) => {
      // A table too big for one binding is done in parts. 64 rows keep offsets aligned.
      const most = Math.floor(this.device.limits.maxStorageBufferBindingSize / w.cols / 64) * 64;
      for (let from = 0; from < w.rows; from += most) {
        const n = Math.min(most, w.rows - from);
        add(`matvec${w.cols}`, [
          { buffer: w.data, offset: from * w.cols, size: n * w.cols },
          { buffer: w.infoBuffer, offset: from * 8, size: n * 8 },
          x,
          { buffer: out, offset: from * 4, size: n * 4 },
        ], groups(n));
      }
    };

    await this.checked(async () => {
      for (let i = 0; i < c.n_layers; i++) {
        for (const name of "qkv") {
          const bias = tensors[`layers.${i}.b${name}`];
          if (bias) bias.values.forEach((v, r) => { tensors[`layers.${i}.w${name}`].info[r * 2 + 1] = v; });
        }
      }
      for (const t of Object.values(tensors)) {
        if (!t.cols) continue;
        t.infoBuffer = this.upload(t.info);
        t.info = null;
      }
      const half = c.dim / c.n_heads / 2;
      const turns = new Float32Array(context * half * 2);
      for (let i = 0; i < context * half; i++) {
        const angle = Math.floor(i / half) / Math.pow(c.rope_theta, (i % half) / half);
        turns[i * 2] = Math.cos(angle);
        turns[i * 2 + 1] = Math.sin(angle);
      }
      b.turns = this.upload(turns);

      const norm = (name) => add("addNorm", [b.x, b.delta, this.upload(tensors[name].values), b.normed], 1);
      add("embed", [b.row, b.rowInfo, b.x], groups(c.dim / 4));
      for (let i = 0; i < c.n_layers; i++) {
        const get = (name) => tensors[`layers.${i}.${name}`];
        const { keys, values } = this.caches[i];
        norm(`layers.${i}.attn_norm`);
        multiply(b.q, get("wq"), b.normed);
        multiply(b.k, get("wk"), b.normed);
        multiply(b.v, get("wv"), b.normed);
        add("store", [b.pos, b.q, b.k, b.v, keys, values, b.turns], groups(c.dim / 2));
        add("score", [b.pos, b.q, keys, b.scores], (pos) => groups(c.n_heads * (pos + 1)));
        add("softmax", [b.pos, b.scores], c.n_heads);
        add("mix", [b.pos, b.scores, values, b.mixed], groups(c.dim / 4));
        multiply(b.delta, get("wo"), b.mixed);
        norm(`layers.${i}.ffn_norm`);
        multiply(b.h1, get("w1"), b.normed);
        multiply(b.h3, get("w3"), b.normed);
        add("gate", [b.h1, b.h3], groups(c.hidden_dim / 4));
        multiply(b.delta, get("w2"), b.h1);
      }
      norm("norm");
      this.logitsFrom = steps.length;
      multiply(b.logits, c.tied_embeddings ? tensors.embed : tensors.output, b.normed);
    });
    return this;
  }

  // Same contract as LlamaCPU.forward, but returns a promise. Await it before the next call.
  async forward(token, pos, wantLogits = true) {
    const { device, b, config } = this;
    checkInput(token, pos, config.vocab_size, this.context);
    const { embed } = this.tensors;
    device.queue.writeBuffer(b.pos, 0, new Uint32Array([pos]));
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(embed.data, token * embed.cols, b.row, 0, embed.cols);
    encoder.copyBufferToBuffer(embed.infoBuffer, token * 8, b.rowInfo, 0, 8);
    encoder.clearBuffer(b.delta);
    const pass = encoder.beginComputePass();
    for (const { pipeline, group, count } of wantLogits ? this.steps : this.steps.slice(0, this.logitsFrom)) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(typeof count === "function" ? count(pos) : count);
    }
    pass.end();
    if (wantLogits) encoder.copyBufferToBuffer(b.logits, 0, b.answer, 0, b.answer.size);
    device.queue.submit([encoder.finish()]);
    if (!wantLogits) {
      // Let a few tokens queue up, but not so many that the screen stutters or Stop lags.
      if (++this.queued % 4 === 0) await device.queue.onSubmittedWorkDone();
      return null;
    }
    await b.answer.mapAsync(GPUMapMode.READ);
    const logits = new Float32Array(b.answer.getMappedRange().slice(0));
    b.answer.unmap();
    return logits;
  }

  // Frees all of the GPU's memory at once.
  close() {
    this.closed = true;
    this.device.destroy();
  }
}
