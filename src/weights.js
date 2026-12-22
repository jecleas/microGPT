// Turns the manifest's list of tensor parts into typed arrays, one file at a time.

function halfToFloat(h) {
  const sign = h >> 15 ? -1 : 1;
  const exponent = (h >> 10) & 31;
  const fraction = h & 1023;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

// Storage for one tensor. int8 has a scale per row, int4 a scale per 32 weights.
function allocate({ name, shape: [rows, cols = 1], dtype }) {
  if (dtype === "q4") {
    const groups = cols / 32;
    return { rows, cols, dtype, groups, data: new Uint8Array(rows * (cols / 2)), scale: new Float32Array(rows * groups) };
  }
  if (dtype === "q8") {
    if (cols % 4) throw new Error(`${name}: int8 rows must be a multiple of 4 long`);
    const data = new Int8Array(rows * cols);
    // `words` is the same bytes, four at a time.
    return { rows, cols, dtype, data, words: new Int32Array(data.buffer), scale: new Float32Array(rows) };
  }
  if (dtype !== "f32") throw new Error(`${name}: unknown type ${dtype}`);
  return { rows, cols, dtype, data: new Float32Array(rows * cols) };
}

export class Weights {
  constructor(manifest) {
    this.tensors = {};
    this.byFile = new Map();
    for (const t of manifest.tensors) {
      this.tensors[t.name] = allocate(t);
      for (const part of t.parts) {
        if (!this.byFile.has(part.file)) this.byFile.set(part.file, []);
        this.byFile.get(part.file).push({ name: t.name, part });
      }
    }
    this.missing = new Set(this.byFile.keys());
  }

  // Copy one downloaded file into its final place. The caller can then drop the buffer.
  place(file, buffer) {
    const parts = this.byFile.get(file);
    if (!parts) throw new Error("Not a weight file: " + file);
    for (const { name, part } of parts) {
      const t = this.tensors[name];
      const [from, to] = part.rows;
      const perRow = t.data.length / t.rows;
      t.data.set(new t.data.constructor(buffer, part.offset, (to - from) * perRow), from * perRow);
      if (t.dtype === "q8") {
        t.scale.set(new Float32Array(buffer, part.scale_offset, to - from), from);
      } else if (t.dtype === "q4") {
        const halves = new Uint16Array(buffer, part.scale_offset, (to - from) * t.groups);
        for (let i = 0; i < halves.length; i++) t.scale[from * t.groups + i] = halfToFloat(halves[i]);
      }
    }
    this.missing.delete(file);
  }
}
