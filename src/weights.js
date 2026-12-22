// Turns the manifest's list of tensor parts into typed arrays, one file at a time.

function f16ToF32(h) {
  const s = (h >> 15) ? -1 : 1;
  const e = (h >> 10) & 31;
  const m = h & 1023;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}

export class Weights {
  constructor(manifest) {
    this.tensors = {};
    this.byFile = new Map();
    for (const t of manifest.tensors) {
      const rows = t.shape[0];
      const cols = t.shape.length > 1 ? t.shape[1] : 1;
      const dtype = t.dtype;
      if (dtype === "q4") {
        const groupSize = t.group_size || 32;
        const groups = cols / groupSize;
        this.tensors[t.name] = {
          rows, cols, dtype, q8: false, groupSize, groups,
          data: new Uint8Array(rows * (cols >> 1)),
          scale: new Float32Array(rows * groups),
        };
      } else {
        const q8 = dtype === "q8";
        this.tensors[t.name] = {
          rows, cols, dtype, q8,
          data: q8 ? new Int8Array(rows * cols) : new Float32Array(rows * cols),
          scale: q8 ? new Float32Array(rows) : null,
        };
      }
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
      const [a, b] = part.rows;
      const rowCount = b - a;
      if (t.dtype === "q4") {
        const halfCols = t.cols >> 1;
        t.data.set(new Uint8Array(buffer, part.offset, rowCount * halfCols), a * halfCols);
        const sc16 = new Uint16Array(buffer, part.scale_offset, rowCount * t.groups);
        const outBase = a * t.groups;
        for (let i = 0; i < sc16.length; i++) t.scale[outBase + i] = f16ToF32(sc16[i]);
      } else {
        const n = rowCount * t.cols;
        const View = t.q8 ? Int8Array : Float32Array;
        t.data.set(new View(buffer, part.offset, n), a * t.cols);
        if (t.q8) t.scale.set(new Float32Array(buffer, part.scale_offset, rowCount), a);
      }
    }
    this.missing.delete(file);
  }
}
