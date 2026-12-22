// Turns the manifest's list of tensor parts into typed arrays, one file at a time.

export class Weights {
  constructor(manifest) {
    this.tensors = {};
    this.byFile = new Map();
    for (const t of manifest.tensors) {
      const rows = t.shape[0];
      const cols = t.shape.length > 1 ? t.shape[1] : 1;
      const q8 = t.dtype === "q8";
      this.tensors[t.name] = {
        rows, cols, q8,
        data: q8 ? new Int8Array(rows * cols) : new Float32Array(rows * cols),
        scale: q8 ? new Float32Array(rows) : null,
      };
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
      const n = (b - a) * t.cols;
      const View = t.q8 ? Int8Array : Float32Array;
      t.data.set(new View(buffer, part.offset, n), a * t.cols);
      if (t.q8) t.scale.set(new Float32Array(buffer, part.scale_offset, b - a), a);
    }
    this.missing.delete(file);
  }
}
