// The number crunching shared by both architectures.

const rounded = new Int32Array(8192); // matvec's input vector, as integers

// out = w * x, for rows of float32.
function matvecFloat(out, w, x) {
  const { rows, cols, data } = w;
  for (let r = 0, p = 0; r < rows; r++) {
    let a = 0, b = 0, c = 0, d = 0, i = 0;
    for (; i + 4 <= cols; i += 4, p += 4) {
      a += data[p] * x[i];
      b += data[p + 1] * x[i + 1];
      c += data[p + 2] * x[i + 2];
      d += data[p + 3] * x[i + 3];
    }
    for (; i < cols; i++, p++) a += data[p] * x[i];
    out[r] = a + b + c + d;
  }
}

// out = w * x, for rows of int8 with one scale each.
//
// x is rounded to integers too, because integer arithmetic is about twice as fast here.
// It gets as many bits as fit without a row's sum overflowing 32 bits: 15 for 576
// columns, 12 for 3072. Weights are read four at a time and picked apart with shifts,
// and four rows run side by side.
function matvecInt8(out, w, x) {
  const { rows, cols, scale, words } = w;
  let peak = 0;
  for (let i = 0; i < cols; i++) {
    const v = Math.abs(x[i]);
    if (v > peak) peak = v;
  }
  if (peak === 0) {
    out.fill(0, 0, rows);
    return;
  }
  const levels = Math.floor(2147483647 / (128 * cols));
  const toInt = levels / peak;
  const fromInt = peak / levels;
  for (let i = 0; i < cols; i++) rounded[i] = Math.round(x[i] * toInt);

  const n = cols >> 2;
  let r = 0;
  let p = 0;
  for (; r + 4 <= rows; r += 4, p += 4 * n) {
    let a = 0, b = 0, c = 0, d = 0;
    for (let i = 0, j = p, end = p + n; j < end; i += 4, j++) {
      const x0 = rounded[i], x1 = rounded[i + 1], x2 = rounded[i + 2], x3 = rounded[i + 3];
      let v = words[j];
      a = (a + Math.imul(v << 24 >> 24, x0) + Math.imul(v << 16 >> 24, x1) + Math.imul(v << 8 >> 24, x2) + Math.imul(v >> 24, x3)) | 0;
      v = words[j + n];
      b = (b + Math.imul(v << 24 >> 24, x0) + Math.imul(v << 16 >> 24, x1) + Math.imul(v << 8 >> 24, x2) + Math.imul(v >> 24, x3)) | 0;
      v = words[j + 2 * n];
      c = (c + Math.imul(v << 24 >> 24, x0) + Math.imul(v << 16 >> 24, x1) + Math.imul(v << 8 >> 24, x2) + Math.imul(v >> 24, x3)) | 0;
      v = words[j + 3 * n];
      d = (d + Math.imul(v << 24 >> 24, x0) + Math.imul(v << 16 >> 24, x1) + Math.imul(v << 8 >> 24, x2) + Math.imul(v >> 24, x3)) | 0;
    }
    out[r] = a * scale[r] * fromInt;
    out[r + 1] = b * scale[r + 1] * fromInt;
    out[r + 2] = c * scale[r + 2] * fromInt;
    out[r + 3] = d * scale[r + 3] * fromInt;
  }
  for (; r < rows; r++) {
    let a = 0;
    for (let i = 0; i < cols; i += 4, p++) {
      const v = words[p];
      a = (a + Math.imul(v << 24 >> 24, rounded[i]) + Math.imul(v << 16 >> 24, rounded[i + 1]) +
        Math.imul(v << 8 >> 24, rounded[i + 2]) + Math.imul(v >> 24, rounded[i + 3])) | 0;
    }
    out[r] = a * scale[r] * fromInt;
  }
}

// out = w * x, for rows of int4: two weights per byte, one scale per 32 weights.
function matvecInt4(out, w, x) {
  const { rows, groups, data, scale } = w;
  for (let r = 0, p = 0, s = 0; r < rows; r++) {
    let sum = 0;
    for (let g = 0, i = 0; g < groups; g++, s++) {
      let part = 0;
      for (let k = 0; k < 16; k++, p++) {
        const byte = data[p];
        part += ((byte & 15) - 8) * x[i++] + ((byte >> 4) - 8) * x[i++];
      }
      sum += part * scale[s];
    }
    out[r] = sum;
  }
}

export function matvec(out, w, x) {
  if (w.dtype === "q8") matvecInt8(out, w, x);
  else if (w.dtype === "q4") matvecInt4(out, w, x);
  else matvecFloat(out, w, x);
}

// out = row `row` of w, added to what is there if `add` is set.
export function lookUp(out, w, row, add = false) {
  const { cols, data } = w;
  if (w.dtype === "q4") {
    for (let i = 0, p = row * (cols >> 1); i < cols; i += 2, p++) {
      const scale = w.scale[row * w.groups + (i >> 5)];
      out[i] = (add ? out[i] : 0) + ((data[p] & 15) - 8) * scale;
      out[i + 1] = (add ? out[i + 1] : 0) + ((data[p] >> 4) - 8) * scale;
    }
    return;
  }
  const scale = w.dtype === "q8" ? w.scale[row] : 1;
  for (let i = 0, p = row * cols; i < cols; i++, p++) out[i] = (add ? out[i] : 0) + data[p] * scale;
}

// Attention for one position. keys and values hold every position so far, one row
// each. Query heads share key/value heads when there are fewer of the latter.
export function attend(out, q, keys, values, pos, { heads, kvHeads, headDim }, scores) {
  const kvDim = kvHeads * headDim;
  const share = heads / kvHeads;
  const norm = 1 / Math.sqrt(headDim);
  out.fill(0);
  for (let h = 0; h < heads; h++) {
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
      for (let i = 0; i < headDim; i++) out[qAt + i] += p * values[v + i];
    }
  }
}

export function checkInput(token, pos, vocabSize, context) {
  if (pos < 0 || pos >= context) throw new RangeError(`Position ${pos} is outside the context`);
  if (!(token >= 0 && token < vocabSize)) throw new RangeError(`Bad token ${token}`);
}
