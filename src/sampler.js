// Picks the next token from the logits.

export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

// Small seeded generator (mulberry32), so a seed gives the same story every time.
function seededRandom(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Sampler {
  constructor({ temperature = 0.8, topP = 0.9, repetitionPenalty = 1.1, seed = null } = {}) {
    Object.assign(this, { temperature, topP, repetitionPenalty });
    this.random = seed === null ? Math.random : seededRandom(seed);
  }

  // `recent` lists the tokens the repetition penalty applies to. Changes logits in place.
  sample(logits, recent = []) {
    const { temperature, topP, repetitionPenalty } = this;
    if (repetitionPenalty !== 1) {
      for (const t of new Set(recent)) {
        logits[t] = logits[t] > 0 ? logits[t] / repetitionPenalty : logits[t] * repetitionPenalty;
      }
    }
    const best = argmax(logits);
    if (temperature <= 0) return best;

    // Work with probabilities relative to the best token.
    const n = logits.length;
    const probs = new Float32Array(n);
    let total = 0;
    for (let i = 0; i < n; i++) total += probs[i] = Math.exp((logits[i] - logits[best]) / temperature);

    let candidates = null;
    let mass = total;
    if (topP > 0 && topP < 1) {
      // Tokens below this cutoff can't be in the top-p set, so skip sorting them.
      const cutoff = ((1 - topP) / (n - 1)) * total;
      candidates = [];
      for (let i = 0; i < n; i++) if (probs[i] >= cutoff) candidates.push(i);
      candidates.sort((a, b) => probs[b] - probs[a]);
      mass = 0;
      let keep = 0;
      while (keep < candidates.length && mass < topP * total) mass += probs[candidates[keep++]];
      candidates.length = keep;
    }
    let r = this.random() * mass;
    const count = candidates ? candidates.length : n;
    for (let i = 0; i < count; i++) {
      const id = candidates ? candidates[i] : i;
      r -= probs[id];
      if (r < 0) return id;
    }
    return best; // only reached through rounding
  }
}
