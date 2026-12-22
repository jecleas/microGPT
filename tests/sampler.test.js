import test from "node:test";
import assert from "node:assert/strict";
import { Sampler } from "../src/sampler.js";

const logits = () => Float32Array.from([1, 3, 2, -1, 0]);
const draw = (opts, n = 4000) => {
  const s = new Sampler({ repetitionPenalty: 1, seed: 7, ...opts });
  return Array.from({ length: n }, () => s.sample(logits()));
};

test("temperature 0 is greedy", () => assert.ok(draw({ temperature: 0 }, 20).every((t) => t === 1)));

test("the same seed repeats, another seed differs", () => {
  assert.deepEqual(draw({}, 50), draw({}, 50));
  assert.notDeepEqual(draw({}, 50), draw({ seed: 8 }, 50));
});

test("frequencies follow the softmax", () => {
  const got = draw({ temperature: 1, topP: 1 }, 40000);
  const e = Array.from(logits(), Math.exp);
  const sum = e.reduce((a, b) => a + b);
  e.forEach((v, i) => assert.ok(Math.abs(got.filter((t) => t === i).length / 40000 - v / sum) < 0.01));
});

test("top-p keeps the smallest set that reaches p", () => {
  // Softmax is about 0.64, 0.23, 0.09 for tokens 1, 2, 0.
  assert.deepEqual([...new Set(draw({ temperature: 1, topP: 0.6 }))], [1]);
  assert.deepEqual([...new Set(draw({ temperature: 1, topP: 0.8 }))].sort(), [1, 2]);
});

test("repetition penalty lowers used tokens, whatever their sign", () => {
  const s = new Sampler({ temperature: 0, repetitionPenalty: 2 });
  const l = logits();
  assert.equal(s.sample(l, [1, 1, 3]), 2);
  assert.deepEqual([...l], [1, 1.5, 2, -2, 0]);
});
