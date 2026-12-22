// Shared by the engine tests. Each big model gets its own test files so they run in parallel.
import test from "node:test";
import assert from "node:assert/strict";
import { argmax } from "../src/sampler.js";
import { loadModel, loadReference } from "./helpers.js";

export function checkFloat32(id, limit = Infinity) {
  test(`${id}: float32 logits match the reference`, (t) => {
    const { manifest, model } = loadModel("models/f32", id);
    for (const name of ["greedy", "sampled"]) {
      const ref = loadReference(id, name, manifest.config.vocab_size);
      assert.ok(ref.steps >= 200);
      const steps = Math.min(limit, ref.steps);
      let worst = 0;
      for (let pos = 0; pos < steps; pos++) {
        const got = model.forward(ref.tokens[pos], pos);
        const want = ref.logits(pos);
        for (let i = 0; i < got.length; i++) {
          const diff = Math.abs(got[i] - want[i]);
          if (!(diff <= worst)) worst = diff; // also catches NaN
        }
      }
      t.diagnostic(`${name}: max absolute difference ${worst.toExponential(2)} over ${steps} positions`);
      assert.ok(worst < 0.01, `${worst}`);
    }
  });
}

export function checkInt8(id, names = ["greedy", "sampled"]) {
  test(`${id}: int8 agrees with float32 on the top token (${names.join(", ")})`, (t) => {
    const { manifest, model } = loadModel("dist/models", id);
    for (const name of names) {
      const ref = loadReference(id, name, manifest.config.vocab_size);
      let same = 0;
      const start = performance.now();
      for (let pos = 0; pos < 200; pos++) {
        same += argmax(model.forward(ref.tokens[pos], pos)) === argmax(ref.logits(pos));
      }
      const speed = 200 / ((performance.now() - start) / 1000);
      t.diagnostic(`${name}: ${same}/200 = ${same / 2}%, about ${speed.toFixed(1)} tokens/s in Node`);
      assert.ok(same >= 180, `${same}/200`);
    }
  });
}
