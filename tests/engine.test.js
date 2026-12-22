import test from "node:test";
import assert from "node:assert/strict";
import { checkFloat32, checkInt8 } from "./engine-checks.js";
import { loadModel } from "./helpers.js";

checkFloat32("stories260k");
checkInt8("stories260k");

test("a layer split over many files gives identical logits", () => {
  const whole = loadModel("dist/models", "stories260k");
  const split = loadModel("models/split", "stories260k");
  assert.ok(split.manifest.files.length > 2 * whole.manifest.files.length);
  for (let pos = 0; pos < 20; pos++) {
    assert.deepEqual(split.model.forward(pos + 5, pos), whole.model.forward(pos + 5, pos));
  }
});

test("bad tokens and full context are refused", () => {
  const { model } = loadModel("dist/models", "stories260k");
  assert.throws(() => model.forward(1, 512), RangeError);
  assert.throws(() => model.forward(512, 0), RangeError);
  assert.throws(() => model.forward(undefined, 0), RangeError);
});
