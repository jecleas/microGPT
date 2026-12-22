import test from "node:test";
import assert from "node:assert/strict";
import { part, ready, say, setUp, turnDone } from "./page-helpers.js";

test("chat with Qwen2.5", async (t) => {
  const site = await setUp(t, "qwen2.5-0.5b");
  const page = await site.open();
  await ready(page);
  await say(page, "What is the capital of France? Answer in one short sentence.");
  const answer = await turnDone(page);
  t.diagnostic(answer.replaceAll("\n", " | "));
  assert.match(answer, /Paris/);
  assert.doesNotMatch(answer, /<\|/, "template tokens must not show");
  assert.doesNotMatch(await part(page, "hint").textContent(), /length limit/); // it stopped by itself
  t.diagnostic(`speed shown: ${await part(page, "speed").textContent()}`);
  assert.deepEqual(page.errors, []);
});
