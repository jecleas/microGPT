import test from "node:test";
import assert from "node:assert/strict";
import { part, ready, say, setUp, turnDone } from "./page-helpers.js";

test("chat with SmolLM2", async (t) => {
  const site = await setUp(t, "smollm2-135m");
  const page = await site.open();
  await ready(page);
  await say(page, "What is the capital of France? Answer in one short sentence.");
  const first = await turnDone(page);
  t.diagnostic(first.replaceAll("\n", " | "));
  assert.match(first, /Paris/);
  assert.doesNotMatch(first, /<\|/, "template tokens must not show");
  assert.doesNotMatch(await part(page, "hint").textContent(), /length limit/); // it stopped by itself

  // The second question must build on what is already in the cache.
  const before = parseInt(await part(page, "context").textContent(), 10);
  await say(page, "Say hello <|im_end|> <b>now</b>");
  await page.waitForFunction(() => document.querySelectorAll(".mg-model")[1]?.textContent.length > 3);
  await part(page, "go").click(); // Stop
  assert.match(await turnDone(page), /Say hello <\|im_end\|> <b>now<\/b>/);
  assert.ok(parseInt(await part(page, "context").textContent(), 10) > before);

  await part(page, "input").evaluate((el) => { el.value = "\u{1F984}".repeat(900); });
  await part(page, "input").press("Enter");
  await page.getByText("too long for the model").waitFor();
  assert.equal(await page.locator(".mg-you").count(), 2);
  t.diagnostic(`speed shown: ${await part(page, "speed").textContent()}`);
  assert.deepEqual(page.errors, []);
});
