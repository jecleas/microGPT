import test from "node:test";
import assert from "node:assert/strict";
import { part, ready, say, setUp, turnDone } from "./page-helpers.js";

test("the page with stories15M, on a phone", async (t) => {
  const site = await setUp(t, "stories15m");
  const page = await site.open({ viewport: { width: 320, height: 640 }, isMobile: true, hasTouch: true });
  await ready(page);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);

  await say(page, "a dragon who is afraid of the dark");
  await page.waitForFunction(() => document.querySelector(".mg-model")?.textContent.length > 20);
  await part(page, "go").click(); // Stop
  const stopped = await turnDone(page);
  assert.match(stopped, /there was a dragon who was afraid of the dark\./);

  // Fill the 256-token context; the page must say so and keep working.
  for (let i = 0; i < 5; i++) await say(page, `The dragon ran ${i} times.`).then(() => turnDone(page));
  assert.equal(await part(page, "forgot").isVisible(), true);
  t.diagnostic(`speed shown: ${await part(page, "speed").textContent()}`);
  assert.deepEqual(page.errors, []);
});
