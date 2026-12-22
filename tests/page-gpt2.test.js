import test from "node:test";
import assert from "node:assert/strict";
import { part, ready, say, setUp, turnDone } from "./page-helpers.js";

test("free text with GPT-2", async (t) => {
  const site = await setUp(t, "gpt2");
  const page = await site.open();
  await ready(page);
  await part(page, "seed").evaluate((el) => { el.value = "4"; });
  await say(page, "The old lighthouse keeper opened the door and");
  const first = await turnDone(page);
  t.diagnostic(first.replaceAll("\n", " | "));
  // Read without the hidden "You: " label, the passage runs straight on.
  const passage = () => page.evaluate(() => {
    const copy = document.querySelector('[data-mg="story"]').cloneNode(true);
    copy.querySelectorAll(".mg-sr").forEach((e) => e.remove());
    return copy.textContent;
  });
  assert.match(await passage(), /^The old lighthouse keeper opened the door and[\s,]\S/);
  const { length } = await passage();
  await say(page, "suddenly");
  await page.waitForFunction(() => document.querySelectorAll(".mg-model")[1]?.textContent.length > 3);
  await part(page, "go").click(); // Stop
  await turnDone(page);
  assert.match((await passage()).slice(length), /^ suddenly/);
  t.diagnostic(`speed shown: ${await part(page, "speed").textContent()}`);
  assert.deepEqual(page.errors, []);
});
