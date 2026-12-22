import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { part, ready, say, setUp, turnDone } from "./page-helpers.js";

const SMALL = "stories15m", BIG = "smollm2-135m";

test("switching models", async (t) => {
  const site = await setUp(t, [SMALL, BIG]);
  const context = await site.browser.newContext();
  const page = await site.open({}, "", context);
  await ready(page);
  const choose = (id) => part(page, "model").selectOption(id);
  const asked = () => part(page, "ask").isVisible();
  const loaded = async (title) => {
    await part(page, "title").filter({ hasText: title }).waitFor();
    await ready(page);
  };

  await t.test("the big model asks first, showing its size", async () => {
    await choose(BIG);
    await part(page, "ask").waitFor();
    assert.match(await part(page, "askText").textContent(), /136 MB/);
    assert.ok(!site.requests.some((n) => n.startsWith(BIG)));
    assert.equal(await part(page, "title").textContent(), "Tiny chat");
    assert.equal(await part(page, "main").isVisible(), false, "the story page must not show under a chat model");
    await part(page, "askNo").click();
    assert.equal(await part(page, "title").textContent(), "Story buddy");
    assert.equal(await part(page, "model").inputValue(), SMALL);
    assert.equal(await part(page, "main").isVisible(), true);
  });

  await t.test("switching in the middle of a download cancels it", async () => {
    site.fault = () => ({ delay: 300 });
    await choose(BIG);
    await part(page, "askYes").click();
    await page.waitForFunction(() => document.querySelectorAll(".mg-lit").length > 2);
    await choose(SMALL);
    await loaded("Story buddy");
    const count = site.requests.length;
    await page.waitForTimeout(500);
    assert.equal(site.requests.length, count);
    assert.ok(count < 40, `${count} requests`);
    assert.equal(await part(page, "alert").isVisible(), false);
    site.fault = () => null;
  });

  await t.test("each model keeps its own history, and a turn in progress is kept", async () => {
    await say(page, "a red kite");
    await page.waitForFunction(() => document.querySelector(".mg-model")?.textContent.length > 20);
    await choose(BIG); // stops the story
    await part(page, "askYes").click();
    await loaded("Tiny chat");
    assert.equal(await part(page, "story").textContent(), "");
    await say(page, "Hi");
    await turnDone(page);
    await choose(SMALL);
    await loaded("Story buddy");
    const story = await part(page, "story").innerText();
    assert.match(story, /there was a red kite\.\s+\w+/);
    assert.doesNotMatch(story, /Hi/);
    await part(page, "go").click(); // Keep going
    await turnDone(page);
    assert.ok((await part(page, "story").innerText()).startsWith(story));
  });

  await t.test("10 switches do not grow memory", async () => {
    const cdp = await site.browser.newBrowserCDPSession();
    const heap = await context.newCDPSession(page);
    const memory = async () => { // of the page's process, in MB, with the small model loaded
      await heap.send("HeapProfiler.collectGarbage");
      await page.waitForTimeout(700);
      const { processInfo } = await cdp.send("SystemInfo.getProcessInfo");
      return Math.max(...processInfo.filter((p) => p.type === "renderer").map(({ id }) =>
        Number(/VmRSS:\s+(\d+)/.exec(readFileSync(`/proc/${id}/status`, "utf8"))[1]) / 1024));
    };
    const requests = site.requests.length;
    const sizes = [await memory()];
    let big = 0;
    for (let i = 0; i < 5; i++) {
      await choose(BIG);
      await loaded("Tiny chat"); // saved files, so it does not ask
      assert.equal(await asked(), false);
      if (i === 4) big = await memory();
      await choose(SMALL);
      await loaded("Story buddy");
      assert.equal(page.workers().length, 1);
      sizes.push(await memory());
    }
    t.diagnostic(`MB with ${SMALL} after each round trip: ${sizes.map(Math.round).join(", ")}; with ${BIG}: ${Math.round(big)}`);
    assert.equal(site.requests.length, requests);
    // A leak of either model would add at least 16 MB every round.
    assert.ok(sizes[5] - sizes[1] < 30, "memory keeps growing");
    assert.ok(big - sizes[5] > 60, "the big model should be freed");
    assert.deepEqual(page.errors, []);
  });
});
