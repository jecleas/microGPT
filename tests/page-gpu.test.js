import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { SOFTWARE_GPU } from "./gpu-checks.js";
import { part, ready, say, setUp, turnDone } from "./page-helpers.js";

const SMALL = "stories15m", BIG = "smollm2-135m";

test("the page on a GPU", async (t) => {
  const site = await setUp(t, [SMALL, BIG], SOFTWARE_GPU);
  const auto = site.html;
  const forced = auto.replace('backend: "auto"', 'backend: "gpu"');
  assert.notEqual(auto, forced);
  const backend = (page) => part(page, "backend").textContent();

  await t.test("a GPU imitated by the CPU is not used by default", async () => {
    const page = await site.open();
    await ready(page);
    assert.equal(await backend(page), "CPU (background)");
  });

  site.html = forced;
  const context = await site.browser.newContext();
  const page = await site.open({}, "", context);

  await t.test("a story can be stopped and continued", async () => {
    await ready(page);
    assert.equal(await backend(page), "GPU");
    await say(page, "a red kite");
    await page.waitForFunction(() => document.querySelector(".mg-model")?.textContent.length > 20);
    await part(page, "go").click(); // Stop
    const story = await turnDone(page);
    assert.match(story, /there was a red kite\.\s+\w+/);
    await part(page, "go").click(); // Keep going
    const longer = await turnDone(page);
    assert.ok(longer.startsWith(story) && longer.length > story.length);
  });

  await t.test("switching models frees the GPU's memory", async () => {
    const cdp = await site.browser.newBrowserCDPSession();
    const memory = async () => { // of the process that does the GPU's work, in MB
      await page.waitForTimeout(700);
      const { processInfo } = await cdp.send("SystemInfo.getProcessInfo");
      const { id } = processInfo.find((p) => p.type === "GPU");
      return Number(/VmRSS:\s+(\d+)/.exec(readFileSync(`/proc/${id}/status`, "utf8"))[1]) / 1024;
    };
    const choose = async (id, title) => {
      await part(page, "model").selectOption(id);
      await part(page, "title").filter({ hasText: title }).waitFor();
      if (await part(page, "ask").isVisible()) await part(page, "askYes").click();
      await page.waitForTimeout(50);
      await ready(page);
      assert.equal(await backend(page), "GPU");
    };
    const small = [];
    let big;
    for (let i = 0; i < 5; i++) {
      await choose(BIG, "Tiny chat");
      if (i === 4) big = await memory();
      await choose(SMALL, "Story buddy");
      small.push(await memory());
    }
    t.diagnostic(`GPU process, MB with ${SMALL} after each round trip: ${small.map(Math.round).join(", ")}; with ${BIG}: ${Math.round(big)}`);
    assert.ok(small[4] - small[0] < 30, "memory keeps growing");
    assert.deepEqual(page.errors, []);
  });

  await t.test("if the graphics card fails, the CPU takes over and the text is kept", async () => {
    site.headers = { "content-security-policy": "worker-src 'none'" }; // so the test can reach the device
    const page = await (await site.browser.newContext()).newPage();
    await page.addInitScript(() => {
      const request = GPUAdapter.prototype.requestDevice;
      GPUAdapter.prototype.requestDevice = async function (...args) {
        return (window.device = await request.apply(this, args));
      };
    });
    await page.goto(site.url);
    await ready(page);
    assert.equal(await backend(page), "GPU");
    await say(page, "a red kite");
    await page.waitForFunction(() => document.querySelector(".mg-model")?.textContent.length > 20);
    await page.evaluate(() => window.device.destroy());
    await page.getByText("graphics card stopped working").waitFor();
    await ready(page);
    assert.equal(await backend(page), "CPU (this page)");
    assert.match(await part(page, "story").innerText(), /there was a red kite\.\s+\w+/);
    await part(page, "go").click(); // Keep going
    await turnDone(page);
  });
});
