import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { part, ready, say, turnDone } from "./page-helpers.js";

// dist/ as GitHub Pages serves it, from a folder below the site's root.
test("dist/index.html works straight from the repository", async (t) => {
  const dist = fileURLToPath(new URL("../dist", import.meta.url));
  const missing = [];
  const server = createServer((req, res) => {
    const name = req.url.replace(/^\/microGPT\//, "/").replace(/^\/$/, "/index.html");
    if (!existsSync(dist + name)) {
      if (name !== "/favicon.ico") missing.push(name);
      return res.writeHead(404).end();
    }
    res.writeHead(200, { "content-type": name.endsWith(".html") ? "text/html" : "application/octet-stream" });
    res.end(readFileSync(dist + name));
  });
  await new Promise((r) => server.listen(0, r));
  const { chromium } = createRequire(import.meta.url)("playwright");
  const browser = await chromium.launch();
  t.after(async () => { await browser.close(); server.closeAllConnections(); server.close(); });

  const page = await (await browser.newContext({ viewport: { width: 375, height: 700 } })).newPage();
  await page.goto(`http://localhost:${server.address().port}/microGPT/`);
  await ready(page);
  assert.deepEqual(await part(page, "model").locator("option").allTextContents(),
    ["TinyStories 15M (16 MB)", "SmolLM2 135M (136 MB)", "GPT-2 small (126 MB)", "Qwen2.5 0.5B (499 MB)"]);
  await say(page, "a small robot");
  assert.match(await turnDone(page), /there was a small robot\./);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
  assert.deepEqual(missing, []);
});
