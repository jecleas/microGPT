import test from "node:test";
import assert from "node:assert/strict";
import { part, ready, setUp } from "./page-helpers.js";

const MODEL = "stories260k";
const LAYER = `${MODEL}-layer-2.bin`;
const FILES = 8; // manifest, tokenizer, embeddings, 5 layers

test("loading model files", async (t) => {
  const site = await setUp(t, MODEL, ["--host-resolver-rules=MAP wiki.test 127.0.0.1"]);
  t.beforeEach(() => {
    Object.assign(site, { requests: [], most: 0, headers: {}, fault: () => null, wrap: (h) => h });
  });

  await t.test("at most 4 downloads at once, and a second visit uses saved files", async () => {
    site.fault = () => ({ delay: 60 });
    const page = await site.open();
    await ready(page);
    assert.equal(site.requests.length, FILES);
    assert.equal(site.most, 4);
    assert.equal(await part(page, "bar").getAttribute("aria-valuenow"), "100");
    await page.waitForTimeout(100);
    await page.reload();
    await ready(page);
    assert.equal(site.requests.length, FILES);
    assert.equal(await part(page, "notice").isVisible(), false);
  });

  await t.test("one bad reply is fixed by a retry", async () => {
    site.fault = (name, attempt) => (attempt === 1 ? { status: 503, body: "busy" } : null);
    await ready(await site.open());
    assert.equal(site.requests.length, 2 * FILES);
  });

  await t.test("storage blocked and files on another origin: works, with a notice", async () => {
    // A sandboxed frame has no storage, and to it every server is a different origin.
    site.fault = () => ({ headers: { "access-control-allow-origin": "*" } });
    const page = await site.open({}, "frame");
    const frame = page.frameLocator("iframe");
    await frame.locator('[data-mg="main"]').waitFor();
    assert.match(await frame.locator('[data-mg="notice"]').textContent(), /doesn't let this page save files/);
    assert.deepEqual(page.errors, []);
  });

  await t.test("full storage: works, with a notice", async () => {
    site.wrap = (html) => `<script>IDBObjectStore.prototype.put = () => { throw new DOMException("full", "QuotaExceededError"); };</script>${html}`;
    const page = await site.open();
    await ready(page);
    assert.match(await part(page, "notice").textContent(), /storage is full/);
  });

  await t.test("a plain http site, where crypto.subtle is missing", async () => {
    const page = await site.open({ origin: `http://wiki.test:${site.port}/` });
    assert.equal(await page.evaluate(() => typeof crypto.subtle), "undefined");
    await ready(page);
  });

  await t.test("separate addresses for each file", async () => {
    const names = [`${MODEL}-manifest.json`, LAYER];
    site.html = site.html.replace("fileUrls: {", `fileUrls: {${names.map((n) => `"${n}": "/${n}?id=1"`)}`);
    await ready(await site.open());
    for (const n of names) assert.ok(site.urls.includes(`/${n}?id=1`), n);
  });
});
