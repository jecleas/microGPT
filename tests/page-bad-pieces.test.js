import test from "node:test";
import assert from "node:assert/strict";
import { statSync } from "node:fs";
import { failure, part, ready, setUp } from "./page-helpers.js";

const MODEL = "stories260k";
const LAYER = `${MODEL}-layer-2.bin`;
const FILES = 8; // manifest, tokenizer, embeddings, 5 layers

test("missing and damaged files", async (t) => {
  const site = await setUp(t, MODEL);
  t.beforeEach(() => {
    Object.assign(site, { requests: [], most: 0, headers: {}, fault: () => null, wrap: (h) => h });
  });

  await t.test("a missing piece is retried 3 times and named, then Try again fetches only that piece", async () => {
    site.fault = (name) => (name === LAYER ? { status: 404, body: "" } : null);
    const page = await site.open();
    const message = await failure(page);
    assert.match(message, /stories260k-layer-2\.bin was not found \(404\)/);
    assert.equal(site.requests.filter((n) => n === LAYER).length, 4);
    assert.equal(await part(page, "main").isVisible(), false);
    site.fault = () => null;
    site.requests = [];
    await part(page, "retry").click();
    await ready(page);
    assert.deepEqual(site.requests, [LAYER]);
    assert.equal(await part(page, "alert").isVisible(), false);
  });

  await t.test("a corrupt piece is refused and never saved", async () => {
    const { size } = statSync(new URL(`../dist/models/${LAYER}`, import.meta.url));
    site.fault = (name) => (name === LAYER ? { body: Buffer.alloc(size, 7) } : null);
    const page = await site.open();
    assert.match(await failure(page), /layer-2\.bin is damaged or from a different build/);
    const saved = await page.evaluate(() => new Promise((resolve) => {
      indexedDB.open("microgpt").onsuccess = (e) => {
        e.target.result.transaction("pieces").objectStore("pieces").count().onsuccess = (c) => resolve(c.target.result);
      };
    }));
    assert.equal(saved, FILES - 1);
  });

  await t.test("a piece of the wrong size is refused", async () => {
    site.fault = (name) => (name === LAYER ? { body: "short" } : null);
    assert.match(await failure(await site.open()), /layer-2\.bin has the wrong size \(5 bytes instead of \d+\)/);
  });
});
