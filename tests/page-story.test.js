import test from "node:test";
import assert from "node:assert/strict";
import { part, ready, say, setUp, turnDone } from "./page-helpers.js";

test("the page with stories260K", async (t) => {
  const site = await setUp(t, "stories260k");
  const seeded = async (page) => {
    await page.evaluate(() => { document.querySelector('[data-mg="seed"]').value = "11"; });
  };

  await t.test("a worker and the main thread write the same story", async () => {
    const stories = [];
    for (const csp of [null, "worker-src 'none'"]) {
      site.headers = csp ? { "content-security-policy": csp } : {};
      const page = await site.open();
      await ready(page);
      assert.equal(await part(page, "backend").textContent(), csp ? "CPU (this page)" : "CPU (background)");
      await seeded(page);
      await say(page, "a cat");
      stories.push(await turnDone(page));
      assert.deepEqual(page.errors, []);
    }
    assert.match(stories[0], /Once upon a time, there was a cat\.\s+\w/);
    assert.equal(stories[0], stories[1]);
  });
  site.headers = {};

  await t.test("text is never treated as HTML", async () => {
    const page = await site.open();
    await ready(page);
    await say(page, 'a <img src=x onerror="window.hacked=1"> cat');
    assert.match(await turnDone(page), /<img src=x/);
    assert.equal(await part(page, "story").locator("img").count(), 0);
    assert.equal(await page.evaluate(() => window.hacked), undefined);
  });

  await t.test("empty start, add a line, keep going, new story", async () => {
    const page = await site.open();
    await ready(page);
    await say(page, "");
    assert.match(await part(page, "hint").textContent(), /Type an idea first/);
    await say(page, "two frogs and a boat");
    await turnDone(page);
    await part(page, "input").fill("then it rained");
    assert.equal(await part(page, "go").textContent(), "Add my line");
    await part(page, "go").click();
    assert.match(await turnDone(page), /Then it rained\./);
    assert.equal(await part(page, "go").textContent(), "Keep going");
    await part(page, "newStory").click();
    assert.equal(await part(page, "story").textContent(), "");
    assert.equal(await part(page, "go").textContent(), "Start the story");
  });

  await t.test("the page around it is left alone", async () => {
    site.wrap = (html) => `<p id="out">Text</p><button id="b">B</button>${html}`;
    const style = (page) => page.evaluate(() => ["out", "b"].map((id) => {
      const s = getComputedStyle(document.getElementById(id));
      return Array.from(s, (k) => k + s.getPropertyValue(k)).join();
    }));
    const page = await site.open();
    await ready(page);
    const withApp = await style(page);
    await page.evaluate(() => document.querySelectorAll("style, #microgpt").forEach((e) => e.remove()));
    assert.deepEqual(await style(page), withApp);
    site.wrap = (html) => html;
  });

  await t.test("follows Confluence's own light and dark setting", async () => {
    const surface = async (mode, colorScheme) => {
      site.wrap = (html) => `<script>document.documentElement.dataset.colorMode = "${mode}"</script>${html}`;
      const page = await site.open({ colorScheme });
      return page.evaluate(() => getComputedStyle(document.getElementById("microgpt")).backgroundColor);
    };
    assert.equal(await surface("light", "dark"), "rgb(255, 255, 255)");
    assert.equal(await surface("dark", "light"), "rgb(22, 25, 48)");
    site.wrap = (html) => html;
  });
});
