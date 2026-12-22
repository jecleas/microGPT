import test from "node:test";
import assert from "node:assert/strict";
import { failure, setUp } from "./page-helpers.js";

const MODEL = "stories260k";

test("files the reader cannot open", async (t) => {
  const site = await setUp(t, MODEL);
  t.beforeEach(() => {
    Object.assign(site, { requests: [], most: 0, headers: {}, fault: () => null, wrap: (h) => h });
  });

  await t.test("a login page is recognised, whatever its content type", async () => {
    for (const type of ["text/html; charset=utf-8", "application/octet-stream"]) {
      site.fault = () => ({ headers: { "content-type": type }, body: "\n<!DOCTYPE html><title>Log in</title>" });
      assert.match(await failure(await site.open()), /probably a login or permission page/);
    }
  });

  await t.test("without permission from the other origin, the message says so", async () => {
    const page = await site.open({}, "frame");
    const alert = page.frameLocator("iframe").locator('[data-mg="alertText"]');
    await alert.filter({ hasText: "CORS" }).waitFor();
  });
});
