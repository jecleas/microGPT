import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { fileUrl } from "../src/loader.js";
import { sha256Plain } from "../src/sha256.js";

test("file addresses", () => {
  const at = (settings) => fileUrl("m-0.bin", settings);
  assert.equal(at({}), "m-0.bin");
  assert.equal(at({ baseUrl: "/download/attachments/12" }), "/download/attachments/12/m-0.bin");
  assert.equal(at({ baseUrl: "https://h/c/" }), "https://h/c/m-0.bin");
  assert.equal(at({ baseUrl: "https://h/c?sv=1&sig=a%2Fb" }), "https://h/c/m-0.bin?sv=1&sig=a%2Fb");
  assert.equal(at({ baseUrl: "/x", fileUrls: { "m-0.bin": "/blob/99" } }), "/blob/99");
});

test("the JavaScript SHA-256 matches Node's", () => {
  for (const n of [0, 1, 55, 56, 63, 64, 65, 119, 120, 1000, 1009536]) {
    const bytes = Uint8Array.from({ length: n }, (_, i) => (i * 31 + (i >> 8)) & 255);
    assert.equal(sha256Plain(bytes.buffer), createHash("sha256").update(bytes).digest("hex"), `${n} bytes`);
  }
});
