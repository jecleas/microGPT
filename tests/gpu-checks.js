// Compares the GPU engine with the CPU engine. Each model gets its own test file so they
// run in parallel. Test machines have no graphics card, so Chromium imitates one: the
// answers are real, the speed is not.
import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { argmax } from "../src/sampler.js";
import { loadModel, loadReference } from "./helpers.js";

export const SOFTWARE_GPU = ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"];
const root = fileURLToPath(new URL("../", import.meta.url));

export async function openGpuPage(t) {
  const { chromium } = createRequire(import.meta.url)("playwright");
  const server = createServer((req, res) => {
    const file = root + req.url.slice(1);
    if (req.url === "/" || !existsSync(file)) return res.writeHead(req.url === "/" ? 200 : 404, { "content-type": "text/html" }).end();
    res.writeHead(200, { "content-type": file.endsWith(".js") ? "text/javascript" : "application/octet-stream" });
    res.end(readFileSync(file));
  });
  await new Promise((r) => server.listen(0, r));
  const browser = await chromium.launch({ args: SOFTWARE_GPU });
  t.after(async () => { await browser.close(); server.closeAllConnections(); server.close(); });
  const page = await browser.newPage();
  await page.goto(`http://localhost:${server.address().port}/`);
  return page;
}

// Runs in the page: the GPU's top token and highest logit at each position.
async function runOnGpu({ id, tokens, bindingLimit }) {
  const { openGpu } = await import("/src/llama-gpu.js");
  const { argmax } = await import("/src/sampler.js");
  const get = (name) => fetch(`/dist/models/${name}`);
  const manifest = await (await get(`${id}-manifest.json`)).json();
  let lost = false;
  const gpu = await openGpu(manifest, 1024, { software: true, onLost: () => { lost = true; } });
  if (!gpu) throw new Error("no GPU engine");
  if (bindingLimit) gpu.device = new Proxy(gpu.device, {
    get: (d, key) => (key === "limits" ? { maxStorageBufferBindingSize: bindingLimit } : typeof d[key] === "function" ? d[key].bind(d) : d[key]),
  });
  for (const file of [...gpu.missing]) gpu.place(file, await (await get(file)).arrayBuffer());
  await gpu.finish();
  const tops = [];
  const start = performance.now();
  for (let pos = 0; pos < tokens.length; pos++) {
    const logits = await gpu.forward(tokens[pos], pos);
    const top = argmax(logits);
    tops.push([top, logits[top]]);
  }
  const speed = tokens.length / ((performance.now() - start) / 1000);
  gpu.close();
  return { tops, speed, lost };
}

export function checkGpu(id, steps, options = {}) {
  test(`${id}: the GPU agrees with the CPU on the top token`, async (t) => {
    const page = await openGpuPage(t);
    const { manifest, model } = loadModel("dist/models", id);
    for (const name of ["greedy", "sampled"]) {
      const tokens = [...loadReference(id, name, manifest.config.vocab_size).tokens.slice(0, steps)];
      const { tops, speed, lost } = await page.evaluate(runOnGpu, { id, tokens, ...options });
      let same = 0, worst = 0;
      tokens.forEach((token, pos) => {
        const logits = model.forward(token, pos);
        const [top, value] = tops[pos];
        same += argmax(logits) === top;
        worst = Math.max(worst, Math.abs(logits[top] - value));
      });
      t.diagnostic(`${name}: ${same}/${steps} = ${(same / steps * 100).toFixed(1)}%, top logit off by at most ` +
        `${worst.toExponential(2)}, ${speed.toFixed(1)} tokens/s on an imitated GPU`);
      assert.ok(same >= steps * 0.95, `${same}/${steps}`);
      assert.equal(lost, false);
    }
  });
}
