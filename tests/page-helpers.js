// Serves a built page and its model files, with faults on demand, to a real browser.
import { execFileSync } from "node:child_process";
import { readFileSync, existsSync, mkdirSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(import.meta.url)("playwright");
const root = fileURLToPath(new URL("../", import.meta.url));

// `models` is one id or several.
export async function setUp(t, models, launchArgs = []) {
  models = [models].flat();
  const out = `${root}models/test-pages/${models[0]}-${process.pid}.html`;
  mkdirSync(`${root}models/test-pages`, { recursive: true });
  execFileSync("python3", ["build.py", "--models", ...models, "--out", out], { cwd: root });
  const site = {
    html: readFileSync(out, "utf8"),
    wrap: (html) => html, // the page around the fragment
    headers: {}, // extra headers for the page
    fault: () => null, // (name, attempt) => {status, headers, body, delay}
    requests: [], urls: [], most: 0,
  };
  let active = 0;
  const server = createServer(async (req, res) => {
    const name = decodeURIComponent(new URL(req.url, "http://x").pathname.slice(1));
    if (name === "" || name === "frame") {
      res.writeHead(200, { "content-type": "text/html", ...(name ? {} : site.headers) });
      res.end(name ? `<iframe sandbox="allow-scripts" src="/" style="width:800px;height:800px"></iframe>` : site.wrap(site.html));
      return;
    }
    if (!models.some((m) => name.startsWith(m))) return res.writeHead(404).end();
    site.requests.push(name);
    site.urls.push(req.url);
    site.most = Math.max(site.most, ++active);
    const file = `${root}dist/models/${name}`;
    const reply = {
      status: existsSync(file) ? 200 : 404, headers: {}, body: existsSync(file) ? readFileSync(file) : "", delay: 5,
      ...site.fault(name, site.requests.filter((n) => n === name).length),
    };
    await new Promise((r) => setTimeout(r, reply.delay));
    active--;
    res.writeHead(reply.status, { "content-type": "application/octet-stream", ...reply.headers });
    res.end(reply.body);
  });
  await new Promise((r) => server.listen(0, r));
  site.port = server.address().port;
  site.url = `http://localhost:${site.port}/`;
  const browser = await chromium.launch({ args: launchArgs });
  site.browser = browser;
  t.after(async () => { await browser.close(); server.closeAllConnections(); server.close(); });
  site.open = async (options = {}, path = "", context = null) => {
    const page = await (context || (await browser.newContext(options))).newPage();
    page.errors = [];
    page.on("pageerror", (e) => page.errors.push(String(e)));
    await page.goto((options.origin || site.url) + path);
    return page;
  };
  return site;
}

export const part = (page, name) => page.locator(`[data-mg="${name}"]`);
export const ready = (page) => part(page, "main").waitFor();
export async function failure(page) {
  await part(page, "alert").waitFor();
  return part(page, "alertText").textContent();
}
export async function say(page, text) {
  await part(page, "input").fill(text);
  await part(page, "input").press("Enter");
}
// Wait until the model has finished its turn, then return the story so far.
export async function turnDone(page) {
  await page.waitForFunction(() => document.querySelector('[data-mg="live"]').textContent &&
    document.querySelector('[data-mg="go"]').textContent !== "Stop", null, { timeout: 90000 });
  return part(page, "story").innerText();
}
