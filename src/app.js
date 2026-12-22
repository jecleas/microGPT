// The page: loads one model at a time, and takes turns with it.
import { PieceCache } from "./cache.js";
import { loadPiece, loadPieces } from "./loader.js";
import { startEngine } from "./engine-client.js";
import { createModes } from "./modes.js";
import { engineModule } from "./engine-module.js"; // made by build.py

const ASK_ABOVE = 50e6; // bytes; bigger models ask before downloading
const SLIDERS = { temperature: "temperature", topP: "topP", penalty: "repetitionPenalty" };

function megabytes(n) {
  return (n / 1e6).toFixed(1);
}

export function startApp(root, catalogue, settings) {
  const parts = {};
  for (const el of root.querySelectorAll("[data-mg]")) parts[el.dataset.mg] = el;
  const modes = createModes(engineModule());
  const wanted = settings.models || [];
  const offered = wanted.map((id) => catalogue.find((m) => m.id === id)).filter(Boolean);
  const models = offered.length ? offered : catalogue;
  const cache = new PieceCache((why) => {
    parts.notice.textContent = why === "full"
      ? "Your browser's storage is full, so models will be downloaded again next time."
      : "Your browser doesn't let this page save files, so models will be downloaded again next time.";
    parts.notice.hidden = false;
  });

  // One conversation per model, kept while the page is open.
  // turns: {role: "user" | "model", text, tokens?}; those before `start` no longer fit.
  const sessions = new Map(models.map((m) => [m.id, {
    turns: [], start: 0, state: "", forgot: false, draft: "", seed: "", system: settings.systemPrompt ? settings.systemPrompt.replaceAll("{model}", m.name) : m.system, options: { ...modes[m.mode].options },
  }]));

  let info, mode, session; // the current model
  let engine = null;
  let manifest = null;
  let loading = null; // AbortController of the load in progress
  let placed = new Set();
  let live = null; // {el, tokens} while the model is writing
  let context = 0;
  let backend = settings.backend;

  // ---- Choosing a model ----

  function select(next) {
    if (info) {
      session.draft = parts.input.value;
      session.seed = parts.seed.value;
      session.system = parts.system.value;
    }
    unload();
    info = next;
    mode = modes[info.mode];
    session = sessions.get(info.id);
    parts.model.value = info.id;
    parts.title.textContent = mode.title;
    parts.restart.textContent = mode.restart;
    parts.story.setAttribute("aria-label", mode.region);
    parts.story.className = `mg-story mg-${info.mode}`;
    parts.input.maxLength = mode.maxLength;
    parts.input.value = session.draft;
    parts.seed.value = session.seed;
    parts.system.value = session.system;
    parts.systemBox.hidden = info.mode !== "chatml";
    parts.params.textContent = `${(info.parameters / 1e6).toFixed(1)}M parameters`;
    parts.speed.textContent = "Not started";
    parts.live.textContent = "";
    for (const [part, option] of Object.entries(SLIDERS)) {
      parts[part].value = session.options[option];
      showSlider(part);
    }
    drawSession();
    load();
  }

  // Stop everything and let go of the model. Closing the worker frees its memory.
  function unload() {
    if (loading) loading.abort();
    if (engine) engine.close();
    if (live) finishTurn({ reason: "stopped" });
    engine = manifest = loading = null;
    placed = new Set();
  }

  async function isSaved(model) {
    const saved = new Set(await cache.saved(model.id));
    if (!saved.has(model.manifest.sha256)) return false;
    const files = JSON.parse(new TextDecoder().decode(await cache.get(model.manifest.sha256))).files;
    return files.every((f) => saved.has(f.sha256));
  }

  // Ask before downloading `next`. Meanwhile the page already looks like that model's,
  // with the current one hidden but still loaded in case the answer is no.
  function ask(next) {
    parts.askText.textContent = `${next.name} is a ${Math.round(next.bytes / 1e6)} MB download. ` +
      (cache.db ? "Your browser keeps it, so you only need to do this once." : "Your browser can't keep it, so this happens on every visit.");
    parts.title.textContent = modes[next.mode].title;
    parts.ask.hidden = false;
    root.classList.add("mg-asking");
  }

  function stopAsking() {
    parts.title.textContent = mode.title;
    parts.ask.hidden = true;
    root.classList.remove("mg-asking");
  }

  async function chooseModel() {
    const next = models.find((m) => m.id === parts.model.value);
    if (next === info) return stopAsking();
    const go = next.bytes <= ASK_ABOVE || (await isSaved(next));
    if (parts.model.value !== next.id) return; // changed again meanwhile
    if (!go) return ask(next);
    stopAsking();
    select(next);
  }

  // ---- Loading ----

  const pieces = new Map(); // file name -> {el, fill, bytes}

  function drawPieces() {
    pieces.clear();
    parts.pieces.textContent = "";
    parts.pieces.classList.toggle("mg-many", manifest.files.length > 24); // keep the progress bar in view
    const groups = [["Vocabulary", ["embed", "output"]], ["Tokenizer", ["tokenizer"]], ["Layers", ["layer"]]];
    for (const [title, kinds] of groups) {
      const group = document.createElement("div");
      group.className = "mg-group";
      const row = document.createElement("div");
      for (const file of manifest.files.filter((f) => kinds.includes(f.kind))) {
        const el = document.createElement("span");
        el.className = "mg-piece";
        const fill = document.createElement("i");
        el.append(fill);
        row.append(el);
        pieces.set(file.name, { el, fill, bytes: 0 });
      }
      group.append(Object.assign(document.createElement("b"), { textContent: title }), row);
      parts.pieces.append(group);
    }
  }

  function showProgress(file, bytes) {
    const w = pieces.get(file.name);
    w.bytes = bytes;
    w.fill.style.transform = `scaleY(${bytes / file.size})`;
    let sum = 0;
    for (const { bytes: n } of pieces.values()) sum += n;
    showTotal(sum);
  }

  function showTotal(sum) {
    const share = sum / info.bytes;
    parts.bar.firstElementChild.style.transform = `scaleX(${share})`;
    parts.bar.setAttribute("aria-valuenow", Math.round(share * 100));
    parts.bytes.textContent = `${megabytes(sum)} of ${megabytes(info.bytes)} MB`;
  }

  function showError(message) {
    parts.alertText.textContent = message;
    parts.alert.hidden = false;
  }

  async function load() {
    const { signal } = (loading = new AbortController());
    const model = info;
    parts.alert.hidden = true;
    parts.main.hidden = parts.info.hidden = true;
    parts.loading.hidden = false;
    parts.loadingTitle.textContent = `Putting ${model.name} together, one piece at a time`;
    if (!manifest) {
      parts.pieces.textContent = "";
      showTotal(0);
    }
    try {
      if (!cache.db && !cache.failed) await cache.open();
      const options = { model: model.id, settings, cache, signal };
      if (!manifest) {
        const buffer = await loadPiece(model.manifest, options);
        if (signal.aborted) return;
        manifest = JSON.parse(new TextDecoder().decode(buffer));
        drawPieces();
      }
      if (!engine) {
        const started = await startEngine(engineModule, onMessage);
        if (signal.aborted) return started.close();
        engine = started;
        engine.post({ type: "load", manifest, maxContext: settings.maxContext, backend, systemPrompt: session.system });
      }
      const { files } = manifest;
      await loadPieces(files.filter((f) => !placed.has(f.name)), options, (file, bytes) => {
        if (!signal.aborted) showProgress(file, bytes);
      }, (file, buffer) => {
        if (!signal.aborted) engine.post({ type: "file", file: file.name, buffer }, [buffer]);
      });
      if (!signal.aborted) await cache.prune(model.id, new Set([model.manifest, ...files].map((f) => f.sha256)));
    } catch (error) {
      if (signal.aborted) return;
      parts.loadingTitle.textContent = "The model isn't complete yet";
      showError(error.message);
    }
  }

  // ---- Messages from the engine ----

  function onMessage(message) {
    if (!root.isConnected) return unload(); // the wiki moved on without a full reload
    if (message.type === "placed") {
      placed.add(message.file);
      pieces.get(message.file).el.classList.add("mg-lit");
    } else if (message.type === "ready") {
      context = message.context;
      parts.loading.hidden = true;
      parts.main.hidden = parts.info.hidden = false;
      parts.backend.textContent = message.gpu ? "GPU" : engine.threaded ? "CPU (background)" : "CPU (this page)";
      showContext(0);
      refresh();
      parts.story.scrollTop = parts.story.scrollHeight;
    } else if (message.type === "reading") {
      parts.hint.textContent = `Reading\u2026 ${Math.round(message.share * 100)}%`;
    } else if (message.type === "token") {
      if (!live.tokens.length) refresh(); // "Reading" becomes "Writing"
      live.tokens.push(message.token);
      live.text += message.text;
      scrollAfter(() => { live.el.textContent = shown(live.text); });
      showSpeed(message.rate);
      showContext(message.used);
    } else if (message.type === "done") {
      showSpeed(message.rate);
      showContext(message.used);
      session.start += message.droppedTurns;
      session.forgot = session.forgot || message.forgot || message.droppedTurns > 0;
      finishTurn(message);
    } else if (message.type === "toolong") {
      const { text } = session.turns.pop();
      live = null;
      drawSession();
      parts.input.value = text.trim();
      refresh();
      parts.hint.textContent = "That is too long for the model to read. Make it shorter.";
    } else if (message.type === "gpufailed") {
      backend = "cpu";
      unload();
      parts.notice.textContent = "Your graphics card stopped working with this page, so models now run on the CPU, which is slower.";
      parts.notice.hidden = false;
      load();
    } else if (message.type === "error") {
      unload();
      showError(`The model hit a problem: ${message.message}`);
    }
  }

  function showContext(used) {
    parts.context.textContent = `${used} of ${context} tokens`;
  }

  function showSpeed(rate) {
    if (rate) parts.speed.textContent = `${rate.toFixed(1)} tokens/s`;
  }

  // ---- The conversation ----

  // Models start most replies with a space or a line break. Only running text needs it.
  function shown(text) {
    return text.trim();
  }

  // Keep the newest text in view, unless the reader has scrolled up.
  function scrollAfter(change) {
    const box = parts.story;
    const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    change();
    if (atEnd) box.scrollTop = box.scrollHeight;
  }

  function addParagraph(className, text) {
    const p = document.createElement("p");
    p.className = className;
    if (className === "mg-you") {
      p.append(Object.assign(document.createElement("span"), { className: "mg-sr", textContent: "You: " }));
    }
    p.append(text);
    parts.story.append(p);
    return p;
  }

  function drawSession() {
    parts.story.textContent = "";
    for (const { role, text } of session.turns) {
      if (role === "user") addParagraph("mg-you", text);
      else addParagraph("mg-model", shown(text));
    }
    if (session.state === "ended" && mode.endMark) addParagraph("mg-end", mode.endMark);
    parts.story.scrollTop = parts.story.scrollHeight;
  }

  function takeTurn() {
    const text = parts.input.value.trim();
    const { turns, options } = session;
    if (!text && !(turns.length && mode.buttons.empty)) {
      parts.hint.textContent = mode.hints.missing;
      parts.input.focus();
      return;
    }
    if (text) turns.push({ role: "user", text: mode.prepare(text, turns.length > 0) });
    session.state = "";
    drawSession();
    parts.story.hidden = false;
    live = { el: addParagraph("mg-model", ""), tokens: [], text: "" };
    parts.story.scrollTop = parts.story.scrollHeight;
    parts.input.value = "";
    refresh();
    engine.post({
      type: "generate",
      turns: turns.slice(session.start),
      options: {
        ...options,
        seed: parts.seed.value === "" ? null : Number(parts.seed.value),
        systemPrompt: parts.system.value,
      },
    });
  }

  function finishTurn({ reason }) {
    const { text, tokens, el } = live;
    live = null;
    session.state = reason === "end" ? "ended" : reason === "length" ? "cut" : "";
    if (text.trim()) {
      session.turns.push({ role: "model", text, tokens });
      parts.live.textContent = text;
    } else {
      el.remove();
    }
    if (session.state === "ended" && mode.endMark) scrollAfter(() => addParagraph("mg-end", mode.endMark));
    if (restarting) restart();
    else refresh();
  }

  let restarting = false;
  function restart() {
    restarting = Boolean(live);
    if (live) {
      engine.post({ type: "stop" }); // finishTurn calls back
      return;
    }
    Object.assign(session, { turns: [], start: 0, state: "", forgot: false });
    parts.live.textContent = "";
    drawSession();
    showContext(0);
    refresh();
    parts.input.focus();
  }

  // Set every label from the current state.
  function refresh() {
    const { buttons, hints, labels } = mode;
    const started = session.turns.length > 0;
    const typed = parts.input.value.trim() !== "";
    parts.story.hidden = parts.restart.hidden = !started;
    parts.forgot.hidden = !session.forgot;
    parts.label.textContent = labels[started ? 1 : 0];
    parts.input.placeholder = started ? mode.placeholder : "";
    parts.go.textContent = live ? "Stop" : !started ? buttons.first : typed ? buttons.next : buttons.empty || buttons.next;
    parts.hint.textContent = live ? "Writing\u2026" : hints[session.state] || (started ? hints.next : hints.first);
  }

  function showSlider(part) {
    parts[part + "Out"].textContent = Number(parts[part].value).toFixed(2);
  }

  // ---- Controls ----

  parts.form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (live) engine.post({ type: "stop" });
    else takeTurn();
  });
  parts.input.addEventListener("input", () => { if (!live) refresh(); });
  parts.main.addEventListener("keydown", (event) => event.stopPropagation()); // Confluence has single-key shortcuts
  parts.input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (!live) takeTurn();
  });
  parts.restart.addEventListener("click", restart);
  parts.retry.addEventListener("click", load);
  parts.privacyOpen.addEventListener("click", () => parts.privacy.showModal());
  parts.privacy.addEventListener("click", (event) => { // a click outside the text lands on the dialog itself
    if (event.target === parts.privacy) parts.privacy.close();
  });
  parts.clearCache.addEventListener("click", async () => {
    await cache.clear();
    parts.clearCache.textContent = "Saved files deleted";
  });
  for (const [part, option] of Object.entries(SLIDERS)) {
    parts[part].addEventListener("input", () => {
      session.options[option] = Number(parts[part].value);
      showSlider(part);
    });
  }
  for (const m of models) parts.model.append(new Option(`${m.name} (${Math.round(m.bytes / 1e6)} MB)`, m.id));
  parts.pick.hidden = false;
  parts.model.addEventListener("change", chooseModel);
  parts.askYes.addEventListener("click", () => {
    stopAsking();
    parts.model.focus();
    select(models.find((m) => m.id === parts.model.value));
  });
  parts.askNo.addEventListener("click", () => {
    stopAsking();
    parts.model.value = info.id;
    parts.model.focus();
  });

  select(models.find((m) => m.id === settings.defaultModel) || models[0]);
}

// Opened on its own rather than inside a wiki page: phones need a viewport setting.
function setUpStandalonePage(root) {
  if (root.parentElement !== document.body || document.querySelector("meta[name=viewport]")) return;
  document.head.append(Object.assign(document.createElement("meta"), {
    name: "viewport", content: "width=device-width, initial-scale=1",
  }));
  if (!document.title) document.title = "microGPT by Jeremy Wong";
}

export function boot(catalogue) {
  const root = document.getElementById("microgpt");
  if (!root || root.dataset.started) return;
  root.dataset.started = "yes";
  setUpStandalonePage(root);
  startApp(root, catalogue, window.microgptSettings || {});
}
