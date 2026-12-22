// The page: loads the model, then takes turns telling a story.
import { PieceCache } from "./cache.js";
import { loadPiece, loadPieces } from "./loader.js";
import { startEngine } from "./engine-client.js";
import { engineModule } from "./engine-module.js"; // made by build.py

function megabytes(n) {
  return (n / 1e6).toFixed(1);
}

export function startApp(root, catalogue, settings) {
  const parts = {};
  for (const el of root.querySelectorAll("[data-mg]")) parts[el.dataset.mg] = el;
  const { storyOpening, storyLine } = engineModule();
  const info = catalogue[0];
  const cache = new PieceCache((why) => {
    parts.notice.textContent = why === "full"
      ? "Your browser's storage is full, so the model will be downloaded again next time."
      : "Your browser doesn't let this page save files, so the model will be downloaded again next time.";
    parts.notice.hidden = false;
  });

  let engine = null;
  let manifest = null;
  let placed = new Set();
  let turns = []; // {role: "user" | "model", text, tokens?}
  let ended = false;
  let busy = false;
  let live = null; // paragraph the model is writing into
  let context = 0;

  // ---- Loading ----

  const windows = new Map(); // file name -> {el, fill, bytes}

  function drawHouse() {
    windows.clear();
    parts.house.textContent = "";
    const floors = [["Vocabulary", "embed"], ["Tokenizer", "tokenizer"], ["Layers", "layer"]];
    for (const [title, kind] of floors) {
      const floor = document.createElement("div");
      floor.className = "mg-floor";
      floor.append(Object.assign(document.createElement("b"), { textContent: title }));
      for (const file of manifest.files.filter((f) => f.kind === kind)) {
        const el = document.createElement("span");
        el.className = "mg-window";
        const fill = document.createElement("i");
        el.append(fill);
        floor.append(el);
        windows.set(file.name, { el, fill, bytes: 0 });
      }
      parts.house.append(floor);
    }
  }

  function showProgress(file, bytes) {
    const w = windows.get(file.name);
    w.bytes = bytes;
    w.fill.style.transform = `scaleY(${bytes / file.size})`;
    let sum = 0;
    for (const { bytes: n } of windows.values()) sum += n;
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
    parts.alert.hidden = true;
    parts.main.hidden = true;
    parts.loading.hidden = false;
    parts.loadingTitle.textContent = "Putting the model together, one piece at a time";
    try {
      if (!cache.db && !cache.failed) await cache.open();
      const options = { model: info.id, settings, cache };
      if (!manifest) {
        const buffer = await loadPiece(info.manifest, options);
        manifest = JSON.parse(new TextDecoder().decode(buffer));
        drawHouse();
      }
      if (!engine) {
        engine = await startEngine(engineModule, onMessage);
        placed = new Set();
        engine.post({ type: "load", manifest });
      }
      const target = engine; // a crash and retry can replace it while files are arriving
      const missing = manifest.files.filter((f) => !placed.has(f.name));
      await loadPieces(missing, options, showProgress, (file, buffer) => {
        if (engine === target) engine.post({ type: "file", file: file.name, buffer }, [buffer]);
      });
      await cache.prune(info.id, new Set([info.manifest, ...manifest.files].map((f) => f.sha256)));
    } catch (error) {
      parts.loadingTitle.textContent = "The model isn't complete yet";
      showError(error.message);
    }
  }

  // Start over after the engine itself failed. The story so far is kept.
  function crash(message) {
    if (engine) engine.close();
    engine = null;
    manifest = null;
    if (busy) finishTurn({ reason: "stopped", text: live.textContent, tokens: null });
    showError(message);
  }

  // ---- Messages from the engine ----

  function onMessage(message) {
    if (!root.isConnected) { // the page moved on without a full reload
      engine.close();
      return;
    }
    if (message.type === "placed") {
      placed.add(message.file);
      windows.get(message.file).el.classList.add("mg-lit");
    } else if (message.type === "ready") {
      context = message.context;
      parts.loading.hidden = true;
      parts.main.hidden = false;
      parts.backend.textContent = engine.threaded ? "CPU (background)" : "CPU (this page)";
      showContext(0);
      refresh();
    } else if (message.type === "token") {
      if (!live.textContent) message.text = message.text.trimStart();
      scrollAfter(() => live.append(message.text));
      if (message.rate) parts.speed.textContent = `${message.rate.toFixed(1)} tokens/s`;
      showContext(message.used);
    } else if (message.type === "done") {
      if (message.rate) parts.speed.textContent = `${message.rate.toFixed(1)} tokens/s`;
      showContext(message.used);
      parts.forgot.hidden = !message.dropped;
      finishTurn(message);
    } else if (message.type === "error") {
      crash(`The model hit a problem: ${message.message}`);
    }
  }

  function showContext(used) {
    parts.context.textContent = `${used} of ${context} tokens`;
  }

  // ---- The story ----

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

  function takeTurn() {
    const text = parts.input.value.trim();
    if (!turns.length && !text) {
      parts.hint.textContent = "Type an idea first.";
      parts.input.focus();
      return;
    }
    parts.story.hidden = false;
    scrollAfter(() => {
      for (const end of parts.story.querySelectorAll(".mg-end")) end.remove(); // it wasn't the end
      if (text) {
        const line = turns.length ? storyLine(text) : storyOpening(text);
        turns.push({ role: "user", text: line });
        addParagraph("mg-you", line);
      }
      live = addParagraph("mg-model", "");
    });
    parts.story.scrollTop = parts.story.scrollHeight;
    parts.input.value = "";
    busy = true;
    ended = false;
    refresh();
    const seed = parts.seed.value === "" ? null : Number(parts.seed.value);
    engine.post({
      type: "generate",
      turns: turns.map(({ text, tokens }) => ({ text, tokens })),
      options: {
        temperature: Number(parts.temperature.value),
        topP: Number(parts.topP.value),
        repetitionPenalty: Number(parts.penalty.value),
        seed,
      },
    });
  }

  function finishTurn({ reason, text, tokens }) {
    busy = false;
    ended = reason === "end";
    if (text.trim()) {
      turns.push({ role: "model", text, tokens });
      parts.live.textContent = text;
    } else {
      live.remove();
    }
    live = null;
    if (ended) scrollAfter(() => addParagraph("mg-end", "The end."));
    if (resetWhenDone) newStory();
    else refresh();
  }

  let resetWhenDone = false;
  function newStory() {
    if (busy) {
      resetWhenDone = true;
      engine.post({ type: "stop" });
      return;
    }
    resetWhenDone = false;
    turns = [];
    ended = false;
    parts.story.textContent = "";
    parts.live.textContent = "";
    parts.story.hidden = true;
    parts.forgot.hidden = true;
    showContext(0);
    refresh();
    parts.input.focus();
  }

  // Set every label from the current state.
  function refresh() {
    const started = turns.length > 0;
    const typed = parts.input.value.trim() !== "";
    parts.newStory.hidden = !started;
    parts.label.textContent = started ? "What happens next?" : "What should the story be about?";
    parts.input.placeholder = started ? "Add a line, or leave this empty and let the model carry on" : "";
    parts.go.textContent = busy ? "Stop" : !started ? "Start the story" : typed ? "Add my line" : "Keep going";
    parts.hint.textContent = busy ? "Writing\u2026"
      : ended ? "The model thinks the story is finished. You can still add to it, or start a new one."
      : started ? "You and the model take turns. Press Enter to send."
      : "The model turns your idea into an opening line and writes from there. It can't answer questions.";
  }

  // ---- Controls ----

  parts.form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (busy) engine.post({ type: "stop" });
    else takeTurn();
  });
  parts.input.addEventListener("input", refresh);
  parts.input.addEventListener("keydown", (event) => {
    event.stopPropagation(); // Confluence has single-key shortcuts
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (!busy) takeTurn();
  });
  parts.newStory.addEventListener("click", newStory);
  parts.retry.addEventListener("click", load);
  parts.clearCache.addEventListener("click", async () => {
    await cache.clear();
    parts.clearCache.textContent = "Saved files deleted";
  });
  for (const name of ["temperature", "topP", "penalty"]) {
    const show = () => { parts[name + "Out"].textContent = Number(parts[name].value).toFixed(2); };
    parts[name].addEventListener("input", show);
    show();
  }

  parts.modelName.textContent = info.name;
  parts.params.textContent = `${(info.parameters / 1e6).toFixed(1)}M parameters`;
  load();
}

// Opened on its own rather than inside a wiki page: phones need a viewport setting.
function setUpStandalonePage(root) {
  if (root.parentElement !== document.body || document.querySelector("meta[name=viewport]")) return;
  document.head.append(Object.assign(document.createElement("meta"), {
    name: "viewport", content: "width=device-width, initial-scale=1",
  }));
  if (!document.title) document.title = "Story buddy";
}

export function boot(catalogue) {
  const root = document.getElementById("microgpt");
  if (!root || root.dataset.started) return;
  root.dataset.started = "yes";
  setUpStandalonePage(root);
  startApp(root, catalogue, window.microgptSettings || {});
}
