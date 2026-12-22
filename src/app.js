// The page: loads the selected model, then runs chat or turn-taking storytelling.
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
  const initial = (settings.defaultModel && catalogue.find((m) => m.id === settings.defaultModel)) || catalogue[0];
  let info = initial;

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
  let prefillNote = "";
  let live = null; // element the model is writing into
  let context = 0;
  let loadSeq = 0;

  const isChat = () => ((manifest && manifest.chat_template) || info.chatTemplate) === "chatml";

  // ---- Model switcher ----

  if (catalogue.length > 1) {
    parts.modelSelect.hidden = false;
    for (const entry of catalogue) {
      const mode = entry.chatTemplate === "chatml" ? "Chat" : "Story";
      const opt = document.createElement("option");
      opt.value = entry.id;
      opt.textContent = `${entry.name} (${mode}, ${megabytes(entry.bytes)} MB)`;
      parts.modelSelect.append(opt);
    }
    parts.modelSelect.value = info.id;
    parts.modelSelect.addEventListener("change", () => {
      const next = catalogue.find((m) => m.id === parts.modelSelect.value);
      if (next && next.id !== info.id) switchModel(next);
    });
  }

  function applyModelMeta() {
    const chat = isChat();
    parts.title.textContent = chat ? "microGPT" : "Story buddy";
    parts.modelName.textContent = catalogue.length > 1
      ? `${info.name} - ${chat ? "local chat" : "local storytelling"}`
      : info.name;
    parts.params.textContent = `${(info.parameters / 1e6).toFixed(1)}M parameters`;
    parts.contextLabel.textContent = chat ? "Context" : "Story memory";
    parts.input.maxLength = chat ? 4000 : 300;
    parts.story.classList.toggle("mg-chat", chat);
    parts.systemBox.hidden = !chat;
    parts.foot.textContent = chat
      ? "Runs locally in your browser with no server. Small models can make mistakes. Nothing you write leaves this page."
      : "This is a very small model. It only continues stories, and it makes everything up. What you write stays in your browser.";
    parts.forgot.textContent = chat
      ? "This conversation is longer than the model can remember, so earlier messages were trimmed."
      : "The story is longer than the model can remember, so it has forgotten the beginning.";
  }

  function switchModel(next) {
    loadSeq++;
    if (engine) engine.close();
    engine = null;
    manifest = null;
    placed = new Set();
    busy = false;
    prefillNote = "";
    live = null;
    resetWhenDone = false;
    turns = [];
    ended = false;
    context = 0;
    parts.story.textContent = "";
    parts.live.textContent = "";
    parts.story.hidden = true;
    parts.forgot.hidden = true;
    parts.speed.textContent = "Not started";
    info = next;
    applyModelMeta();
    load();
  }

  // ---- Loading ----

  const windows = new Map(); // file name -> {el, fill, bytes}

  function drawHouse() {
    windows.clear();
    parts.house.textContent = "";
    parts.house.classList.toggle("mg-house-dense", manifest.files.length > 20);
    const floors = [["Vocabulary", "embed"], ["Tokenizer", "tokenizer"], ["Layers", "layer"]];
    for (const [title, kind] of floors) {
      const list = manifest.files.filter((f) => f.kind === kind);
      if (!list.length) continue;
      const floor = document.createElement("div");
      floor.className = "mg-floor";
      floor.append(Object.assign(document.createElement("b"), { textContent: title }));
      for (const file of list) {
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
    if (!w) return;
    w.bytes = bytes;
    w.fill.style.transform = `scaleY(${bytes / file.size})`;
    let sum = 0;
    for (const { bytes: n } of windows.values()) sum += n;
    const share = Math.min(1, sum / info.bytes);
    parts.bar.firstElementChild.style.transform = `scaleX(${share})`;
    parts.bar.setAttribute("aria-valuenow", Math.round(share * 100));
    parts.bytes.textContent = `${megabytes(sum)} of ${megabytes(info.bytes)} MB`;
  }

  function showError(message) {
    parts.alertText.textContent = message;
    parts.alert.hidden = false;
  }

  async function load() {
    const mine = ++loadSeq;
    parts.alert.hidden = true;
    parts.main.hidden = true;
    parts.loading.hidden = false;
    parts.bar.firstElementChild.style.transform = "scaleX(0)";
    parts.bar.setAttribute("aria-valuenow", 0);
    parts.bytes.textContent = `0.0 of ${megabytes(info.bytes)} MB`;
    parts.loadingTitle.textContent = catalogue.length > 1
      ? `Loading ${info.name}, one piece at a time`
      : "Putting the model together, one piece at a time";
    try {
      if (!cache.db && !cache.failed) await cache.open();
      if (mine !== loadSeq) return;
      const options = { model: info.id, settings, cache };
      if (!manifest) {
        const buffer = await loadPiece(info.manifest, options);
        if (mine !== loadSeq) return;
        manifest = JSON.parse(new TextDecoder().decode(buffer));
        applyModelMeta();
        drawHouse();
      }
      if (!engine) {
        let created;
        created = await startEngine(engineModule, (message) => {
          if (engine === created) onMessage(message);
        });
        if (mine !== loadSeq) {
          created.close();
          return;
        }
        engine = created;
        placed = new Set();
        engine.post({ type: "load", manifest });
      }
      const target = engine; // a crash or switch can replace it while files are arriving
      const missing = manifest.files.filter((f) => !placed.has(f.name));
      await loadPieces(missing, options, (file, bytes) => {
        if (mine === loadSeq) showProgress(file, bytes);
      }, (file, buffer) => {
        if (mine === loadSeq && engine === target) engine.post({ type: "file", file: file.name, buffer }, [buffer]);
      });
      if (mine !== loadSeq) return;
      await cache.prune(info.id, new Set([info.manifest, ...manifest.files].map((f) => f.sha256)));
    } catch (error) {
      if (mine !== loadSeq) return;
      parts.loadingTitle.textContent = "The model isn't complete yet";
      showError(error.message);
    }
  }

  // Start over after the engine itself failed. The conversation so far is kept.
  function crash(message) {
    if (engine) engine.close();
    engine = null;
    manifest = null;
    if (busy) finishTurn({ reason: "stopped", text: live ? live.textContent : "", tokens: null });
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
      const w = windows.get(message.file);
      if (w) w.el.classList.add("mg-lit");
    } else if (message.type === "ready") {
      context = message.context;
      if (isChat() && message.systemPrompt) parts.systemPrompt.value = message.systemPrompt;
      parts.loading.hidden = true;
      parts.main.hidden = false;
      parts.backend.textContent = engine.threaded ? "CPU (background)" : "CPU (this page)";
      showContext(0);
      refresh();
    } else if (message.type === "prefill") {
      prefillNote = `Reading prompt (${message.done}/${message.total})\u2026`;
      parts.hint.textContent = prefillNote;
    } else if (message.type === "token") {
      if (prefillNote) {
        prefillNote = "";
        parts.hint.textContent = isChat() ? "Replying\u2026" : "Writing\u2026";
      }
      if (!live.textContent) message.text = message.text.trimStart();
      scrollAfter(() => live.append(message.text));
      if (message.rate) parts.speed.textContent = `${message.rate.toFixed(1)} tokens/s`;
      showContext(message.used);
    } else if (message.type === "done") {
      prefillNote = "";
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

  // ---- Conversation / Story ----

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

  function addChatBubble(role, text) {
    const box = document.createElement("div");
    box.className = `mg-msg ${role === "user" ? "mg-user" : "mg-assistant"}`;
    const who = document.createElement("span");
    who.className = "mg-msg-role";
    who.textContent = role === "user" ? "You" : info.name;
    const p = document.createElement("p");
    p.append(text);
    box.append(who, p);
    parts.story.append(box);
    return p;
  }

  function takeTurn(overrideText = null) {
    const text = (overrideText !== null ? overrideText : parts.input.value).trim();
    const chat = isChat();
    if (chat && !text) {
      parts.hint.textContent = "Type a message first.";
      parts.input.focus();
      return;
    }
    if (!chat && !turns.length && !text) {
      parts.hint.textContent = "Type an idea first.";
      parts.input.focus();
      return;
    }
    parts.story.hidden = false;
    scrollAfter(() => {
      if (chat) {
        turns.push({ role: "user", text });
        addChatBubble("user", text);
        live = addChatBubble("assistant", "");
      } else {
        for (const end of parts.story.querySelectorAll(".mg-end")) end.remove(); // it wasn't the end
        if (text) {
          const line = turns.length ? storyLine(text) : storyOpening(text);
          turns.push({ role: "user", text: line });
          addParagraph("mg-you", line);
        }
        live = addParagraph("mg-model", "");
      }
    });
    parts.story.scrollTop = parts.story.scrollHeight;
    parts.input.value = "";
    busy = true;
    prefillNote = "";
    ended = false;
    refresh();
    const seed = parts.seed.value === "" ? null : Number(parts.seed.value);
    engine.post({
      type: "generate",
      turns: turns.map(({ role, text: body, tokens }) => ({ role, text: body, tokens })),
      options: {
        temperature: Number(parts.temperature.value),
        topP: Number(parts.topP.value),
        repetitionPenalty: Number(parts.penalty.value),
        seed,
        systemPrompt: chat ? parts.systemPrompt.value : undefined,
      },
    });
  }

  function finishTurn({ reason, text, tokens }) {
    busy = false;
    const chat = isChat();
    ended = !chat && reason === "end";
    if (text.trim()) {
      turns.push({ role: "model", text: chat ? text.trim() : text, tokens });
      parts.live.textContent = text;
    } else if (live) {
      (chat ? live.parentElement : live).remove();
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
    const chat = isChat();
    const started = turns.length > 0;
    const typed = parts.input.value.trim() !== "";
    parts.newStory.hidden = !started;
    parts.newStory.textContent = chat ? "New chat" : "New story";
    parts.starters.hidden = !chat || started;
    if (chat) {
      parts.label.textContent = "Message";
      parts.input.placeholder = "Ask anything\u2026";
      parts.go.textContent = busy ? "Stop" : "Send";
      parts.hint.textContent = busy ? (prefillNote || "Replying\u2026")
        : "Press Enter to send, Shift+Enter for a new line.";
      return;
    }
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
  parts.systemPrompt.addEventListener("keydown", (event) => event.stopPropagation());
  parts.starters.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-mg-prompt]");
    if (btn && !busy) takeTurn(btn.dataset.mgPrompt);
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

  applyModelMeta();
  load();
}

// Opened on its own rather than inside a wiki page: phones need a viewport setting.
function setUpStandalonePage(root) {
  if (root.parentElement !== document.body || document.querySelector("meta[name=viewport]")) return;
  document.head.append(Object.assign(document.createElement("meta"), {
    name: "viewport", content: "width=device-width, initial-scale=1",
  }));
  if (!document.title) document.title = "microGPT";
}

export function boot(catalogue) {
  const root = document.getElementById("microgpt");
  if (!root || root.dataset.started) return;
  root.dataset.started = "yes";
  setUpStandalonePage(root);
  startApp(root, catalogue, window.microgptSettings || {});
}
