// Downloads model files, checks them, and hands each one over as soon as it is ready.
import { sha256 } from "./sha256.js";

const PARALLEL = 4;
const RETRIES = 3;
const STALL_MS = 30000;

// Where a file lives: its own entry in fileUrls, or baseUrl + name. If baseUrl has a
// query string (such as an access signature), the name goes in front of it.
export function fileUrl(name, settings) {
  const own = settings.fileUrls && settings.fileUrls[name];
  if (own) return own;
  const base = settings.baseUrl || "";
  const q = base.indexOf("?");
  let path = q < 0 ? base : base.slice(0, q);
  if (path && !path.endsWith("/")) path += "/";
  return path + encodeURIComponent(name) + (q < 0 ? "" : base.slice(q));
}

function looksLikeHtml(response, bytes) {
  if (/text\/html/i.test(response.headers.get("content-type") || "")) return true;
  const start = String.fromCharCode(...bytes.subarray(0, 200));
  return /^\s*<(!doctype|html)/i.test(start);
}

async function download(file, url, retrying, onBytes, signal) {
  const abort = new AbortController();
  const cancel = () => abort.abort();
  signal.addEventListener("abort", cancel);
  let timer;
  const alive = () => {
    clearTimeout(timer);
    timer = setTimeout(() => abort.abort(), STALL_MS);
  };
  try {
    alive();
    // The default credentials mode sends the Confluence session to the same site only.
    const response = await fetch(url, { signal: abort.signal, cache: retrying ? "reload" : "default" });
    if (response.status === 404) throw new Error("was not found (404). Check that it is uploaded and that its address is right.");
    if (response.status === 401 || response.status === 403) {
      throw new Error(`was refused (${response.status}). You may need to sign in or ask for permission.`);
    }
    if (!response.ok) throw new Error(`could not be downloaded (the server answered ${response.status}).`);

    // Read straight into a buffer of the expected size.
    const bytes = new Uint8Array(file.size);
    let received = 0;
    const reader = response.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      alive();
      if (received < file.size) bytes.set(value.subarray(0, file.size - received), received);
      received += value.length;
      onBytes(Math.min(received, file.size));
    }
    if (looksLikeHtml(response, bytes)) {
      throw new Error("came back as a web page instead of a model file. It is probably a login or permission page: sign in, then try again.");
    }
    if (received !== file.size) throw new Error(`has the wrong size (${received} bytes instead of ${file.size}).`);
    if ((await sha256(bytes.buffer)) !== file.sha256) {
      throw new Error("is damaged or from a different build (its SHA-256 does not match). Upload it again.");
    }
    return bytes.buffer;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("stopped arriving. The connection may be too slow.");
    if (error instanceof TypeError) {
      throw new Error(location.protocol === "file:"
        ? "can't be read because this page was opened from your disk. Open it from a web address."
        : "could not be reached. You may be offline, its address may be wrong, or its server may not allow this page to read it (CORS).");
    }
    throw error;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", cancel);
  }
}

// Get one file ({name, size, sha256}) from the cache or the network, checked either way.
// Aborting `signal` stops it early with an error.
export async function loadPiece(file, { model, settings, cache, signal, onBytes = () => {}, retryDelay = 500 }) {
  const saved = await cache.get(file.sha256);
  if (saved) {
    if (saved.byteLength === file.size && (await sha256(saved)) === file.sha256) {
      onBytes(file.size);
      return saved;
    }
    await cache.remove(file.sha256);
  }
  for (let attempt = 0; ; attempt++) {
    try {
      const buffer = await download(file, fileUrl(file.name, settings), attempt > 0, onBytes, signal);
      await cache.put(model, file.sha256, buffer);
      return buffer;
    } catch (error) {
      onBytes(0);
      if (attempt >= RETRIES || signal.aborted) {
        error.message = `${file.name} ${error.message}`;
        throw error;
      }
      await new Promise((resolve) => setTimeout(resolve, retryDelay * 2 ** attempt));
    }
  }
}

// Load many files, a few at a time. onPiece takes ownership of each buffer. If some
// fail, the rest still load, then the first error is thrown.
export async function loadPieces(files, options, onProgress, onPiece) {
  const queue = files.slice();
  const errors = [];
  const worker = async () => {
    for (let file; !options.signal.aborted && (file = queue.shift()); ) {
      const onBytes = (n) => onProgress(file, n);
      try {
        onPiece(file, await loadPiece(file, { ...options, onBytes }));
      } catch (error) {
        errors.push(error);
      }
    }
  };
  await Promise.all(Array.from({ length: PARALLEL }, worker));
  if (errors.length) {
    if (errors.length > 1) errors[0].message += ` (${errors.length} files failed.)`;
    throw errors[0];
  }
}
