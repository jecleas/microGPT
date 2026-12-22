// Keeps verified model files in IndexedDB, keyed by SHA-256. Every failure is
// survivable: the cache switches itself off and reports why once.

export class PieceCache {
  // onProblem("blocked" | "full") is called at most once.
  constructor(onProblem) {
    this.onProblem = onProblem;
    this.db = null;
  }

  async open() {
    try {
      this.db = await new Promise((resolve, reject) => {
        const request = indexedDB.open("microgpt", 1);
        const timer = setTimeout(() => reject(new Error("timed out")), 4000);
        request.onupgradeneeded = () => {
          request.result.createObjectStore("pieces", { keyPath: "sha256" }).createIndex("model", "model");
        };
        request.onsuccess = () => { clearTimeout(timer); resolve(request.result); };
        request.onerror = () => { clearTimeout(timer); reject(request.error); };
      });
      this.db.onversionchange = () => this.db.close();
    } catch (error) {
      this.fail(error);
    }
  }

  fail(error) {
    if (this.failed) return;
    this.failed = true;
    this.db = null;
    this.onProblem(error && error.name === "QuotaExceededError" ? "full" : "blocked");
  }

  // Runs one request in its own transaction. Resolves to undefined if storage fails.
  async run(mode, action) {
    if (!this.db) return undefined;
    try {
      return await new Promise((resolve, reject) => {
        const tx = this.db.transaction("pieces", mode);
        const request = action(tx.objectStore("pieces"));
        tx.oncomplete = () => resolve(request.result);
        tx.onabort = tx.onerror = () => reject(tx.error || request.error);
      });
    } catch (error) {
      this.fail(error);
      return undefined;
    }
  }

  async get(sha256) {
    const record = await this.run("readonly", (store) => store.get(sha256));
    return record && record.buffer;
  }

  put(model, sha256, buffer) {
    return this.run("readwrite", (store) => store.put({ sha256, model, buffer }));
  }

  remove(sha256) {
    return this.run("readwrite", (store) => store.delete(sha256));
  }

  clear() {
    return this.run("readwrite", (store) => store.clear());
  }

  // Hashes of the files saved for a model.
  async saved(model) {
    return (await this.run("readonly", (store) => store.index("model").getAllKeys(model))) || [];
  }

  // Drop files left over from an older build of this model.
  async prune(model, keep) {
    for (const key of await this.saved(model)) if (!keep.has(key)) await this.remove(key);
  }
}
