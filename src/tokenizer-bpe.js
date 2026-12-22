// Byte-level BPE tokenizer for HuggingFace models (SmolLM2, GPT-2, Qwen2.5).
// Reads the compact MBPE binary file built by scripts/convert.py.

const BPE_STRIDE = 262144;

// The originals' \s means Unicode white space, which differs slightly from JavaScript's.
const pattern = (source) => new RegExp(source.replaceAll("[^\\s", "[^\\p{White_Space}")
  .replaceAll("\\s", "\\p{White_Space}").replaceAll("\\S", "\\P{White_Space}"), "gu");
const BPE_DIGITS_RE = /\p{N}|\P{N}+/gu;
const BPE_GPT2_RE = pattern(String.raw`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`);
const BPE_QWEN2_RE = pattern(String.raw`(?:'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)`);

export class BpeTokenizer {
  constructor(buffer, meta = {}) {
    const view = new DataView(buffer);
    const bytes = new Uint8Array(buffer);
    if (bytes[0] !== 0x4d || bytes[1] !== 0x42 || bytes[2] !== 0x50 || bytes[3] !== 0x45) {
      throw new Error("Bad BPE tokenizer header");
    }
    const vocabCount = view.getUint32(4, true);
    const mergeCount = view.getUint32(8, true);
    const specialCount = view.getUint32(12, true);
    let at = 16;

    this.vocab = new Array(vocabCount);
    for (let id = 0; id < vocabCount; id++) {
      const len = view.getUint16(at, true);
      at += 2;
      this.vocab[id] = bytes.slice(at, at + len);
      at += len;
    }

    this.merges = new Map();
    for (let rank = 0; rank < mergeCount; rank++) {
      const a = view.getUint32(at, true);
      const b = view.getUint32(at + 4, true);
      const out = view.getUint32(at + 8, true);
      at += 12;
      this.merges.set(a * BPE_STRIDE + b, rank * BPE_STRIDE + out);
    }

    const utf8Dec = new TextDecoder();
    this.specials = [];
    const specialIds = new Set();
    for (let i = 0; i < specialCount; i++) {
      const id = view.getUint32(at, true);
      const len = view.getUint16(at + 4, true);
      const special = bytes[at + 6] === 1;
      at += 7;
      const text = utf8Dec.decode(bytes.subarray(at, at + len));
      at += len;
      this.specials.push({ id, text, special });
      specialIds.add(id);
    }
    if (at !== buffer.byteLength) throw new Error("Tokenizer file has unexpected trailing bytes");

    this.byteId = new Int32Array(256).fill(-1);
    for (let id = 0; id < vocabCount; id++) {
      if (!specialIds.has(id) && this.vocab[id].length === 1 && this.byteId[this.vocab[id][0]] < 0) {
        this.byteId[this.vocab[id][0]] = id;
      }
    }
    this.normalizer = meta.normalizer || null;
    this.preTokenizer = meta.pre_tokenizer || "qwen2";
    this.utf8 = new TextEncoder();
  }

  preTokenize(text) {
    if (this.normalizer === "nfc") text = text.normalize("NFC");
    if (this.preTokenizer === "gpt2_digits") {
      const out = [];
      for (const piece of text.match(BPE_DIGITS_RE) || []) {
        const sub = piece.match(BPE_GPT2_RE);
        if (sub) for (const s of sub) out.push(s);
      }
      return out;
    }
    return text.match(this.preTokenizer === "gpt2" ? BPE_GPT2_RE : BPE_QWEN2_RE) || [];
  }

  encodeChunk(chunk) {
    const raw = this.utf8.encode(chunk);
    const ids = [];
    for (let i = 0; i < raw.length; i++) {
      const id = this.byteId[raw[i]];
      if (id >= 0) ids.push(id);
    }
    while (ids.length > 1) {
      let bestRank = Infinity;
      let bestOut = -1;
      let bestAt = -1;
      for (let i = 0; i + 1 < ids.length; i++) {
        const entry = this.merges.get(ids[i] * BPE_STRIDE + ids[i + 1]);
        if (entry !== undefined) {
          const rank = Math.floor(entry / BPE_STRIDE);
          if (rank < bestRank) {
            bestRank = rank;
            bestOut = entry % BPE_STRIDE;
            bestAt = i;
          }
        }
      }
      if (bestAt < 0) break;
      const a = ids[bestAt], b = ids[bestAt + 1];
      let w = 0;
      for (let r = 0; r < ids.length; r++) {
        if (r + 1 < ids.length && ids[r] === a && ids[r + 1] === b) {
          ids[w++] = bestOut;
          r++;
        } else {
          ids[w++] = ids[r];
        }
      }
      ids.length = w;
    }
    return ids;
  }

  encodePlain(text) {
    const out = [];
    for (const chunk of this.preTokenize(text)) {
      const ids = this.encodeChunk(chunk);
      for (let i = 0; i < ids.length; i++) out.push(ids[i]);
    }
    return out;
  }

  encode(text, allowSpecial = false) {
    if (!text) return [];
    if (!allowSpecial || !this.specials.length) return this.encodePlain(text);
    const out = [];
    let pos = 0;
    while (pos < text.length) {
      let bestAt = -1;
      let bestSpec = null;
      for (const s of this.specials) {
        const idx = text.indexOf(s.text, pos);
        if (idx >= 0 && (bestAt < 0 || idx < bestAt || (idx === bestAt && s.text.length > bestSpec.text.length))) {
          bestAt = idx;
          bestSpec = s;
        }
      }
      if (bestAt < 0) {
        for (const id of this.encodePlain(text.slice(pos))) out.push(id);
        break;
      }
      if (bestAt > pos) {
        for (const id of this.encodePlain(text.slice(pos, bestAt))) out.push(id);
      }
      out.push(bestSpec.id);
      pos = bestAt + bestSpec.text.length;
    }
    return out;
  }

  tokenBytes(token) {
    return this.vocab[token] || new Uint8Array(0);
  }
}
