// The llama2.c tokenizer: each vocabulary entry has a score, and encoding keeps
// merging the adjacent pair whose merged token scores highest. Mirrors run.c.
//
// Vocabulary strings are held as "binary strings", one character per byte, so
// that pieces of multi-byte characters can be compared and joined safely.

export class Llama2cTokenizer {
  constructor(buffer, vocabSize) {
    const view = new DataView(buffer);
    const bytes = new Uint8Array(buffer);
    this.vocab = new Array(vocabSize);
    this.scores = new Float32Array(vocabSize);
    this.ids = new Map();
    let at = 4; // skip max_token_length
    for (let id = 0; id < vocabSize; id++) {
      this.scores[id] = view.getFloat32(at, true);
      const length = view.getInt32(at + 4, true);
      at += 8;
      let piece = "";
      for (let i = 0; i < length; i++) piece += String.fromCharCode(bytes[at + i]);
      at += length;
      this.vocab[id] = piece;
      if (!this.ids.has(piece)) this.ids.set(piece, id);
    }
    if (at !== buffer.byteLength) throw new Error("Tokenizer file does not match the vocabulary size");
  }

  encode(text, addBos = true) {
    const tokens = addBos ? [1] : [];
    if (!text) return tokens;
    tokens.push(this.ids.get(" ")); // sentencepiece's dummy prefix
    const utf8 = new TextEncoder();
    for (const char of text) {
      const bytes = utf8.encode(char);
      const id = this.ids.get(String.fromCharCode(...bytes));
      if (id !== undefined) tokens.push(id);
      else for (const b of bytes) tokens.push(b + 3); // ids 0-2 are <unk>, <s>, </s>
    }
    for (;;) {
      let best = -Infinity, bestId = -1, bestAt = -1;
      for (let i = 0; i + 1 < tokens.length; i++) {
        const id = this.ids.get(this.vocab[tokens[i]] + this.vocab[tokens[i + 1]]);
        if (id !== undefined && this.scores[id] > best) {
          best = this.scores[id];
          bestId = id;
          bestAt = i;
        }
      }
      if (bestAt < 0) return tokens;
      tokens.splice(bestAt, 2, bestId);
    }
  }

  // Bytes for one token. `previous` matters because a space right after BOS is dropped.
  tokenBytes(token, previous) {
    let piece = this.vocab[token];
    if (previous === 1 && piece[0] === " ") piece = piece.slice(1);
    const raw = /^<0x([0-9A-F]{2})>$/.exec(piece);
    if (raw) return Uint8Array.of(parseInt(raw[1], 16));
    return Uint8Array.from(piece, (c) => c.charCodeAt(0));
  }

  // Returns a function that turns tokens into text one at a time, holding back
  // incomplete multi-byte characters.
  streamDecoder(previous = -1) {
    const decoder = new TextDecoder();
    return (token) => {
      const text = decoder.decode(this.tokenBytes(token, previous), { stream: true });
      previous = token;
      return text;
    };
  }
}
