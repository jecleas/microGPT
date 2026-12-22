// Free text for GPT-2, which continues whatever it is given, mid-sentence included.
import { firstToKeep } from "./chat.js";
import { atSentenceEnd } from "./story.js";

// A piece the user adds. Only the space that joins it to the text before is supplied.
export function textPiece(text, started) {
  const s = text.replace(/\s+$/, "");
  return started && !/^[\s.,;:!?')\]]/.test(s) ? " " + s : s;
}

export const textFormat = {
  maxNew: 120,
  penalisePrompt: true,

  buildPrompt(tokenizer, turns, context) {
    const { eos } = this.ids; // GPT-2 saw this token between documents
    const pieces = turns.map((t) => t.tokens || tokenizer.encode(t.text));
    const size = (from) => pieces.slice(from).reduce((n, p) => n + p.length, 1);
    const from = firstToKeep(turns, size, context, this.maxNew);
    if (size(from) > context - this.maxNew) return { tooLong: true };
    return { tokens: [eos, ...pieces.slice(from).flat()], droppedTurns: from, stopIds: [eos] };
  },

  shouldStop: (text, next, count) => count >= 60 && atSentenceEnd(text, next),
};
