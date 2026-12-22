// Question-and-answer chat, using the <|im_start|> template SmolLM2 was trained with.

// Index of the first turn to keep. When the context is full, turns are dropped down to
// half of it, not just enough to fit, because everything after the cut has to be read
// again. The last turn always stays. size(i) is the prompt's length from turn i on.
export function firstToKeep(turns, size, context, maxNew, canStart = () => true) {
  if (size(0) <= context - maxNew) return 0;
  const last = turns.length - 1;
  const target = Math.min(context / 2, context - maxNew);
  let from = Math.min(1, last);
  while (from < last && (!canStart(turns[from]) || size(from) > target)) from++;
  return from;
}

export const chatFormat = {
  maxNew: 300, // most tokens in one answer
  penalisePrompt: false, // or the end-of-answer token would become less likely

  message(tokenizer, role, content) {
    const { im_start: start, im_end: end } = this.ids;
    const body = Array.isArray(content)
      ? [...tokenizer.encode(role + "\n"), ...content]
      : tokenizer.encode(role + "\n" + content);
    return [start, ...body, end, ...tokenizer.encode("\n")];
  },

  // The part every prompt starts with, so the engine can read it before it is needed.
  opening(tokenizer, system = this.ids.system_prompt) {
    return system.trim() ? this.message(tokenizer, "system", system) : [];
  },

  buildPrompt(tokenizer, turns, context, systemPrompt) {
    const system = this.opening(tokenizer, systemPrompt);
    const messages = turns.map((t) => (t.role === "user"
      ? this.message(tokenizer, "user", t.text)
      : this.message(tokenizer, "assistant", t.tokens || t.text)));
    const answer = [this.ids.im_start, ...tokenizer.encode("assistant\n")];
    const size = (from) => messages.slice(from).reduce((n, m) => n + m.length, system.length + answer.length);
    const from = firstToKeep(turns, size, context, this.maxNew, (turn) => turn.role === "user");
    if (size(from) > context - this.maxNew) return { tooLong: true };
    return {
      tokens: [...system, ...messages.slice(from).flat(), ...answer],
      droppedTurns: from,
      stopIds: [this.ids.im_start, ...this.ids.stop_ids],
    };
  },

  shouldStop: () => false,
};
