// ChatML prompt builder for instruction-tuned chat models (SmolLM2, Qwen2.5).

const CHAT_MAX_NEW = 512;

export const chatFormat = {
  maxNew: CHAT_MAX_NEW,

  // turns: [{role: "user" | "assistant" | "model", text}].
  // Keeps the system message and the newest turns that fit in context.
  buildPrompt(tokenizer, turns, context, systemPrompt) {
    const { im_start, im_end, eos, stop_ids, system_prompt } = this.ids;
    const nl = tokenizer.encode("\n", false);
    const pack = (role, content) => [
      im_start,
      ...tokenizer.encode(`${role}\n${content}`, false),
      im_end,
      ...nl,
    ];

    const sysText = (systemPrompt !== undefined && systemPrompt !== null ? systemPrompt : system_prompt) || "";
    const sys = sysText.trim() ? pack("system", sysText.trim()) : [];
    const genPrefix = [im_start, ...tokenizer.encode("assistant\n", false)];
    const reserve = Math.min(256, Math.floor(context / 4));
    const room = Math.max(32, context - reserve - sys.length - genPrefix.length);

    const blocks = turns.map((turn) => {
      const role = turn.role === "user" ? "user" : "assistant";
      return pack(role, turn.text);
    });

    let kept = [];
    let used = 0;
    let dropped = 0;
    for (let i = blocks.length - 1; i >= 0; i--) {
      const b = blocks[i];
      if (used + b.length <= room) {
        kept.unshift(b);
        used += b.length;
      } else if (!kept.length) {
        // Latest message alone is longer than the window: keep its tail inside ChatML framing.
        const head = [im_start, ...tokenizer.encode("user\n", false)];
        const tail = [im_end, ...nl];
        const inner = Math.max(8, room - head.length - tail.length);
        const body = b.slice(head.length, b.length - tail.length);
        dropped += Math.max(0, body.length - inner);
        kept.unshift([...head, ...body.slice(-inner), ...tail]);
        used += head.length + Math.min(body.length, inner) + tail.length;
        for (let j = 0; j < i; j++) dropped += blocks[j].length;
        break;
      } else {
        for (let j = 0; j <= i; j++) dropped += blocks[j].length;
        break;
      }
    }

    const tokens = [...sys];
    for (const b of kept) for (let i = 0; i < b.length; i++) tokens.push(b[i]);
    for (let i = 0; i < genPrefix.length; i++) tokens.push(genPrefix[i]);

    const stopIds = stop_ids && stop_ids.length ? stop_ids : [im_end, eos].filter((x) => x !== undefined && x !== null);
    return { tokens, dropped, stopIds };
  },

  shouldStop() {
    return false;
  },
};
