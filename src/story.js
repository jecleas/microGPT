// Turn-taking storytelling for models that can only continue text.

const TURN_TOKENS = 100; // most the model writes in one turn
const SOFT_TURN = 45; // from here on, stop at the next sentence end
const MAX_IDEA = 300;

const ENDS_SENTENCE = /[.!?]["']?\s*$/;

function capitalise(s) {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function tidy(text) {
  return text.replace(/\s+/g, " ").trim().slice(0, MAX_IDEA);
}

function endSentence(s) {
  return /[.!?,:;"'\u2026\u201d-]$/.test(s) ? s : s + ".";
}

// "a cat who can fly" -> "Once upon a time, there was a cat who could fly."
export function storyOpening(idea) {
  let s = tidy(idea);
  s = s.replace(/^(please\s+)?((can|could) you\s+)?((tell|write|make|give)\s+(me\s+)?)?(a|an|the)?\s*((\w+\s+)?(story|tale)\s+)(about|of|with)\s+/i, "");
  if (/^(once\b|one (day|night|morning|evening)\b|there (was|were|lived|is|are)\b|long ago\b|in an? )/i.test(s)) {
    return endSentence(capitalise(s));
  }
  const past = { is: "was", are: "were", can: "could", has: "had", have: "had", "can't": "couldn't" };
  s = s.replace(/\b(who|that|which) (is|are|can't|can|has|have)\b/gi, (_, who, verb) => `${who} ${past[verb.toLowerCase()]}`);
  if (/^(a|an|the|my|our|your|his|her|their|one)\s/i.test(s)) {
    return endSentence("Once upon a time, there was " + s.charAt(0).toLowerCase() + s.slice(1));
  }
  if (/^(two|three|four|five|six|seven|eight|nine|ten|some|many|\d+)\s/i.test(s)) {
    return endSentence("Once upon a time, there were " + s.charAt(0).toLowerCase() + s.slice(1));
  }
  // A name or a sentence of its own: "Lily finds a key".
  if (/^[A-Z][a-z]/.test(s) || /^(i|we|he|she|they|it)\s/i.test(s)) {
    return endSentence("Once upon a time, " + s);
  }
  // A bare noun phrase: find its last word to tell "dragon" from "dragons".
  const noun = s.split(/\s+(?:who|that|which|and|with|in|on|at|of|to|from|for|whose|going|looking)\s|,/i)[0];
  if (/[^su]s$/i.test(noun)) return endSentence("Once upon a time, there were " + s);
  return endSentence(`Once upon a time, there was ${/^[aeiou]/i.test(s) ? "an" : "a"} ${s}`);
}

// A line the user adds in the middle of the story.
export function storyLine(text) {
  return endSentence(capitalise(tidy(text)));
}

// True if a sentence has just ended and `next` starts something new, except inside a
// quotation.
export function atSentenceEnd(text, next) {
  return ENDS_SENTENCE.test(text) && /^\s/.test(next) && (text.match(/"/g) || []).length % 2 === 0;
}

export const storyFormat = {
  maxNew: TURN_TOKENS,
  penalisePrompt: true,

  // turns: [{role, text, tokens?}]. Drops the oldest text when it no longer fits,
  // cutting at a sentence end if there is one nearby.
  buildPrompt(tokenizer, turns, context) {
    const { bos, eos } = this.ids;
    const tokens = [];
    for (const turn of turns) tokens.push(...(turn.tokens || tokenizer.encode(turn.text, false)));
    const room = context - 1 - TURN_TOKENS;
    let cut = Math.max(0, tokens.length - room);
    if (cut > 0) {
      const latest = Math.min(cut + 60, tokens.length - 20);
      for (let i = cut; i < latest; i++) {
        if (ENDS_SENTENCE.test(tokenizer.vocab[tokens[i - 1]])) {
          cut = i;
          break;
        }
      }
    }
    return { tokens: [bos, ...tokens.slice(cut)], forgot: cut > 0, stopIds: [bos, eos] };
  },

  // Called before `next` is added. True ends the turn.
  shouldStop: (text, next, count) => count >= SOFT_TURN && atSentenceEnd(text, next),
};
