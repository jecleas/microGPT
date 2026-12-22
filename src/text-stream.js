// Turns tokens into text one at a time, holding back incomplete characters.
// `tokenizer` needs tokenBytes(token, previousToken).
export function streamDecoder(tokenizer, previous = -1) {
  const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
  return (token) => {
    const text = decoder.decode(tokenizer.tokenBytes(token, previous), { stream: true });
    previous = token;
    return text;
  };
}
