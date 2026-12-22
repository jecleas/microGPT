// How the page looks and speaks for each kind of model, keyed by the manifest's
// chat_template. `prepare` turns what the user typed into the text the model sees.

export function createModes({ storyOpening, storyLine }) {
  return {
    story: {
      title: "Story buddy",
      region: "The story so far",
      restart: "New story",
      labels: ["What should the story be about?", "What happens next?"],
      placeholder: "Add a line, or leave this empty and let the model carry on",
      buttons: { first: "Start the story", next: "Add my line", empty: "Keep going" },
      hints: {
        first: "The model turns your idea into an opening line and writes from there. It can't answer questions.",
        next: "You and the model take turns. Press Enter to send.",
        missing: "Type an idea first.",
        ended: "The model thinks the story is finished. You can still add to it, or start a new one.",
      },
      endMark: "The end.",
      foot: "This is a very small model. It only continues stories, and it makes everything up. What you write stays in your browser.",
      maxLength: 300,
      options: { temperature: 0.8, topP: 0.9, repetitionPenalty: 1.1 },
      prepare: (text, started) => (started ? storyLine(text) : storyOpening(text)),
    },
    chatml: {
      title: "Tiny chat",
      region: "The chat so far",
      restart: "New chat",
      labels: ["Your message", "Your message"],
      placeholder: "",
      buttons: { first: "Send", next: "Send" },
      hints: {
        first: "Press Enter to send, or Shift+Enter for a new line.",
        next: "Press Enter to send, or Shift+Enter for a new line.",
        missing: "Type a message first.",
        cut: "That answer reached the length limit, so it may stop short.",
      },
      foot: "This is a very small model. It makes things up and often gets facts wrong, so don't rely on its answers. Chats stay in your browser.",
      maxLength: 2000,
      options: { temperature: 0.2, topP: 0.9, repetitionPenalty: 1.1 },
      prepare: (text) => text,
    },
  };
}
