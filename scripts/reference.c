// Test harness around the original llama2.c run.c.
//   reference tokens MODEL TOKENIZER          NUL-separated strings on stdin -> one line of ids each
//   reference logits MODEL TOKENIZER N TEMP OUT
//     Generates N tokens from "Once upon a time" (TEMP 0 = greedy), feeding them back in.
//     Writes N int32 input tokens, then N * vocab float32 logits.
#define TESTING
#include "run.c"

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    Transformer t;
    build_transformer(&t, argv[2]);
    int vocab = t.config.vocab_size;
    Tokenizer tok;
    build_tokenizer(&tok, argv[3], vocab);
    static char text[65536];
    static int ids[65536 + 3];
    int n = 0;
    if (!strcmp(argv[1], "tokens")) {
        int len = 0, c;
        while ((c = getchar()) != EOF) {
            text[len++] = (char)c;
            if (c) continue;
            encode(&tok, text, 1, 0, ids, &n);
            for (int i = 0; i < n; i++) printf(i ? " %d" : "%d", ids[i]);
            printf("\n");
            len = 0;
        }
        return 0;
    }
    if (argc < 7) return 2;
    int steps = atoi(argv[4]);
    if (steps > t.config.seq_len) return 3;
    encode(&tok, "Once upon a time", 1, 0, ids, &n);
    Sampler sampler;
    build_sampler(&sampler, vocab, atof(argv[5]), 0.9f, 1234);
    float *all = malloc((size_t)steps * vocab * sizeof(float));
    for (int pos = 0; pos < steps; pos++) {
        float *logits = forward(&t, ids[pos], pos);
        memcpy(all + (size_t)pos * vocab, logits, vocab * sizeof(float));
        if (pos + 1 >= n) ids[pos + 1] = sample(&sampler, logits); // changes logits in place
    }
    FILE *f = fopen(argv[6], "wb");
    fwrite(ids, sizeof(int), steps, f);
    fwrite(all, sizeof(float), (size_t)steps * vocab, f);
    return fclose(f);
}
