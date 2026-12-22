# Model licences and attribution

Raw model checkpoints in `models/` are gitignored; converted chunks (<= 5 MB each) live in `dist/models/`.

| Model | Author | Licence | Source |
| --- | --- | --- | --- |
| TinyStories 260K (`stories260k`) | Andrej Karpathy | MIT | https://huggingface.co/karpathy/tinyllamas |
| TinyStories 15M (`stories15m`) | Andrej Karpathy | MIT | https://huggingface.co/karpathy/tinyllamas |
| SmolLM2 135M Instruct (`smollm2-135m`) | HuggingFaceTB | Apache-2.0 | https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct |
| Qwen2.5 0.5B Instruct (`qwen2.5-0.5b`) | Qwen / Alibaba Cloud | Apache-2.0 | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct |

Changes made: weight matrices are quantised (int8 for TinyStories, group-32 int4 for SmolLM2 and Qwen2.5) and split into files of at most 5,000,000 bytes.

The stories tokenizer comes from [llama2.c](https://github.com/karpathy/llama2.c) (MIT, Andrej
Karpathy). Its `run.c` is downloaded as the test reference and is not shipped.
