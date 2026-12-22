# Model licences and attribution

Converted models are in `dist/models/`. Full licence texts are in `licences/`.

| Model | Author | Licence | Source |
| --- | --- | --- | --- |
| TinyStories 260K (`stories260k`) | Andrej Karpathy | MIT | https://huggingface.co/karpathy/tinyllamas |
| TinyStories 15M (`stories15m`) | Andrej Karpathy | MIT | https://huggingface.co/karpathy/tinyllamas |
| SmolLM2 135M Instruct (`smollm2-135m`) | Hugging Face TB | Apache-2.0 | https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct |
| Qwen2.5 0.5B Instruct (`qwen2.5-0.5b`) | Copyright 2024 Alibaba Cloud | Apache-2.0 | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct |
| GPT-2 small (`gpt2`) | OpenAI | Modified MIT | https://huggingface.co/openai-community/gpt2 |

Changes made to all of them: weight matrices are quantised to int8, tensors are regrouped by layer and
split into files of at most 5,000,000 bytes, and the SmolLM2, GPT-2 and Qwen tokenizers are repacked. For
GPT-2, the embedding columns are also rescaled.

The stories tokenizer and the test reference `run.c` come from
[llama2.c](https://github.com/karpathy/llama2.c) (MIT, Andrej Karpathy).
