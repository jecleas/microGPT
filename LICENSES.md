# Model licences and attribution

Model files are not stored in this repository. They are downloaded and converted by the scripts.

| Model | Author | Licence | Source |
| --- | --- | --- | --- |
| TinyStories 260K (`stories260k`) | Andrej Karpathy | MIT | https://huggingface.co/karpathy/tinyllamas |
| TinyStories 15M (`stories15m`) | Andrej Karpathy | MIT | https://huggingface.co/karpathy/tinyllamas |

Changes made: weight matrices are quantised to int8 and split into smaller files.

The stories tokenizer comes from [llama2.c](https://github.com/karpathy/llama2.c) (MIT, Andrej
Karpathy). Its `run.c` is downloaded as the test reference and is not shipped.
