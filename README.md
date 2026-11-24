*This project has been created as part of the 42 curriculum by dmavrovo.*

# call me maybe

## Description

**call me maybe** turns natural-language requests into structured function
calls, using a small language model (Qwen3-0.6B).

Given a list of available functions and a request such as
*"What is the sum of 2 and 3?"*, the program produces:

```json
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

The model does not answer the question. It only decides **which function
to call** and **with which arguments**.

A 0.6B model asked to "answer in JSON" often writes invalid or incomplete
JSON. This project uses **constrained decoding** instead: at every step
of generation, the program blocks every token that would break the JSON
format or the function's schema. The model can only choose among valid
tokens, so every output is valid **by construction**, whatever the model
"wants" to write.

## Instructions

### Requirements
- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- About 6 GB of free disk space (PyTorch + the model, downloaded on the
  first run)

### Installation
```bash
make install          # = uv sync
```

At 42, the home folder is too small for PyTorch and the model.The
Makefile rules (`make install`, `make run`, ...) automatically use
`/goinfre` when it exists. For direct `uv` commands, set:
```bash
# rm -rf ~/call_me_maybe/.venv               
# uv cache clean                                                  
# df -h ~
export UV_CACHE_DIR=/goinfre/$USER/uv-cache
export UV_PROJECT_ENVIRONMENT=/goinfre/$USER/venvs/call_me_maybe
export HF_HOME=/goinfre/$USER/huggingface
# source ~/.zshrc 
```

### Running
```bash
make run              # = uv run python -m src
```

| Option | Default |
|---|---|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calling_results.json` |

### Other Makefile rules
| Rule | What it does |
|---|---|
| `make debug` | run the program under `pdb` |
| `make lint` | `flake8` + `mypy` with the required flags |
| `make lint-strict` | `flake8` + `mypy --strict` |
| `make clean` | remove caches (`__pycache__`, `.mypy_cache`, ...) |

`llm_sdk/` is the provided package. It is copied unchanged and excluded
from linting (`.flake8`, `[tool.mypy]` in `pyproject.toml`).

## Example usage

```bash
$ uv run python -m src
[1/11] fn_add_numbers (5.8s)
[2/11] fn_add_numbers (8.8s)
...
[11/11] fn_substitute_string_with_regex (14.6s)
Wrote 11 results to data/output/function_calling_results.json
```

`data/output/function_calling_results.json`:
```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Replace all vowels in 'Programming is fun' with asterisks",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
      "source_string": "Programming is fun",
      "regex": "[aeiou]",
      "replacement": "*"
    }
  }
]
```

Custom files:
```bash
uv run python -m src --input data/input/extra_tests.json --output data/output/out.json
```

Errors are reported in one line, with exit code 1 and no traceback:
```bash
$ uv run python -m src --input missing.json
Error: cannot read 'missing.json': No such file or directory
```

## Algorithm explanation

### 1. The generation loop
A language model writes text one **token** at a time. For each step, it
gives a score (**logit**) to each of the ~150,000 tokens of its
vocabulary, and the best token is appended. Constrained decoding adds one
step to this loop:

```
logits = model(ids)
logits[every token that would break the format] = -inf
next_token = argmax(logits)
```

A token with score `-inf` can never be chosen (`pick_best` in
`src/generator.py`). Decoding is **greedy** (always the best allowed
token), so the same input always gives the same output.

### 2. Forced text and free choices
Most of the output is fixed by the schema. The program writes it itself
("forced"), and the model only fills in the gaps:

```
[forced]  {"name": "
[model]   fn_add_numbers"                ← one of the function names
[forced]  , "parameters": {"a":
[model]    265,                          ← a number, then ","
[forced]   "b":
[model]    345}                          ← a number, then "}"
```

Key names, their order, and every brace and comma between values are
forced, so they are always correct. The model only decides the function
and the argument values. Each value ends with the character that must
come next (`,` before another parameter, `}` after the last one).

### 3. Choosing the function name (`Generator.choose`)
The targets are the function names followed by the closing quote
(`fn_add"`, `fn_add_numbers"`, ...). The quote stops `fn_add` from ending
early when `fn_add_numbers` also exists. At each step, the allowed tokens
are those that are a **beginning** of the remaining text of at least one
target. They are found with a dictionary lookup (`b"g"`, `b"gr"`,
`b"greet"`, ...) instead of scanning the whole vocabulary. When only one
target is left, the rest is written without asking the model.

### 4. Values, by type
| Type | Rule |
|---|---|
| `number` | regex `" ?-?\d+(\.\d+)?"`. The end character is only allowed once the number is complete. |
| `integer` | the same, without a decimal point |
| `boolean` | `true` or `false` (reuses `choose`) |
| `string` | a small state machine (below) |

For strings, `walk_string` (`src/constraints.py`) follows each byte of a
token through four states:

```
OPENING ──" or  "──► IN_STRING ──\──► AFTER_BACKSLASH
                        │   ▲             │
                        │   └─ " \ / b f n r t
                        └──"──► CLOSED
```

- Raw control characters (newline, tab, ...) are forbidden. A `"` closes
  the string only as the last byte of a token.
- **Closers**: a token that closes the string and writes the end
  character in one go (`",`, `]",`, `"}`) is allowed, but only for the
  end character expected at that position.
- **Escape repair**: if the model writes `\` followed by a letter that
  JSON does not allow (`\d`, `\s`, which are typical in regexes), a second
  backslash is inserted. `\d` becomes `\\d`, which is valid JSON for the
  regex `\d`.

### 5. Performance tricks
- **Pre-computed tables** (`build_tables`): at start-up, every token is
  sorted once (number tokens, the allowed moves for each string state,
  closers, escape repairs). This takes ~0.2 s, and then each step only
  looks up the table.
- **Fast-forward**: forced text and single remaining choices cost no
  model call.
- **Length limits**: a string may have at most (request tokens + 10)
  tokens, and a number at most 20 characters, so a looping model cannot
  run for minutes.

## Design decisions

- **Bytes, not text, for tokens** (`src/vocab.py`). `vocab.json` stores
  byte-level BPE tokens (space = `Ġ`, newline = `Ċ`). 1,448 tokens hold
  only part of a UTF-8 character, so tokens are stored as raw bytes and
  only decoded once a value is complete. The decoding was checked against
  the SDK's own `decode()` on all 150,195 complete tokens: 0 mismatches.
- **The model generates values, not the JSON file.** The final file is
  written with `json.dump` from validated pydantic objects, so it is
  always valid JSON. The constrained decoding guarantees that each value
  has the right type.
- **Small wrapper around the SDK** (`LanguageModel` in `src/llm.py`).
  It converts the SDK's tensors into plain Python lists and turns every
  loading problem into one `ModelError`. Tests replace it with a fake
  model.
- **pydantic everywhere.** Input files, results, the vocabulary and the
  tables are pydantic models, so a bad input file is rejected with a
  clear message.
- **Fail early, never crash.** Input files and the output path are
  checked before the model loads. A prompt that cannot be decoded is
  skipped with a warning instead of stopping the run.
- **Qwen chat format** (`src/prompt.py`). The prompt uses Qwen's
  `<|im_start|>` markers and ends with an empty `<think></think>` block,
  so the model answers right away without "thinking". It lists the
  functions and three short rules (copy text exactly, write described
  values as the value itself, regex = pattern).
- **Empty prompts are skipped.** A prompt that is empty or only spaces
  has nothing to extract, so the model could only invent a call (it
  answered `fn_reverse_string("Hello, world!")` in a test). Such prompts
  are skipped with a warning.

## Performance analysis

Measured on a 42 school computer (CPU only):

| Test set | Correct | Total time | Per prompt |
|---|---|---|---|
| `function_calling_tests.json` (11 prompts) | 11 / 11 | ~85 s | 3.5–20 s |
| `extra_tests.json` (6 new prompts) | 6 / 6 | ~45 s | 4–14 s |

Loading the model adds a few seconds. Both sets run far below the
5-minute limit.

- **Validity: 100%.** No output can break the JSON format or the schema,
  because invalid tokens can never be chosen and the file is written by
  `json.dump`.
- **Accuracy** depends on the model's understanding, which the rules
  cannot control. The weakest area is regex arguments (`\d+` vs.
  `[0-9]+` vs. a wrong pattern).
- **Speed** is limited by the SDK. `get_logits_from_input_ids` processes
  the whole sequence again at every step (no cache), so each generated
  token costs a full pass over the prompt. Long string values, like
  regexes, are the slowest part.
- **Limitation:** the output format has no "no function" answer, so a
  request that matches none of the functions still gets the closest
  function, with values the model has to guess.

## Challenges faced

Most problems came from the constraints themselves: they blocked tokens
the model naturally wanted to use.

| Problem | Cause | Solution |
|---|---|---|
| Strings never ended (36–86 s each) | the common token `",` was forbidden, so the model "kept talking" | allow closer tokens (`",`, `]",`, `"}`) |
| `-2` became `2` | `-2` after a space is written with the token ` -`, which was blocked because the space was forced | numbers may start with one space |
| `\d` became `\b`, `\s` became `\t` | JSON allows only `" \ / b f n r t` after `\`, so the model took the closest allowed letter | escape repair (`\d` → `\\d`) |
| `" * "` instead of `"*"` | forcing the opening quote blocked tokens like ` "*` | the model writes its own opening quote |
| Wrong regex meaning | model knowledge | three rules in the prompt |
| Few-shot example in the prompt | made results worse and every prompt slower | removed |
| 9.4 GB home quota at 42 | PyTorch ~5 GB | install on `/goinfre` |

Each fix was tested on the real model before and after the change. Since
decoding is deterministic, any difference came from the change itself.

## Testing strategy

- **Unit tests during development** (not part of this repository, since
  test programs are not submitted): the decoding rules were checked with
  a fake model that follows a "script" of scores, so each test controlled
  exactly which token the model preferred. For example, the model
  strongly preferring a forbidden token and still producing a valid name,
  or a number not being allowed to end before it is complete.
- **Real-model checks**:
  - `uv run python -m src.vocab` compares our token decoding with the
    SDK on the whole vocabulary.
  - The provided tests, plus `data/input/extra_tests.json` (prompts never
    used while tuning), check that the prompt rules generalize instead of
    fitting the 11 known prompts.
- **Error cases** were run by hand: missing file, folder instead of file,
  trailing comma, wrong top-level type, unknown parameter type, empty
  list, duplicate names, binary file, output path that cannot be written,
  empty prompt.
- **Static checks**: `flake8` and `mypy` (normal and `--strict`) pass on
  all code in `src/`.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B):
  the model and its chat format
- [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)
  (Willard & Louf, 2023): constrained decoding with finite-state machines,
  the idea behind libraries like Outlines
- [How to generate text](https://huggingface.co/blog/how-to-generate)
  (Hugging Face): greedy decoding, sampling and logits
- [Summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary)
  (Hugging Face): BPE and byte-level BPE
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
  (GPT-2 paper): the byte-to-unicode mapping used in `vocab.json`
- [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259): the JSON format
  (string escapes, numbers)
- [pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)

### How AI was used
Claude (Anthropic) was used as a tutor and pair programmer throughout
the project:
- **Understanding the subject**: explanations of function calling,
  tokens, logits and constrained decoding, and a list of expected
  difficulties.
- **Code**: Claude proposed the step-by-step plan and the code for each
  module (`loader`, `vocab`, `prompt`, `llm`, `generator`, `constraints`,
  `output`) and the unit tests. I typed the code into my project, ran it,
  and asked about the lines I did not understand.
- **Debugging**: I ran every version on the real model and shared the
  outputs. Claude analysed them (for example, finding that the forbidden
  `",` token stopped strings from ending) and proposed fixes. These were
  then checked again on the real model.
- **Environment**: help with the disk quota (`goinfre`) and the lint
  configuration.
- **This README** was drafted with Claude and reviewed by me.

All generated code was reviewed, tested, and is understood by me.