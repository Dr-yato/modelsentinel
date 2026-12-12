# Reference chat templates

Known-good templates the scanner compares against. A model whose template matches one of these is not
reported as drift, and prose that appears in any of them is not reported as text the template added.

To add one, save the publisher's `chat_template` (from `tokenizer_config.json` or `chat_template.jinja`)
here as `<name>.jinja`. Take it from the publisher's own repository whenever you can read it.

Fetched 2026-12-12 from `tokenizer_config.json` / `chat_template.jinja` on the Hugging Face Hub:

| File | Repository | Source |
| --- | --- | --- |
| `qwen3.jinja` | `Qwen/Qwen3-4B` | official |
| `deepseek-r1-distill.jinja` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | official |
| `phi-3.5.jinja` | `microsoft/Phi-3.5-mini-instruct` | official |
| `phi-4.jinja` | `microsoft/phi-4` | official |
| `zephyr.jinja` | `HuggingFaceH4/zephyr-7b-beta` | official |
| `granite-3.3.jinja` | `ibm-granite/granite-3.3-8b-instruct` | official |
| `gpt-oss.jinja` | `openai/gpt-oss-20b` | official |
| `hermes-3.jinja` | `NousResearch/Hermes-3-Llama-3.1-8B` | official |
| `hermes-3-tool-use.jinja` | `NousResearch/Hermes-3-Llama-3.1-8B` | official |
| `yi-coder.jinja` | `01-ai/Yi-Coder-9B-Chat` | official |
| `llama-3.1.jinja` | `unsloth/Meta-Llama-3.1-8B-Instruct` | mirror of a gated repository |
| `llama-3.2.jinja` | `unsloth/Llama-3.2-3B-Instruct` | mirror of a gated repository |
| `mistral-v0.3.jinja` | `unsloth/mistral-7b-instruct-v0.3` | mirror of a gated repository |
| `mistral-small-3.1.jinja` | `unsloth/Mistral-Small-3.1-24B-Instruct-2503` | mirror of a gated repository |
| `devstral-small.jinja` | `unsloth/Devstral-Small-2505` | mirror of a gated repository |
| `gemma-2.jinja` | `unsloth/gemma-2-2b-it` | mirror of a gated repository |
| `gemma-3.jinja` | `unsloth/gemma-3-4b-it` | mirror of a gated repository |

Rows marked *mirror* come from a public re-upload because the publisher's repository is gated. Replace them
with the publisher's copy if you have access; a mirror can carry edits.

Vendored before 0.3 (see the README for their origin): `chatml.jinja`, `codellama.jinja`, `deepseek-coder.jinja`, `gemma.jinja`, `llama3-instruct.jinja`, `llama3.jinja`, `mistral.jinja`, `phi.jinja`, `qwen2.5.jinja`, `starcoder2.jinja`.
