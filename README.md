# posttune-audit

**Your model worked before conversion. What changed?**

Check whether a converted model kept its chat format and stop tokens. If you have the model locally, compare its predictions with the original and test whether it still returns valid JSON and tool calls.

[Five-minute guide](https://dhruv1110.github.io/posttune-audit/getting-started/first-check/) · [Troubleshooting](https://dhruv1110.github.io/posttune-audit/troubleshooting/) · [Research results](https://dhruv1110.github.io/posttune-audit/research/pilot/)

## Try four examples offline

Install the alpha in a Python 3.10–3.12 environment. This command uses a tested GitHub revision. From a checkout of this preview, you can use `python -m pip install .` instead.

```bash
python -m pip install https://github.com/dhruv1110/posttune-audit/archive/56d51485143724e4a3f3c0ecf9b41e89e3c940b5.zip
posttune-audit demo
```

The demo needs no GPU, account or model files. Look for the difference between **REVIEW** (someone added “Assistant” to the prompt) and **FAIL** (the stop token doesn't exist in the file's vocabulary).

![Terminal recording of the offline demo and a real Qwen comparison. The Qwen export adds braces in a tool-call example.](https://dhruv1110.github.io/posttune-audit/assets/terminal.gif)

## Which command do I need?

| I want to… | Start here |
|---|---|
| Check a GGUF before downloading the full file | [`check-template`](https://dhruv1110.github.io/posttune-audit/getting-started/first-check/#check-your-own-file) |
| Catch packaging mistakes before publishing | [`check-template --strict --json`](https://dhruv1110.github.io/posttune-audit/getting-started/publishing/) |
| Compare two saved sets of predictions on a laptop | [`diff`](https://dhruv1110.github.io/posttune-audit/getting-started/results/) |
| Check whether a converted model still returns valid JSON | [`check --generate`](https://dhruv1110.github.io/posttune-audit/getting-started/model-checks/) |
| Compare several smaller versions of the same model | [`sweep`](https://dhruv1110.github.io/posttune-audit/getting-started/model-checks/) |
| Investigate what changed during fine-tuning, merging and export | [`run`](https://dhruv1110.github.io/posttune-audit/getting-started/model-checks/#audit-a-lora-pipeline) |

## Check a real file

A **GGUF** is a file that packages a model for local use. When you type “Hello”, your app adds markers to tell the model who spoke and where to start replying. A **chat template** sets those rules. A **stop token** can tell the app when the reply is over.

```bash
posttune-audit check-template --example
```

This checks a fixed public Qwen file. In our run it read about 6 MB. The file adds braces to an example of a tool call. **REVIEW** means you should check whether that change was intentional. If your app uses tools, try the same request with each format before changing the file.

For your own check, paste the original model page and the exact GGUF file link from **Files and versions**. Use the model the publisher actually converted, including any fine-tuning.

```bash
posttune-audit check-template \
  --base https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct \
  --gguf https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

| Result | What to do | Exit |
|---|---|---|
| MATCH | Required settings agree. Check any listed app settings separately. | 0 |
| REVIEW | Confirm the change with the publisher. | 0, or 1 with `--strict` |
| FAIL | Fix the invalid token setting and export again. | 1 |
| INCONCLUSIVE | Check the source, link and file format. | 3 |

Incorrect command arguments return 2. Operational errors return 1. Use `--json` for exact versions and a repeat command. The checker reads settings without running the model or the downloaded template. Your app may override those settings.

## How much did predictions change?

In a [Qwen 7B comparison](https://dhruv1110.github.io/posttune-audit/getting-started/results/), the most likely next token changed at **31 of 1,374 positions**. The converted model still produced **14 of 14** correctly structured JSON answers in a separate test. A change in predictions alone tells you little about answer quality.

The experimental model tools save predictions as small files called snapshots. Share them with a teammate to repeat a comparison without loading both models. [See how it works](https://dhruv1110.github.io/posttune-audit/concepts/methodology/) or [try Python](https://dhruv1110.github.io/posttune-audit/getting-started/quickstart/).

**Scope** · Single-file little-endian GGUF v3 for inspection. Transformers, llama.cpp and standard LoRA for model comparisons. The tool cannot certify safety, determine the cause of a regression automatically or test your serving app. Native Ollama and MLX scoring are outside this preview.

[Report a problem](https://github.com/dhruv1110/posttune-audit/issues) · [Contribute](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [Cite the software](CITATION.cff) · [MIT license](LICENSE)
