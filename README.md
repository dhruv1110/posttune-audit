# posttune-audit

**Did the model keep its chat format when it was converted?** Compare a local model file (GGUF) with the original model on Hugging Face before downloading the full file.

When you type “Hello”, your app adds markers that tell the model who spoke and where its reply begins. The **chat template** is the set of rules for adding those markers. A **stop token** can signal the end of a reply. A conversion can change either setting.

## Try a real check

With Python 3.10–3.12, run the following from a checkout. No GPU, account or model download is needed.

```bash
python -m pip install .
posttune-audit check-template --example
```

For the published preview, the equivalent one-line command is `uvx --python 3.12 posttune-audit@0.1.0a1 check-template --example`. With pip, install `posttune-audit==0.1.0a1` in place of `.` once the preview is on PyPI.

**Expected result — REVIEW.** The Qwen file adds extra braces to an example of how to call a tool. If your app uses tools, compare the same request with each format before changing anything. The check reads public settings and a small part of the GGUF file, about 6 MB in our test. It never runs the model.

## Try it offline

```bash
posttune-audit demo --out audit-demo
posttune-audit check-template --base audit-demo --gguf audit-demo/missing.gguf
```

The demo creates four tiny synthetic headers in a new folder. The last command shows why the missing template needs attention.

```text
REVIEW  |  TEMPLATE-ONLY  |  file settings only
  REVIEW        chat format
    source  "present"
    export  null
    Template missing. Check whether the server supplies its own template.
```

Run `posttune-audit demo` without options for a temporary walkthrough.

## Check a public download

The built-in example uses a fixed [Qwen source](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) and its [Q4 export](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9). Here is the same check with both versions specified explicitly.

```bash
posttune-audit check-template \
  --base Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --gguf hf://Qwen/Qwen2.5-1.5B-Instruct-GGUF@91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

Use `--base ./source-config --gguf ./export.gguf` for an offline check. Choose the publisher's intended checkpoint, including any deliberate fine-tuning changes. Inspection reads settings without executing the template. A server can override them. This check cannot certify safety or answer quality.

| Result | What to do | Exit code |
|---|---|---|
| `MATCH` | Read the list of unchecked settings before relying on the result | 0 |
| `REVIEW` | Review the difference and any runtime overrides | 0, or 1 with `--strict` |
| `FAIL` | Correct the invalid export setting and check again | 1 |
| `INCONCLUSIVE` | Supply missing evidence or a supported file | 3 |

Use `--json` for automation. Usage errors return 2 and operational errors return 1. See the [publisher workflow](https://github.com/dhruv1110/posttune-audit/blob/main/docs/getting-started/publishing.md) for strict checks, report fields, limits and troubleshooting.

## Measure model changes (experimental)

| Command | When to use it | Extra dependencies |
|---|---|---|
| `suite-info`, `inspect`, `diff` | Inspect the prompts or compare saved predictions on CPU | Core only |
| `snapshot create` | Save a small reference once from a Hugging Face model | `hf` |
| `check` | Score a local GGUF against a reference. Add `--generate` to test structured answers | `llamacpp` |
| `sweep` | Compare several conversions against the same source | `llamacpp` |
| `run` | Compare the base, active LoRA adapter, fresh merge and supplied export | `hf,llamacpp` |

[Run the model workflows](https://github.com/dhruv1110/posttune-audit/blob/main/docs/getting-started/model-checks.md) · [Python examples](https://github.com/dhruv1110/posttune-audit/blob/main/docs/getting-started/quickstart.md) · [How the measurements work](https://github.com/dhruv1110/posttune-audit/blob/main/docs/concepts/methodology.md)

A snapshot records the likely next tokens on fixed prompts and answers. The tool reports a range for how much predictions changed. Changing numerical precision or inference software can move the score even with a healthy model. Use generated answers and matched controls to investigate impact.

## What we've tested

The [pilot report](https://github.com/dhruv1110/posttune-audit/blob/main/docs/research/pilot.md) covers 12 public GGUF headers across two model families, a zero-change adapter control and three local Qwen conversions. The [full-vocabulary benchmark](https://github.com/dhruv1110/posttune-audit/blob/main/docs/research/parity_results.md) checks the accuracy of compact snapshots separately.

Today the supported paths are single-file, little-endian GGUF v3 for inspection, Transformers and llama.cpp for scoring, and standard LoRA for the pipeline. No automatic root-cause verdict, hosted reference service, native Ollama or MLX scoring is included.

[Contributing and support](https://github.com/dhruv1110/posttune-audit/blob/main/CONTRIBUTING.md) · [Changes](https://github.com/dhruv1110/posttune-audit/blob/main/CHANGELOG.md) · [Citation](https://github.com/dhruv1110/posttune-audit/blob/main/CITATION.cff) · [MIT license](https://github.com/dhruv1110/posttune-audit/blob/main/LICENSE)
