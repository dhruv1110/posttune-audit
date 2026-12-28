# posttune-audit

**Check a GGUF model's chat settings before downloading its weights.** See what changed in the chat template, which tokens start and stop a conversation, and what to check next. With a local model, you can also measure prediction changes after fine-tuning, merging or export.

Python 3.10–3.12 · MIT · Development preview

## Try it offline

From a checkout, use a fresh Python environment. The core install requires no GPU, PyTorch or llama.cpp.

```bash
python -m pip install .
posttune-audit demo --out audit-demo
posttune-audit check-template --base audit-demo --gguf audit-demo/missing.gguf
```

The demo creates four tiny synthetic headers in a new folder. The last command shows why the missing template needs attention.

```text
REVIEW  |  TEMPLATE-ONLY  |  file settings only
  REVIEW        template
    source  "present"
    export  null
    Template missing. Check whether the server supplies its own template.
```

Run `posttune-audit demo` without options for a temporary walkthrough.

## Check a public download

This example checks a pinned [Qwen source](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) against its [Q4 export](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9). The first difference is an extra brace in the tool-call example. Verify the intended formatting with the publisher before changing anything.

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

Use `--json` for automation. Usage errors return 2 and operational errors return 1. See the [publisher workflow](docs/getting-started/publishing.md) for strict checks, report fields, limits and troubleshooting.

## Measure model changes

| Command | When to use it | Extra dependencies |
|---|---|---|
| `suite-info`, `inspect`, `diff` | Inspect the prompts or compare saved predictions on CPU | Core only |
| `snapshot create` | Save a small reference once from a Hugging Face model | `hf` |
| `check` | Score a local GGUF against a reference. Add `--generate` to test structured answers | `llamacpp` |
| `sweep` | Compare several conversions against the same source | `llamacpp` |
| `run` | Compare the base, active LoRA adapter, fresh merge and supplied export | `hf,llamacpp` |

[Run the model workflows](docs/getting-started/model-checks.md) · [Python examples](docs/getting-started/quickstart.md) · [How the measurements work](docs/concepts/methodology.md)

A snapshot records the likely next tokens on fixed prompts and answers. The tool reports a range for how much predictions changed. Changing numerical precision or inference software can move the score even with a healthy model. Use generated answers and matched controls to investigate impact.

## What we've tested

The [pilot report](docs/research/pilot.md) covers 12 public GGUF headers across two model families, a zero-change adapter control and three local Qwen conversions. The [full-vocabulary benchmark](docs/research/parity_results.md) checks the accuracy of compact snapshots separately.

Today the supported paths are single-file, little-endian GGUF v3 for inspection, Transformers and llama.cpp for scoring, and standard LoRA for the pipeline. No automatic root-cause verdict, hosted reference service, native Ollama or MLX scoring is included.

[Contributing and support](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [Citation](CITATION.cff) · [MIT license](LICENSE)
