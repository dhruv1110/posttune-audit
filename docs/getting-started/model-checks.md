# Compare local models

Start here if you already have a converted file and want to measure how predictions changed. For a download link, use the [file check](first-check.md) first.

## Before you start

You need the original model or a saved reference, a local GGUF made from that model, and enough memory to run each model separately. A **reference** is a small saved record of the original model’s predictions. If someone shared one, skip to [Measure the export](#measure-the-export).

Our [Qwen 7B example](../research/pilot.md) ran on a Mac with 36 GB of memory. The full four-stage process peaked around 17.8 GB on that machine. This is a measurement for one setup. Allow additional disk space for the original weights and the local GGUF.

Only run models and adapters you trust. Run `python -m pip install '.[hf,llamacpp]'` from the project root or install only the extra needed for your step.

## Save a reference

```bash
posttune-audit snapshot create \
  --base Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28 \
  --dtype bfloat16 --out .posttune/source
```

This command downloads the original weights if necessary. Add `--offline` to require an exact, cached revision. Choose the model's intended precision with `--dtype` and an available device with `--device`. The defaults are float16 and automatic device selection.

Keep all three files together. The tensor file stores predictions, the manifest describes the model and the input file contains the exact token IDs and source settings. Check the source license and inspect the contents before sharing. Checksums detect changed files but cannot establish who created them.

Use a fresh prefix without a file extension for each output. Add `--json` to see the number of bytes in each file. On a second machine with only the core package installed, copy the source and target bundles and run `posttune-audit diff ./source ./q4 --json`. Check that `inputs_verified` is true before interpreting the results. Kullback–Leibler divergence (KLD) measures how much the second model underweights the first model's predictions. The reported value is a lower bound and the order matters.

## Measure the export

Replace `./q4.gguf` with your local file. First print a readable summary. Look for the number of positions where the models preferred a different next token, then check the JSON and tool-call counts. [See a real example](results.md).

```bash
posttune-audit check --reference .posttune/source --target ./q4.gguf --generate
```

For repeat measurements, save the report, inspect the output and compare multiple files. The final command needs three local exports from the same source.

```bash
posttune-audit check --reference .posttune/source --target ./q4.gguf \
  --out .posttune/q4 --generate --repeats 5 --json > result.json
posttune-audit inspect .posttune/q4
posttune-audit diff .posttune/source .posttune/q4
posttune-audit sweep --reference .posttune/source ./q4.gguf ./q5.gguf ./q8.gguf
```

`check` and `sweep` require the llama.cpp extra. Use `--cpu` to disable GPU offload. Each output prefix must be new. `--base owner/model@FULL_COMMIT` can replace `--reference` when you saved the reference at `.posttune/references/FULL_COMMIT`. A cache miss tries a settings check and returns 3 without fetching source weights.

- **Comparability** — The checker validates vocabulary order, output size and stored inputs. Models with incompatible token mappings stop before scoring. The user must still establish source lineage. A shared vocabulary cannot prove that two checkpoints have the same weights.
- **Prediction change** — Each model sees identical inputs and fixed preceding answer tokens. Live scoring uses all saved source choices. Offline comparisons use the choices both snapshots retained. See [measurement limits](../concepts/methodology.md).
- **Generated answers** — With `--generate`, the target completes 14 structured prompts using the source token IDs, greedy decoding and a 128-token limit. The report separately counts valid JSON and six exact tool calls. No tools are invoked. There is no comparison with generated source answers.
- **Repeated runs** — `--repeats 5` scores the target five times and reports the median and maximum bounds over all ten pairs. Repeat source runs separately for research. For a study, use the same hardware and batch settings throughout.

`FULL` means the prediction comparison ran. Review separate template findings, generation status and repeat counts. Older snapshots without input files still work as a pair with `diff`. They cannot verify the exact scoring sequences. A null peak memory value means the tool did not measure it. File size alone cannot tell you how much memory the model needs.

## Audit a LoRA pipeline

LoRA stores a small set of learned changes separately from the original model. The command scores the original, attaches the local adapter, merges its updates and finally scores a supplied GGUF. It saves four bundles and a report in a new directory.

```bash
posttune-audit run --base "$BASE_REVISION" --adapter ./adapter \
  --target ./export.gguf --dtype float16 --out .posttune/pipeline
```

Set `BASE_REVISION` to the exact training source as `owner/model@commit`. Use a standard, unquantized LoRA training configuration and matching precision. The adapter folder needs `adapter_config.json` and `adapter_model.safetensors`. The tool cannot verify the training configuration or prove the supplied export came from the fresh merge. Do not interpret comparisons with unrelated exports as stage attribution.

For a working control using real weights, see [pilot results](../research/pilot.md).
