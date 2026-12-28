# posttune-audit

Did the model keep its chat format when it was converted? A chat template tells an app how to mark user messages and the start of a reply. Compare these rules and the tokens that end replies before downloading the full GGUF model file. If you have the model locally, compare its predictions with the original checkpoint and see which changes need investigation.

```bash
python -m pip install .
posttune-audit check-template --example
```

Run the commands from a checkout with Python 3.10–3.12. The example reads public settings from Hugging Face. Use `posttune-audit demo` to try four synthetic files offline.

| Goal | Guide |
|---|---|
| Review a download or check a model release | [Inspect file settings](getting-started/publishing.md) |
| Save an original model's predictions or compare conversions | [Model comparisons](getting-started/model-checks.md) |
| Call the library from Python | [Python walkthrough](getting-started/quickstart.md) |
| Understand prediction ranges | [Methodology](concepts/methodology.md) |
| Review results and limitations | [Pilot report](research/pilot.md) |

This development preview supports Transformers, standard LoRA and single-file GGUF v3 with llama.cpp. The header check reports differences. It cannot determine whether a model is safe or whether an application uses the file's defaults.
