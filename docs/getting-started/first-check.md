# Your first check in five minutes

Find out whether a converted model kept the chat settings its publisher intended. You can finish the offline part without an account, GPU or model files.

## Install the preview

Use a terminal with Python 3.10–3.12. If you need help setting up Python, follow [installation](installation.md) first.

```bash
python -m pip install https://github.com/dhruv1110/posttune-audit/archive/56d51485143724e4a3f3c0ecf9b41e89e3c940b5.zip
```

## Run the offline demo

```bash
posttune-audit demo
```

Suppose you type **Hello**. Your app might send the model something like this:

```text
User: Hello
Assistant:
```

The **chat template** is the rule that adds those labels. A **token** is a piece of text or a special marker the model recognizes. Some tokens signal the end of a reply. A GGUF file packages a model for local use and can include both the template and those token settings.

The demo creates four tiny examples. None contain a working model.

| File | Result | Decision |
|---|---|---|
| unchanged | MATCH | The required settings agree. Check any settings left to the app. |
| custom | REVIEW | The export adds “Assistant”. Confirm this is the intended format. |
| missing | REVIEW | Check whether your app supplies its own template. |
| bad-token | FAIL | The file points to a stop token outside its vocabulary. Fix the export. |

Try the demo again any time. To inspect a specific example, see [three troubleshooting exercises](../troubleshooting.md).

## Check a public model

```bash
posttune-audit check-template --example
```

This downloads settings from Hugging Face. It read about 6 MB in our test. Look at the braces in these two lines.

```text
Source   {"name": <function-name>, "arguments": <args-json-object>}
Export   {{"name": <function-name>, "arguments": <args-json-object>}}
```

The model's instructions for requesting a tool changed. **REVIEW** means the change deserves a look. If your app uses tools, try the same request with each format. A text difference alone can't tell you whether calls will fail.

## Check your own file

1. Find the GGUF publisher's description on Hugging Face. Look for the model they converted. If someone fine-tuned the model, choose that specific version. If the description is unclear, ask the publisher which source to use.
2. Copy the **source model page** into `--base`. For example, [Qwen's original model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
3. On the converted model page, open **Files and versions**, click one file ending in `.gguf` and paste the [file page](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf) into `--gguf`. A download link works too.

```bash
posttune-audit check-template --base "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct" --gguf "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
```

These links follow each project's current version. To repeat a check exactly, save the **Repeat** command or the `rerun` field from `--json`. For files on your computer, use `--base ./source-config --gguf ./model.gguf`.

**Got INCONCLUSIVE?** Check that the file is public and that you copied a single file, not the folder. The preview reads single-file, little-endian GGUF v3. Split files and models with several named templates need manual review.

[Check every release](publishing.md) · [Interpret prediction changes](results.md)
