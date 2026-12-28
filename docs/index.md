---
title: Check a converted model
description: Compare a GGUF file with its source, check chat formatting and test whether the converted model still returns valid JSON.
hide:
  - toc
---

# Your model worked before conversion. What changed?

**posttune-audit** checks the rules an app uses to format chat messages and end replies. Compare a public GGUF file with the original model before downloading the whole file. If you have both models, you can also measure changes in their predictions.

[Run your first check](getting-started/first-check.md){ .md-button .md-button--primary }
[Read a real result](getting-started/results.md){ .md-button }

![A terminal runs four offline checks and shows the extra braces in a public Qwen file.](assets/terminal.gif)

## What are you trying to do?

| Your task | Where to start |
|---|---|
| I have a link to a model file. | [Paste two links to compare settings](getting-started/first-check.md#check-your-own-file) |
| I'm publishing a model. | [Check the file before every release](getting-started/publishing.md) |
| My model repeats itself or ignores tools. | [Reproduce three common problems](troubleshooting.md) |
| I want to compare smaller versions of the same model. | [Compare predictions and generated answers](getting-started/model-checks.md) |
| I want to reproduce the research. | [Read the measurements and limits](research/pilot.md) |

## What we found in 12 public files

Six files matched the required settings. Six shared a formatting difference across two related Qwen models. We confirmed **no runtime failures** from those checks. The [pilot report](research/pilot.md) includes the sample and instructions to repeat the checks.

This is an alpha. File checks work without a GPU. Live comparisons are experimental and require trusted model files. [Report a confusing result](https://github.com/dhruv1110/posttune-audit/issues) with public links and what you expected. Remove private paths, prompts and credentials first.
