# How to read a model comparison

**Did the predictions change?** and **Did the answers get worse?** are different questions. A model can prefer different words and still answer correctly.

## A real example

We compared Qwen2.5-7B-Instruct with a smaller Q4 version. Q4 uses fewer bits for many of the model's numbers, a process known as quantization. We also changed the software that ran the model. The following results include both changes.

| What we measured | Result | How to interpret it |
|---|---|---|
| Most likely next token | Changed at 31 of 1,374 positions (2.26%) | With the same preceding text, the model preferred a different next piece of text at those positions. This percentage measures changed choices, not lost accuracy. |
| JSON structure | 14 of 14 valid | The converted model followed the required structure on these prompts. |
| Tool requests | 6 of 6 correct | Both the tool name and arguments matched the expected values. No tools ran. |

The last two rows come from a separate generation run. We didn't measure the original model's generated answers in that run, so we cannot infer a gain or loss. [See hardware, versions and controls](../research/pilot.md).

## Compare saved predictions on a laptop

A **snapshot** records likely next tokens for fixed prompts and answers. If a teammate has shared two complete bundles, copy the three files for each into the same folder. Use their common file prefixes in the command below. You need only the core install.

```bash
posttune-audit diff ./base ./quant
```

Check that **Scoring inputs** says **Verified**. Older pairs can lack the exact inputs. Confirm the original prompts and reference answers before interpreting such results.

| Measure | What it means |
|---|---|
| Jensen–Shannon divergence (JSD) | How different the two sets of prediction probabilities are. A lower value means closer predictions. |
| Total variation distance (TVD) | How much probability would have to move for them to agree. |
| Kullback–Leibler divergence (KLD) | How much the second model underweights choices favored by the first. Order matters. Only a lower bound is shown. |

The ranges allow for choices omitted from compact snapshots. They describe storage uncertainty. They cannot tell you the likelihood of a bad answer. [How the bounds work](../concepts/methodology.md).

## What should I do next?

- **Comparing smaller files?** Use [sweep](model-checks.md#measure-the-export) to compare the same source with several exports, then test the tasks you care about.
- **Investigating a change after fine-tuning?** Compare the base, active adapter, merged model and export in [Pipeline Audit](model-checks.md#audit-a-lora-pipeline). A shift during training can be intentional.
- **Only one app behaves differently?** Check its [chat format and stop settings](../troubleshooting.md). Scoring uses the original model's input tokens, bypassing the app.
