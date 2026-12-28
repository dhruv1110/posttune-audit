# Study 1 · Finding a known change

**Draft protocol.** The [pilot](../pilot.md) tested the software and informed this plan. It is excluded from confirmatory results. No registration or completed study is claimed.

## Question and decisions

Can someone identify the first affected pipeline step from compact prediction files, template findings and task outcomes? Record two separate outcomes for each independent case.

1. Did behavior get worse on a predefined task or fail a required packaging check?
2. When the relevant stages are available, did the diagnosis locate the injected change?

The current software measures changes and checks configuration. A human-readable report alone is not a tested classifier. Freeze an explicit decision rule, including when to abstain, before testing attribution accuracy. Label any human assessment separately and hide the injected labels from assessors.

## Design

Start with a small development set to measure resource use. Aim for three families, such as Qwen, Mistral and SmolLM2, using models that support the required token mapping. Record unsupported families in the results. Reserve separate models or cases for confirmation and do not tune decisions on them.

Use matched controls for each case and vary one condition at a time.

| Change | Independent check |
|---|---|
| Wrong end token | Verify declared IDs and compare stopping behavior under a fixed token limit |
| Missing template | Check absence and test a specified server's fallback separately |
| Changed role markers | Compare rendered prompts against the intended source |
| Token mapping mismatch | Confirm the mismatch independently and require that prediction scoring stops |
| Wrong standard LoRA adapter | Verify the selected artifact and compare adaptation tasks and retained skills |
| Missing adapter updates in an export | Compare the intended merge with a separately generated export that omits the updates |
| Lower precision | Compare matched higher- and lower-precision weights in the same runtime. Record a regression only with independent evidence of worse task results |

Include unchanged conversions, zero updates and intentional compatible template edits. A request for human review is a separate outcome from an incorrect failure. Low-precision adapter training and DoRA conversion require additional supported workflows before inclusion.

## Analysis

- Report detection precision (fraction of reported defects confirmed), recall (fraction of confirmed defects found), false alarms, abstentions and missing results. Show denominators by family and change type. Count each independently prepared pipeline case once.
- Report stage accuracy both across all eligible injected cases and among answered cases. Average precision and recall equally across fault classes, then families. The original 85% goals are hypotheses, not release criteria.
- Compare detection with direct metadata comparison, perplexity (prediction accuracy on reference text) and end-to-end tasks using lm-evaluation-harness. Compare stage diagnosis only where a baseline supports it. Use matched token positions for file-size and computational comparisons.
- For small validation cases, compute full-vocabulary reference values at identical positions for live and offline comparisons. Report raw violations, violations above the declared `1e-5` tolerance, worst error, interval widths, storage and how often the candidate limit is reached. The built-in snapshot budget is under 20,000,000 tensor bytes.
- Run at least five repeats for each research configuration. Report variation between runs separately from omitted-token bounds. For continuous results, resample complete prompts 10,000 times with seed 20260101 to obtain 95% intervals. Use paired comparisons of independent cases for binary outcomes. Predefine primary contrasts and apply Holm correction at 0.05 across them. Report failures and uncertain outcomes.

## Before collecting confirmatory data

- [ ] Freeze the fault recipes, severity levels, number of independent cases, exclusions, target outcomes, decision rule, baselines and available compute after the pilot.
- [ ] Pin source, adapter, merge and export identities, prompts, task evaluators, hardware, software versions and package commit.
- [ ] Estimate run time and storage from the pilot, including setup and task generation. Reduce scope and label an underpowered pilot explicitly if necessary.
- [ ] Timestamp the plan and manifest before opening held-out results. Publish deviations, failures and reproducible commands alongside the analysis.
