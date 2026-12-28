# Study 2 · Public model exports

**Draft protocol.** The [12-file metadata pilot](../pilot.md) informed the checker and is excluded from this study. The confirmatory sample has not been collected.

## Question

Which packaging differences occur in this sample of public releases? Which differences coincide with reproducible failures? How often can a user complete a useful check without loading the full model?

## Sampling

Target 60 distinct public exports across at least four model families, with 30 conversions of unchanged models and 30 exports of fine-tuned checkpoints. Use single-file GGUF releases up to 12 GB for the first study. Record runtime-specific packaging separately if supported. Treat the fine-tuned checkpoint as the intended source wherever available.

Freeze a dated popularity-ranked list within each group, including publisher, family, size, precision, repository, commit, file and upstream revision. Verify terms of use before including a file. Deduplicate using published file digests where available. Document uncertain duplicates, unavailable sources, missing metadata, access limits and unsupported formats. Record a full-file checksum only when actually verified. A header checksum identifies metadata alone.

Choose a balanced subset of up to 20 for live scoring before seeing checker results. Include cases regardless of the expected outcome. Use a fixed random seed of 20260201 within each group. Do not silently replace files that fail to load.

## Measurements

1. Record status, coverage, unchecked settings, bytes transferred, elapsed time and any operational errors. A changed template is a review item until independently assessed.
2. For the selected subset, check actual vocabulary compatibility and score identical token sequences. Report bounds, five-run variation and the percentage of positions with a changed top prediction. Label changes across engines as combined export and runtime changes.
3. Compare generated structured answers, correct arguments and stopping behavior under fixed settings. Test both the intended checkpoint and the export before claiming an accuracy loss. Record any untested settings. Test native rendering separately on the specified engine when available.
4. Compare with metadata-only screening and perplexity on the same eligible cases. Attempt a controlled reproduction with exactly one changed setting. Classify confirmed problems, intentional changes, false alarms and unresolved cases separately. Missing intermediate weights preclude claims about merge or adapter causation.

## Reporting and resource limits

Report counts and denominators by family, publisher and source group. Treat related conversions as dependent. Use descriptive results for small groups. Predefine any paired tests and corrections for multiple comparisons before collection. Do not generalize this popularity-selected sample to all public models.

Estimate transfer, disk and inference time using a small pilot first. Download one approved model at a time and retain checksums and reports. Exclude private data from shared materials. Confirm ordinary defects with maintainers before public attribution. Use a private disclosure channel for suspected security issues.

- [ ] Freeze the complete and live subsets, exclusions, compute ceiling and stopping rules.
- [ ] Timestamp the plan, software commit, comparison rules and benchmark versions before collection.
- [ ] Publish a reproducible summary including failures, missing evidence and departures from the plan.
