# Check a release

New here? [Try an example](first-check.md) or [reproduce three common problems](../troubleshooting.md) first.

Start with an export you trust and the source configuration it was intended to match. A fine-tune may have a different template from its parent model.

```bash
posttune-audit check-template --base ./source-config --gguf ./model.gguf
posttune-audit check-template --base ./source-config --gguf ./model.gguf --strict --json > check.json
```

The source directory can contain `tokenizer_config.json`, `config.json`, `generation_config.json` and `chat_template.jinja`. A standalone template takes precedence. Use one template and a known end-of-sequence (EOS) token. Check the beginning-of-sequence (BOS) token and automatic insertion if declared. The report shows source stop settings where known. Extra server stop strings cannot be checked from a GGUF header.

For public Hugging Face models, [paste the source and file links](first-check.md#check-your-own-file). For a fixed version use `--base owner/model@revision` and `--gguf hf://owner/repo@revision/file.gguf`. Revisions default to the main branch. For a repeatable check use the exact commits in the output. For local paths, prefix relative directories with `./` to distinguish them from Hub names.

## In a publishing workflow

Start on an export you already trust. Check any intentional formatting change before you enable `--strict`. It returns an error for every REVIEW, including differences you intended.

After installing this package, run these steps in the same GitHub Actions job that produces the GGUF. The example uses local inputs. Only upload reports for files and settings you are comfortable sharing with people who can read your workflow artifacts.

```yaml
- name: Check model packaging
  run: |
    posttune-audit check-template --strict --json \
      --base ./source-config --gguf ./model.gguf > check.json
- name: Keep the report even if a check fails
  if: always()
  uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9
  with:
    name: model-settings
    path: check.json
    retention-days: 7
```

For a self-contained test, run `posttune-audit demo --out fixtures` and use `--base fixtures --gguf fixtures/unchanged.gguf`. The demo files contain metadata only. Never run them as models.

The project's build workflow saves a `demo-review` report for a missing template. Reproduce it locally with `posttune-audit check-template --base fixtures --gguf fixtures/missing.gguf --json`. Expect `template.review`. Add `--strict` to see a failing release check. The generated paths and timing depend on the machine.

| Exit | Interpretation |
|---|---|
| 0 | Required settings match, or a review finding was allowed by the default policy |
| 1 | Invalid token ID, difference under strict policy, or operational failure. Read the status |
| 2 | Incorrect command arguments |
| 3 | The required evidence is incomplete or the format is unsupported |

An inconclusive required check takes precedence. JSON schema version 1 includes the input identifiers, tool version, findings with stable codes, status, unchecked fields, coverage, timing, bytes consumed and a repeat command. The header checksum identifies only metadata. A partial read cannot authenticate the weights. Review paths, template excerpts and identifiers before sharing a report.

## Troubleshooting

- **Unexpected repetition** — Compare the intended EOS and end-of-turn markers with server stop settings. Run a short conversation with the source and the export using the same prompts. A token limit alone does not prove a loop.
- **Different template** — Check the first changed text with the publisher. Extra instructions can be intentional. If the server overrides the file, inspect the effective configuration separately.
- **Invalid JSON or tool calls** — Check the formatting around the tool example and the server's stopping rules. Repeat the same request with the original and exported formats. The optional generation check uses the source format, so it cannot catch every server formatting problem.
- **Unchecked insertion flag** — One or both files omit the setting. Verify the runtime default before changing a model.
- **Remote check is inconclusive** — Use an accessible public revision or a local copy. Single-file little-endian GGUF v3 is supported. The reader caps metadata at 16 MiB and individual Hub configuration responses at 2 MiB. It stops on an ignored range request. Remote reads use a 12-second network timeout, one connection retry and a 60-second elapsed budget checked between reads.
- **File is split** — Supply a merged copy or use a single-file export. The checker never merges, patches or downloads a full model automatically.

The checker compares declared values and literal template text, including whitespace. It does not run downloaded templates, validate every template branch, certify safety or diagnose a specific serving engine.
