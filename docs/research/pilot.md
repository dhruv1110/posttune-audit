# What we tested in the development preview

These are engineering checks on one machine. They establish which commands worked and what the outputs mean. They do not estimate the frequency of defects in public models.

## Time to first result

We installed the local preview wheel with pip's download cache disabled in a new Python 3.12.16 environment on an Apple M5 Max running macOS 26.6. We ran the README's pinned Qwen2.5 1.5B Q4 check with `--json` six times over a live internet connection. Each invocation started a new process. Network speed and upstream caches were uncontrolled.

| Step | Elapsed time |
|---|---:|
| Install the wheel and fetch dependencies | 4.236 s |
| First remote check, including startup | 1.666 s |
| Five further checks, median | 0.895 s |
| Five further checks, range | 0.853–1.197 s |

The checker consumed 5,986,753 response bytes per check. This counts application reads, excluding transport overhead and any data buffered by the network stack. The timings exclude creation of the Python environment and building the wheel. They describe a single session before the additional stop settings appeared in the output.

## Public files

We selected three single-file conversions (Q4_K_M, Q5_K_M and Q8_0) for each of four source models. The sample contains four related groups of files. Use the pinned list in `examples/pilot-sample.json` to repeat the checks.

| Source | Files | Result | First finding |
|---|---:|---|---|
| Qwen2.5 0.5B Instruct | 3 | REVIEW | Template text differs in a tool-call example |
| Qwen2.5 1.5B Instruct | 3 | REVIEW | Same difference |
| SmolLM2 360M Instruct | 3 | MATCH | Automatic start and end token insertion unchecked |
| SmolLM2 1.7B Instruct | 3 | MATCH | Same limitation |

All 12 headers could be read. No runtime failures were confirmed by these checks. The first pilot treated an undeclared optional field as a difference. After we corrected that behavior, we reran the same sample. The table shows the second run. A third pass reproduced all 12 statuses and header hashes after we added clearer reporting for extra stop tokens. All six Qwen files had an additional source stop ID to verify in the server. Reserve different files for future evaluation.

Across those 12 requests, the median time inside the checker was 0.635 seconds, ranging from 0.536 to 0.769 seconds. It consumed about 1.85 to 5.99 MB of response data per check. Measurements exclude installation, process startup and network overhead. Network and cache conditions will vary.

```bash
python scripts/field_pilot.py examples/pilot-sample.json > results.jsonl
```

Use `python scripts/field_pilot.py --select new-sample.json` to resolve a new list before a future exploratory run. Inspect the file names before running it.

## Pipeline control

We used Qwen2.5-7B-Instruct at `a09a35458c702b33eeacc393d103063234e8bc28` on Apple Silicon, Transformers 5.27.1, PyTorch 2.15.0, PEFT 0.22.0 and llama-cpp-python 0.3.38. The [validation report](parity_results.md) lists the exact export checksums and the original conversion process.

A rank-one LoRA adapter with a zero output matrix deliberately leaves the model unchanged. The base, active adapter and fresh merge produced byte-identical prediction files on all 64 prompts and 1,374 answer positions. This is a negative control. The Q4 file was a separate conversion of the base model. We have not established how well the workflow locates faults in trained adapters.

```bash
python scripts/zero_adapter.py .posttune/zero-adapter
posttune-audit run \
  --base Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28 \
  --adapter .posttune/zero-adapter --dtype bfloat16 --device mps \
  --target .posttune/gate0_spike/ggufs/qwen2.5-7b-instruct-q4_k_m.gguf \
  --out .posttune/control --generate --json
```

This example needs both model extras, a fresh output folder and the local Q4 file. The original run used cached weights with `--offline`. Use a supported device on other machines.

We repeated this control with version `0.1.0a1`, cached weights and the same Q4 file. The full process took 45.62 seconds on the M5 Max. macOS `/usr/bin/time -l` reported a peak memory footprint of 17,792,436,384 bytes for the process. This figure covers all stages and generation on one machine. It is not a per-model memory requirement. The first three prediction files were byte-identical. The source bundle used 44,832 bytes for predictions, 1,130 for the manifest and 29,150 for the scoring inputs. The corresponding Q4 files used 41,320, 1,120 and 33,099 bytes.

## Prediction and generation checks

Jensen–Shannon divergence (JSD) measures differences in next-token predictions. Wider ranges reflect uncertainty from omitted tokens. Each row compares the original 16-bit Hugging Face checkpoint with a different llama.cpp file. Changing engines and weight precision together limits what can be attributed to compression.

| GGUF file | Size in decimal GB | Mean live JSD range |
|---|---:|---:|
| Q4_K_M | 4.68 | 0.006792–0.006876 |
| Q5_K_M | 5.44 | 0.005164–0.005247 |
| Q8_0 | 8.10 | 0.003917–0.003998 |

For five repeated Q4 passes, every pair's mean JSD range was 0 to 0.0000733. One answer position reached the 512-token storage limit. A separate Q4 generation run produced 14 of 14 schema-valid JSON answers, including six of six expected tool names and argument sets. No answer hit the 128-token limit. These prompts use the source model's formatting. They do not test the server's native chat handling, real tools or general model quality.

See [model commands](../getting-started/model-checks.md) for how to reproduce a comparison and [study plans](studies/study1_preregistration.md) for work that remains.
