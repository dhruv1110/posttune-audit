# What each comparison can tell you

The four saved stages share source token IDs and identical answer prefixes. A step can change predictions for several reasons. Use a matched control before assigning a cause.

| Stage | What runs | How to interpret a difference |
|---|---|---|
| Base | Original Transformers checkpoint at a recorded revision and precision | Establish the starting point |
| Adapter | Same model with standard LoRA updates applied at inference time | Changes may be intentional. Measure task gains and retained skills separately |
| Merged | Fresh merge using PEFT's safe merge check | Compare with the active adapter to measure rounding or merge differences |
| Export | User-supplied GGUF in llama.cpp | Changes include conversion, runtime and numerical precision |

The version 1 manifest uses the existing `naive` label for direct adapter merging. The companion file records the adapter and configuration checksums. No new merged model weights are written. A user-supplied export cannot be linked to the merge from its vocabulary alone.

## Controls

- Use the same engine and a higher-precision conversion of the same weights to isolate quantization. Keep all settings and prompt IDs fixed.
- Compare declared template settings separately. Bypassing a renderer does not test the way it formats messages in an application.
- Repeat the same scoring job at least five times when studying run-to-run variation. Record the device, precision, batch size, runtime versions and observed spread. Do not subtract a fixed correction.
- Compare generated answers independently. A predicted stop-token probability does not establish that generation stops.
- Do not add the step scores together. Merging and compression can interact.

## Current limits

`run` supports standard LoRA on a floating-point base. It does not reconstruct low-precision training, support DoRA conversion, compare alternative merge paths, or certify the original training settings. A future comparison of merge order would need both a quantized merged model and a matched quantized base with a runtime adapter.

[Run the commands](../getting-started/model-checks.md) · [Inspect the control](../research/pilot.md)
