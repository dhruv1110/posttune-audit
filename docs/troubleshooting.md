---
description: Reproduce a missing chat template, an invalid stop token and a changed tool example. Learn which settings to inspect before replacing a model.
---

# Why did my converted model behave differently?

Start with the file settings. These exercises reproduce three packaging differences without running model weights. Testing an actual symptom also requires the app and model that produced it.

## 1. My app can't find the chat template

A **chat template** tells the app how to label each speaker. Run these commands in the same terminal after [installation](getting-started/installation.md). Choose a new folder name if you already have `fixtures`.

```bash
posttune-audit demo --out fixtures
posttune-audit check-template --base fixtures --gguf fixtures/missing.gguf
```

**Expect REVIEW.** The original has a template and the export has none. Your app may already supply one.

**What to do** — Check your app's chosen chat format. Ask the publisher which template they used for the original model. If you control the export, restore the intended template, rerun the check and test a short conversation in the app. Avoid replacing a deliberate override without testing it.

## 2. A reply keeps going after it should stop

A **stop token** is a marker that can end a reply. Test an invalid marker with the folder from exercise 1.

```bash
posttune-audit check-template --base fixtures --gguf fixtures/bad-token.gguf
```

**Expect FAIL and exit 1.** The file asks for token 99, but contains just two tokens numbered 0 and 1. This is a deliberate failure in a synthetic example.

**What to do** — Verify the tokenizer, the model's mapping between text and token numbers. Re-export with the correct mapping. Compare with a file that declares a valid marker.

```bash
posttune-audit check-template --base fixtures --gguf fixtures/unchanged.gguf
```

**Expect MATCH.** If a real chat still runs on, compare the app's stop settings with the source. Reaching a length limit alone cannot establish a repetition loop.

## 3. My app stopped receiving valid tool calls

A tool call is a structured request the model sends to your app, such as a request for a weather lookup. The following example checks a real public model online.

```bash
posttune-audit check-template --example
```

**Expect REVIEW.** A tool-call example in the converted file uses double braces. This is a reason to test the app. The check itself never runs a tool.

**What to do** — With tool execution disabled, try the same request and tool definition in your app with the source format and the exported format. Keep the model and generation settings fixed. Compare the requested tool name and arguments. If the app sends the same prompt in both cases, investigate its parser and the model's generated answer.

If you have a [saved reference and trusted local export](getting-started/model-checks.md), you can also run the following.

```bash
posttune-audit check --reference .posttune/source --target ./q4.gguf --generate
```

This separate test checks 14 structured answers, including six tool calls, using the original prompt format. It cannot establish how your app formats requests.

## What to share when asking for help

Include the package version, public file and source versions, relevant setting, and expected behavior. Remove private paths, prompts, access tokens and any sensitive excerpts. [Report a reproducible issue](https://github.com/dhruv1110/posttune-audit/issues).
