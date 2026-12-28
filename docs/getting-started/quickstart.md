# Use Python

## Check an export offline

After [installation](installation.md), run this example in Python. It writes four tiny example files to a temporary directory and checks the one with a missing chat format. No model is loaded.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from posttune_audit.demo import demo_files
from posttune_audit.templates import check_template

with TemporaryDirectory() as tmp:
    folder = Path(tmp) / "example"
    demo_files(folder)
    report = check_template(str(folder), str(folder / "missing.gguf"))

print(report["status"])
for finding in report["findings"]:
    if finding["next_step"]:
        print(finding["next_step"])
```

Expect **REVIEW** and a suggestion to check whether your app supplies a template. For your own files, pass a source folder and a GGUF path to `check_template`. The same function accepts the two public links from the [five-minute guide](first-check.md#check-your-own-file).

## Explore saved predictions

The following lower-level example uses random numbers for one simulated prompt. A snapshot keeps likely next tokens at each position and stores the combined probability of the rest. Comparing snapshots gives a range for how much the distributions changed. [Read the measurements](results.md) before interpreting the output.

```python
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from posttune_audit import (
    StageName,
    __version__,
    candidate_ids_from_snapshot,
    compare_live,
    compare_snapshots,
    extract_at_candidate_ids,
    load_snapshot,
    pack_adaptive_top_k,
    save_snapshot,
)

# Simulate two sets of model scores for 12 positions and 2,000 possible tokens.
rng = np.random.default_rng(42)
base_logits = [rng.normal(0.0, 3.0, size=(12, 2000)).astype(np.float32)]
quant_logits = [base_logits[0] + rng.normal(0.0, 0.25, size=(12, 2000)).astype(np.float32)]

# Keep up to 512 tokens per position, aiming to cover 99.9% of the probability.
snap_base = pack_adaptive_top_k(base_logits, mass_threshold=0.999, k_max=512)
snap_quant = pack_adaptive_top_k(quant_logits, mass_threshold=0.999, k_max=512)

# Save the predictions with fictional labels to keep them separate from real results.
common_meta = {
    "base_repo_id": "demo/random-scores",
    "base_revision_sha": "0" * 40,
    "tokenizer_hash": "0" * 64,
    "suite_id": "synthetic_one_prompt",
    "suite_version": "1.0.0",
    "suite_hash": "0" * 64,
    "runtime_versions": {"demo": "1.0"},
    "device_class": "cpu",
    "package_version": __version__,
    "created_at": datetime.now(timezone.utc),
}

out_dir = Path(".posttune/quickstart_demo")
save_snapshot(snap_base, {**common_meta, "stage": StageName.BASE, "dtype": "simulated"}, out_dir / "stage0_base")
save_snapshot(snap_quant, {**common_meta, "stage": StageName.QUANT, "dtype": "simulated"}, out_dir / "stage3_quant")

# Compare the saved choices shared by both snapshots.
loaded_a, manifest_a = load_snapshot(out_dir / "stage0_base")
loaded_b, manifest_b = load_snapshot(out_dir / "stage3_quant")
manifest_a.check_comparable(manifest_b)
offline = compare_snapshots(loaded_a, loaded_b)

# Compare the second set of scores at the choices kept by the first.
live_quant = extract_at_candidate_ids(quant_logits, candidate_ids_from_snapshot(snap_base))
live = compare_live(snap_base, live_quant)

print(f"Offline JSD interval: [{offline.jsd_lower_mean:.6f}, {offline.jsd_upper_mean:.6f}] nats")
print(f"Live    JSD interval: [{live.jsd_lower_mean:.6f}, {live.jsd_upper_mean:.6f}] nats (width={live.jsd_width_mean:.2e})")
print(f"KLD lower bound:      {live.kld_lower_mean:.6f} nats | Top-1 flip rate: {live.top1_flip_rate:.2%}")
```

---

## Inspect those files in a terminal

From the same directory, run the following commands. These synthetic snapshots have only two files each. The comparison flags them as older snapshots because they lack saved prompt inputs.

```bash
posttune-audit inspect .posttune/quickstart_demo/stage0_base
posttune-audit diff .posttune/quickstart_demo/stage0_base .posttune/quickstart_demo/stage3_quant
```

## Work with real models

Use the [model comparison guide](model-checks.md) for a full example with a fixed model revision, vocabulary checks and saved inputs. For research, the [validation script](https://github.com/dhruv1110/posttune-audit/blob/56d51485143724e4a3f3c0ecf9b41e89e3c940b5/scripts/run_parity_spike.py) compares several conversions against scores calculated over the entire vocabulary.
