"""Compare predictions on fixed inputs and test generated answers separately."""

from __future__ import annotations

import json
import math
import time
from itertools import combinations
from pathlib import Path
from statistics import median

import jsonschema
import numpy as np

from . import (
    DivergenceSummary,
    StageName,
    candidate_ids_from_snapshot,
    compare_live,
    compare_snapshots,
    load_suite,
)
from .adapters.llamacpp import LlamaCppAdapter
from .core.gguf_header import Inconclusive
from .core.snapshot import sha256_file
from .core.sources import Sources
from .reference import Inputs, check_output, digest, identity_of, load_bundle, store
from .templates import Report, compare_settings


def measurements(summary: DivergenceSummary) -> Report:
    return {
        "mode": summary.mode,
        "positions": summary.num_positions,
        "jsd": [summary.jsd_lower_mean, summary.jsd_upper_mean],
        "tvd": [summary.tvd_lower_mean, summary.tvd_upper_mean],
        "jsd_width_p95": summary.jsd_width_p95,
        "kld_direction": "reference_to_target",
        "kld_lower": summary.kld_lower_mean
        if math.isfinite(summary.kld_lower_mean)
        else "infinite",
    }


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number {value}")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Ambiguous JSON with duplicate fields.")
    return result


def answers(adapter: LlamaCppAdapter, inputs: Inputs) -> Report:
    """Use source token IDs directly. Never call tools or render the export template."""
    cases = []
    for item, prompt in zip(load_suite(), inputs.prompts, strict=True):
        if item.json_schema is None:
            continue
        adapter.llm.reset()
        choice = adapter.llm.create_completion(
            prompt=prompt, max_tokens=128, temperature=0.0, repeat_penalty=1.0, seed=42
        )["choices"][0]
        try:
            payload = json.loads(
                choice["text"], parse_constant=_reject_constant, object_pairs_hook=_unique_fields
            )
            jsonschema.validate(payload, item.json_schema)
            valid = True
        except (ValueError, RecursionError, jsonschema.ValidationError):
            valid = False
        tool = None
        if item.expected_tool_call is not None:
            tool = valid and payload == item.expected_tool_call
        cases.append(
            {"id": item.id, "valid": valid, "correct_call": tool, "finish": choice["finish_reason"]}
        )
    return {
        "cases": cases,
        "max_tokens": 128,
        "temperature": 0,
        "seed": 42,
        "valid_json": sum(c["valid"] for c in cases),
        "total": len(cases),
        "correct_calls": sum(c["correct_call"] is True for c in cases),
        "calls": sum(c["correct_call"] is not None for c in cases),
        "length_limit": sum(c["finish"] == "length" for c in cases),
    }


def compare_files(left: Path, right: Path) -> Report:
    a, ma, ia = load_bundle(left)
    b, mb, ib = load_bundle(right)
    ma.check_comparable(mb)
    if ia != ib:
        raise Inconclusive("Stored scoring inputs differ.")
    return {**measurements(compare_snapshots(a, b)), "from": ma.stage.value, "to": mb.stage.value}


def audit(
    reference: Path,
    target: Path,
    *,
    out: Path | None = None,
    generate: bool = False,
    repeats: int = 1,
    cpu: bool = False,
) -> Report:
    started = time.monotonic()
    if out:
        check_output(out)
    snapshot, manifest, inputs = load_bundle(reference)
    header = Sources().header(str(target))
    settings = compare_settings(inputs.settings, header)
    result: Report = {
        "target": target.name,
        "bytes": target.stat().st_size,
        "template": settings,
        "reference": manifest.artifact_sha256,
        "stage": manifest.stage.value,
        "source": f"{manifest.base_repo_id}@{manifest.base_revision_sha}",
        "native_rendering": False,
        "generation": None,
        "peak_memory_bytes": None,
        "coverage": "TEMPLATE-ONLY",
        "status": "INCONCLUSIVE",
        "exit_code": 3,
    }
    if (
        len(header.tokens) != inputs.output_size
        or inputs.vocabulary_size > len(header.tokens)
        or digest(header.tokens[: inputs.vocabulary_size]) != inputs.vocabulary_hash
    ):
        result["message"] = "Vocabulary mismatch. Check the source revision and tokenizer."
        return result
    if any(f["status"] == "FAIL" for f in settings["findings"]):
        result["message"] = "Invalid token metadata. Verify the export before loading."
        return result
    ctx = max(
        512,
        max(len(p) + max(128, len(t)) for p, t in zip(inputs.prompts, inputs.targets, strict=True)),
    )
    adapter = LlamaCppAdapter(target, n_ctx=ctx, n_gpu_layers=0 if cpu else -1)
    try:
        scores, live = adapter.score_pair(
            inputs.prompts, inputs.targets, candidate_ids_from_snapshot(snapshot)
        )
        meta = adapter.get_metadata()
        runs = [scores]
        for _ in range(repeats - 1):
            runs.append(adapter.score_teacher_forced(inputs.prompts, inputs.targets))
        if generate:
            result["generation"] = answers(adapter, inputs)
    finally:
        adapter.close()
    offline = compare_snapshots(snapshot, scores)
    stats = measurements(compare_live(snapshot, live))
    repeat_stats = [compare_snapshots(a, b) for a, b in combinations(runs, 2)]
    spread = None
    if repeat_stats:
        spread = {
            key: {"median": median(values), "max": max(values)}
            for key, values in (
                ("jsd_lower", [s.jsd_lower_mean for s in repeat_stats]),
                ("jsd_upper", [s.jsd_upper_mean for s in repeat_stats]),
                ("tvd_lower", [s.tvd_lower_mean for s in repeat_stats]),
                ("tvd_upper", [s.tvd_upper_mean for s in repeat_stats]),
            )
        }
    k = np.diff(scores.pos_offsets)
    result.update(
        coverage="FULL",
        status="MEASURED",
        exit_code=settings["exit_code"],
        measurement="Combined export and runtime change",
        live=stats,
        offline=measurements(offline),
        top1_flip=offline.top1_flip_rate,
        repeats=repeats,
        repeat_spread=spread,
        cap_hits=int(np.sum(k == 512)),
        mean_tail=float(np.mean(scores.tail_masses)),
        target_sha256=sha256_file(target),
        runtime=meta.runtime_versions,
        device=meta.device_class,
        precision=meta.dtype,
        context=ctx,
        batch_size=1,
        file_type=header.metadata.get("general.file_type"),
        elapsed_seconds=round(time.monotonic() - started, 3),
    )
    if out:
        store(out, scores, inputs, meta, identity_of(manifest), StageName.QUANT, result)
        result["file_sizes_bytes"] = {
            "quant": {
                suffix: Path(f"{out}.{suffix}").stat().st_size
                for suffix in ("safetensors", "manifest.json", "inputs.json")
            }
        }
    return result
