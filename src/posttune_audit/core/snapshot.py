"""CSR-packed safetensors float32 + JSON sidecar snapshot serialization and suite loading."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

from posttune_audit.core.schemas import (
    KSummary,
    SnapshotManifest,
    StageLogprobs,
    SuiteItem,
    TailMassSummary,
)
from posttune_audit.data import get_builtin_suite_path


def load_suite(source: str | Path = "builtin_fast_v1") -> list[SuiteItem]:
    """Load and validate a diagnostic or custom domain_suite JSONL file."""
    path = Path(source)
    if not path.exists():
        candidate = get_builtin_suite_path(str(source))
        if candidate.exists():
            path = candidate
        else:
            raise FileNotFoundError(f"Diagnostic suite not found: {source!r}")

    items: list[SuiteItem] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            data = json.loads(line)
            item = SuiteItem.model_validate(data)
            if item.id in seen_ids:
                raise ValueError(f"Duplicate suite item id {item.id!r} at line {line_no}.")
            seen_ids.add(item.id)
            items.append(item)

    if not items:
        raise ValueError(f"Diagnostic suite {path} is empty.")
    return items


def _stable_log_softmax(logits_1d: np.ndarray) -> np.ndarray:
    """Compute numerically stable natural log-softmax in float64."""
    x = np.asarray(logits_1d, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("logits_1d must be a non-empty 1D array.")
    max_val = float(np.max(x))
    shifted = x - max_val
    lse = max_val + float(np.log(np.sum(np.exp(shifted))))
    return x - lse


def pack_adaptive_top_k(
    logits_per_prompt: Sequence[np.ndarray],
    mass_threshold: float = 0.999,
    k_max: int = 512,
    elapsed_sec: float = 0.0,
) -> StageLogprobs:
    """Pack per-prompt target logits [T_i, V] into CSR adaptive top-k StageLogprobs.

    At each position t, retains the smallest top-k_t subset covering >= mass_threshold
    probability mass (clamped to 1 <= k_t <= min(k_max, V)) with exact residual tail mass.
    """
    if not logits_per_prompt:
        raise ValueError("logits_per_prompt must be non-empty.")
    if not (0.0 < mass_threshold <= 1.0):
        raise ValueError("mass_threshold must lie in (0.0, 1.0].")
    if k_max < 1 or k_max > 512:
        raise ValueError("k_max must lie in [1, 512].")

    token_id_chunks: list[np.ndarray] = []
    logprob_chunks: list[np.ndarray] = []
    pos_offsets: list[int] = [0]
    prompt_offsets: list[int] = [0]
    tail_masses: list[float] = []

    running_entries = 0
    running_positions = 0

    for prompt_logits in logits_per_prompt:
        arr = np.asarray(prompt_logits)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Expected 2D logits [T_i, V], got shape {arr.shape}.")
        num_pos, vocab_size = arr.shape
        limit = min(k_max, vocab_size)

        for pos_idx in range(num_pos):
            lp64 = _stable_log_softmax(arr[pos_idx])
            if limit < vocab_size:
                part_idx = np.argpartition(-lp64, limit - 1)[:limit]
            else:
                part_idx = np.arange(vocab_size, dtype=np.int64)

            # Deterministic sort: descending logprob, ascending token_id on ties.
            order = np.lexsort((part_idx, -lp64[part_idx]))
            top_ids = part_idx[order]
            top_lp64 = lp64[top_ids]

            probs = np.exp(top_lp64)
            cumsum = np.cumsum(probs, dtype=np.float64)
            hit = np.flatnonzero(cumsum >= mass_threshold)
            k_t = int(hit[0]) + 1 if hit.size > 0 else limit
            k_t = max(1, min(k_t, limit))

            kept_ids = top_ids[:k_t].astype(np.int32)
            kept_lp32 = top_lp64[:k_t].astype(np.float32)
            # Compute exact complement mass directly from excluded vocabulary tokens in float64
            # to avoid catastrophic cancellation (1.0 - sum_kept == 0.0) on ultra-peaked logits.
            if k_t < vocab_size:
                comp_mask = np.ones(vocab_size, dtype=bool)
                comp_mask[kept_ids] = False
                tail = float(np.clip(np.sum(np.exp(lp64[comp_mask]), dtype=np.float64), 0.0, 1.0))
            else:
                tail = 0.0

            token_id_chunks.append(kept_ids)
            logprob_chunks.append(kept_lp32)
            tail_masses.append(tail)

            running_entries += k_t
            pos_offsets.append(running_entries)

        running_positions += num_pos
        prompt_offsets.append(running_positions)

    return StageLogprobs(
        token_ids=np.concatenate(token_id_chunks),
        logprobs=np.concatenate(logprob_chunks),
        pos_offsets=np.asarray(pos_offsets, dtype=np.int32),
        prompt_offsets=np.asarray(prompt_offsets, dtype=np.int32),
        tail_masses=np.asarray(tail_masses, dtype=np.float32),
        elapsed_sec=float(elapsed_sec),
    )


def extract_at_candidate_ids(
    logits_per_prompt: Sequence[np.ndarray],
    candidate_ids_per_pos: Sequence[np.ndarray],
    elapsed_sec: float = 0.0,
) -> StageLogprobs:
    """Evaluate exact float32 logprobs at pre-specified candidate token IDs (Live Audit Mode)."""
    if not logits_per_prompt:
        raise ValueError("logits_per_prompt must be non-empty.")

    total_pos = sum(int(np.asarray(x).shape[0]) for x in logits_per_prompt)
    if len(candidate_ids_per_pos) != total_pos:
        raise ValueError(
            f"candidate_ids_per_pos length ({len(candidate_ids_per_pos)}) "
            f"!= total positions ({total_pos})."
        )

    token_id_chunks: list[np.ndarray] = []
    logprob_chunks: list[np.ndarray] = []
    pos_offsets: list[int] = [0]
    prompt_offsets: list[int] = [0]
    tail_masses: list[float] = []

    running_entries = 0
    global_pos = 0

    for prompt_logits in logits_per_prompt:
        arr = np.asarray(prompt_logits)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ValueError(f"Expected 2D logits [T_i, V], got shape {arr.shape}.")
        num_pos, vocab_size = arr.shape

        for pos_idx in range(num_pos):
            cand_ids = np.asarray(candidate_ids_per_pos[global_pos], dtype=np.int32)
            if cand_ids.ndim != 1 or cand_ids.size < 1:
                raise ValueError(f"Position {global_pos} has empty candidate_ids.")
            if int(np.min(cand_ids)) < 0 or int(np.max(cand_ids)) >= vocab_size:
                raise ValueError(
                    f"Candidate token ID out of vocab bounds [0, {vocab_size}) at pos {global_pos}."
                )

            lp64 = _stable_log_softmax(arr[pos_idx])
            sel_lp32 = lp64[cand_ids].astype(np.float32)
            # Sum complement directly in float64 to avoid 1.0 - sum cancellation near 1.0.
            if cand_ids.size < vocab_size:
                comp_mask = np.ones(vocab_size, dtype=bool)
                comp_mask[cand_ids] = False
                q_tail = float(
                    np.clip(np.sum(np.exp(lp64[comp_mask]), dtype=np.float64), 0.0, 1.0)
                )
            else:
                q_tail = 0.0

            token_id_chunks.append(cand_ids)
            logprob_chunks.append(sel_lp32)
            tail_masses.append(q_tail)

            running_entries += int(cand_ids.size)
            pos_offsets.append(running_entries)
            global_pos += 1

        prompt_offsets.append(global_pos)

    return StageLogprobs(
        token_ids=np.concatenate(token_id_chunks),
        logprobs=np.concatenate(logprob_chunks),
        pos_offsets=np.asarray(pos_offsets, dtype=np.int32),
        prompt_offsets=np.asarray(prompt_offsets, dtype=np.int32),
        tail_masses=np.asarray(tail_masses, dtype=np.float32),
        elapsed_sec=float(elapsed_sec),
    )


def candidate_ids_from_snapshot(snapshot: StageLogprobs) -> list[np.ndarray]:
    """Extract per-position candidate token_id arrays from a reference StageLogprobs."""
    offsets = snapshot.pos_offsets
    return [
        snapshot.token_ids[int(offsets[i]) : int(offsets[i + 1])]
        for i in range(offsets.shape[0] - 1)
    ]


def summarize_stage_logprobs(logprobs: StageLogprobs) -> tuple[KSummary, TailMassSummary]:
    """Compute KSummary and TailMassSummary for a StageLogprobs payload."""
    ks = np.diff(logprobs.pos_offsets)
    tails = logprobs.tail_masses.astype(np.float64)
    k_summary = KSummary(
        min=int(np.min(ks)),
        mean=float(np.mean(ks)),
        p95=float(np.percentile(ks, 95)),
        max=int(np.max(ks)),
    )
    tail_summary = TailMassSummary(
        min=float(np.min(tails)),
        mean=float(np.mean(tails)),
        p95=float(np.percentile(tails, 95)),
        max=float(np.max(tails)),
    )
    return k_summary, tail_summary


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_snapshot_paths(path: Path) -> tuple[Path, Path]:
    """Resolve (<prefix>.safetensors, <prefix>.manifest.json) from prefix or either file."""
    path_str = str(path)
    if path_str.endswith(".safetensors"):
        prefix = path_str[: -len(".safetensors")]
    elif path_str.endswith(".manifest.json"):
        prefix = path_str[: -len(".manifest.json")]
    else:
        prefix = path_str
    return Path(f"{prefix}.safetensors"), Path(f"{prefix}.manifest.json")


def save_snapshot(
    logprobs: StageLogprobs,
    manifest_fields: dict[str, Any],
    out_prefix: Path,
) -> tuple[Path, Path]:
    """Serialize StageLogprobs to CSR safetensors + SHA-256-verified JSON manifest sidecar."""
    safetensors_path, manifest_path = _resolve_snapshot_paths(out_prefix)
    safetensors_path.parent.mkdir(parents=True, exist_ok=True)

    tensors = {
        "token_ids": np.ascontiguousarray(logprobs.token_ids, dtype=np.int32),
        "logprobs": np.ascontiguousarray(logprobs.logprobs, dtype=np.float32),
        "pos_offsets": np.ascontiguousarray(logprobs.pos_offsets, dtype=np.int32),
        "prompt_offsets": np.ascontiguousarray(logprobs.prompt_offsets, dtype=np.int32),
        "tail_masses": np.ascontiguousarray(logprobs.tail_masses, dtype=np.float32),
    }
    save_file(tensors, str(safetensors_path))
    digest = sha256_file(safetensors_path)

    k_summary, tail_summary = summarize_stage_logprobs(logprobs)
    full_manifest_data = {
        **manifest_fields,
        "num_prompts": int(logprobs.prompt_offsets.shape[0] - 1),
        "num_positions": int(logprobs.tail_masses.shape[0]),
        "k_summary": k_summary,
        "tail_mass_summary": tail_summary,
        "artifact_sha256": digest,
    }
    manifest = SnapshotManifest.model_validate(full_manifest_data)
    manifest_path.write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return safetensors_path, manifest_path


def load_snapshot(path: Path) -> tuple[StageLogprobs, SnapshotManifest]:
    """Load and SHA-256-verify a Snapshot Schema v1 pair from disk."""
    safetensors_path, manifest_path = _resolve_snapshot_paths(path)
    if not safetensors_path.exists():
        raise FileNotFoundError(f"Snapshot tensor file not found: {safetensors_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Snapshot manifest file not found: {manifest_path}")

    manifest = SnapshotManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(safetensors_path)
    if actual_sha != manifest.artifact_sha256:
        raise ValueError(
            f"Snapshot artifact SHA-256 mismatch for {safetensors_path}: "
            f"expected {manifest.artifact_sha256}, got {actual_sha}"
        )

    tensors = load_file(str(safetensors_path))
    logprobs = StageLogprobs(
        token_ids=tensors["token_ids"],
        logprobs=tensors["logprobs"],
        pos_offsets=tensors["pos_offsets"],
        prompt_offsets=tensors["prompt_offsets"],
        tail_masses=tensors["tail_masses"],
        elapsed_sec=0.0,
    )
    if logprobs.tail_masses.shape[0] != manifest.num_positions:
        raise ValueError("Manifest num_positions does not match tensor tail_masses length.")
    if logprobs.prompt_offsets.shape[0] - 1 != manifest.num_prompts:
        raise ValueError("Manifest num_prompts does not match tensor prompt_offsets length.")

    return logprobs, manifest
