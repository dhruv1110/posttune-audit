"""Unit tests for Snapshot Schema v1 contracts and CSR tensor invariants."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from posttune_audit.core.schemas import (
    ChatMessage,
    KSummary,
    SnapshotManifest,
    StageLogprobs,
    StageName,
    SuiteItem,
    TailMassSummary,
)


def test_suite_item_requires_exclusively_messages_or_prompt() -> None:
    valid_chat = SuiteItem(
        id="json_001",
        skill="json",
        messages=[ChatMessage(role="user", content="Extract Alice age 31 as JSON.")],
        canonical_target='{"name": "Alice", "age": 31}',
    )
    assert valid_chat.messages is not None

    valid_raw = SuiteItem(
        id="raw_001",
        skill="factual",
        prompt="The capital of France is",
        canonical_target=" Paris.",
    )
    assert valid_raw.prompt == "The capital of France is"

    with pytest.raises(ValidationError):
        SuiteItem(
            id="both_set",
            skill="json",
            messages=[ChatMessage(role="user", content="hi")],
            prompt="hi",
            canonical_target="hello",
        )

    with pytest.raises(ValidationError):
        SuiteItem(
            id="neither_set",
            skill="json",
            canonical_target="hello",
        )


def test_snapshot_manifest_comparability_preconditions() -> None:
    base_kwargs = {
        "stage": StageName.BASE,
        "base_repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "base_revision_sha": "a1b2c3d4e5f60718",
        "tokenizer_hash": "0123456789abcdef0123",
        "suite_id": "builtin_fast",
        "suite_version": "1.0.0",
        "suite_hash": "fedcba9876543210fedc",
        "num_prompts": 64,
        "num_positions": 2048,
        "k_summary": KSummary(min=8, mean=94.5, p95=240.0, max=512),
        "tail_mass_summary": TailMassSummary(min=0.0, mean=0.0004, p95=0.0009, max=0.001),
        "runtime_versions": {"transformers": "4.46.0"},
        "dtype": "bfloat16",
        "device_class": "cuda",
        "artifact_sha256": "a" * 64,
        "package_version": "0.1.0.dev0",
        "created_at": datetime(2026, 12, 2, tzinfo=timezone.utc),
    }
    m_base = SnapshotManifest.model_validate(base_kwargs)
    m_quant = SnapshotManifest.model_validate({**base_kwargs, "stage": StageName.QUANT})
    m_base.check_comparable(m_quant)

    m_bad_tok = SnapshotManifest.model_validate(
        {**base_kwargs, "tokenizer_hash": "ffffffffffffffffffff"}
    )
    with pytest.raises(ValueError, match="Tokenizer hash mismatch"):
        m_base.check_comparable(m_bad_tok)

    m_bad_suite = SnapshotManifest.model_validate(
        {**base_kwargs, "suite_hash": "11111111111111111111"}
    )
    with pytest.raises(ValueError, match="Suite hash mismatch"):
        m_base.check_comparable(m_bad_suite)


def test_stage_logprobs_csr_validation() -> None:
    valid = StageLogprobs(
        token_ids=np.array([10, 20, 30, 5, 8], dtype=np.int32),
        logprobs=np.array([-0.1, -2.4, -5.0, -0.05, -3.2], dtype=np.float32),
        pos_offsets=np.array([0, 3, 5], dtype=np.int32),
        prompt_offsets=np.array([0, 2], dtype=np.int32),
        tail_masses=np.array([0.0005, 0.0002], dtype=np.float32),
        elapsed_sec=0.42,
    )
    assert valid.tail_masses.shape == (2,)

    with pytest.raises(ValueError, match="pos_offsets endpoints"):
        StageLogprobs(
            token_ids=np.array([10, 20, 30], dtype=np.int32),
            logprobs=np.array([-0.1, -2.4, -5.0], dtype=np.float32),
            pos_offsets=np.array([0, 2], dtype=np.int32),
            prompt_offsets=np.array([0, 1], dtype=np.int32),
            tail_masses=np.array([0.0005], dtype=np.float32),
            elapsed_sec=0.1,
        )
