"""Unit tests for CSR snapshot packing, safetensors serialization, and SHA-256 verification."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from posttune_audit.core.hashing import (
    compute_chat_template_hash,
    compute_suite_hash,
    compute_tokenizer_hash,
)
from posttune_audit.core.packing import (
    candidate_ids_from_snapshot,
    extract_at_candidate_ids,
    pack_adaptive_top_k,
)
from posttune_audit.core.schemas import ChatMessage, StageName, SuiteItem
from posttune_audit.core.snapshot import load_snapshot, save_snapshot
from posttune_audit.core.suite import extract_teacher_forced_ids, load_suite


def test_pack_adaptive_top_k_covers_mass_threshold_and_clamps_k_max() -> None:
    rng = np.random.default_rng(42)
    # Prompt 1: sharp distribution (1 position) + moderately peaked (1 position)
    sharp = np.full(2000, -20.0, dtype=np.float32)
    sharp[7] = 10.0
    sharp[42] = 6.0

    # Uniform-ish logits over 2000 tokens -> must clamp to k_max=64
    flat = rng.normal(0.0, 0.05, size=2000).astype(np.float32)

    snap = pack_adaptive_top_k(
        [np.stack([sharp, flat], axis=0)],
        mass_threshold=0.999,
        k_max=64,
        elapsed_sec=0.12,
    )

    assert snap.prompt_offsets.tolist() == [0, 2]
    k0 = int(snap.pos_offsets[1] - snap.pos_offsets[0])
    k1 = int(snap.pos_offsets[2] - snap.pos_offsets[1])
    assert k0 == 2  # tokens 7 and 42 carry > 99.99% mass
    assert k1 == 64  # clamped to k_max
    assert snap.token_ids[0] == 7
    assert snap.token_ids[1] == 42
    assert snap.tail_masses[0] <= 0.001
    assert snap.tail_masses[1] > 0.9


def test_extract_at_candidate_ids_live_mode_matches_partition() -> None:
    rng = np.random.default_rng(123)
    logits_a = rng.normal(0.0, 2.5, size=(3, 500)).astype(np.float32)
    logits_b = logits_a + rng.normal(0.0, 0.2, size=(3, 500)).astype(np.float32)

    snap_a = pack_adaptive_top_k([logits_a], mass_threshold=0.999, k_max=128)
    cand_ids = candidate_ids_from_snapshot(snap_a)
    live_b = extract_at_candidate_ids([logits_b], cand_ids, elapsed_sec=0.05)

    assert np.array_equal(snap_a.token_ids, live_b.token_ids)
    assert np.array_equal(snap_a.pos_offsets, live_b.pos_offsets)
    assert np.array_equal(snap_a.prompt_offsets, live_b.prompt_offsets)
    assert np.all((live_b.tail_masses >= 0.0) & (live_b.tail_masses <= 1.0))


def test_save_and_load_snapshot_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    logits = [
        rng.normal(0.0, 3.0, size=(4, 1000)).astype(np.float32),
        rng.normal(0.0, 3.0, size=(3, 1000)).astype(np.float32),
    ]
    snap = pack_adaptive_top_k(logits, mass_threshold=0.999, k_max=256, elapsed_sec=0.25)

    manifest_fields = {
        "stage": StageName.BASE,
        "base_repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "base_revision_sha": "a1b2c3d4e5f60718",
        "tokenizer_hash": "0123456789abcdef0123456789abcdef",
        "chat_template_hash": compute_chat_template_hash("{% for m in messages %}{% endfor %}"),
        "suite_id": "builtin_fast",
        "suite_version": "1.0.0",
        "suite_hash": "fedcba9876543210fedcba9876543210",
        "runtime_versions": {"transformers": "4.46.0"},
        "dtype": "float16",
        "device_class": "mps",
        "package_version": "0.1.0.dev0",
        "created_at": datetime(2026, 12, 14, tzinfo=timezone.utc),
    }

    prefix = tmp_path / "stage0_base"
    st_path, mf_path = save_snapshot(snap, manifest_fields, prefix)
    assert st_path.exists()
    assert mf_path.exists()

    loaded_snap, loaded_manifest = load_snapshot(prefix)
    assert np.array_equal(loaded_snap.token_ids, snap.token_ids)
    assert np.array_equal(loaded_snap.logprobs, snap.logprobs)
    assert np.array_equal(loaded_snap.pos_offsets, snap.pos_offsets)
    assert np.array_equal(loaded_snap.prompt_offsets, snap.prompt_offsets)
    assert np.allclose(loaded_snap.tail_masses, snap.tail_masses)
    assert loaded_manifest.num_prompts == 2
    assert loaded_manifest.num_positions == 7

    # Tamper with safetensors bytes and verify SHA-256 integrity failure.
    raw = bytearray(st_path.read_bytes())
    raw[-1] ^= 0xFF
    st_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_snapshot(st_path)


class _DummyTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    unk_token_id = 3
    added_tokens_decoder: dict[int, str] = {}

    def get_vocab(self) -> dict[str, int]:
        return {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "hi": 4, "hello": 5}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = False,
        tokenize: bool = True,
    ) -> list[int]:
        ids = [1]
        for msg in messages:
            ids.extend([ord(c) % 50 + 10 for c in msg["content"][:4]])
            if msg["role"] == "assistant":
                ids.append(2)  # turn-end EOS
        if add_generation_prompt:
            ids.append(9)
        return ids

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        body = [ord(c) % 50 + 10 for c in text[:4]]
        return ([1] + body) if add_special_tokens else body


def test_hashing_and_teacher_forced_slicing() -> None:
    tok = _DummyTokenizer()
    h1 = compute_tokenizer_hash(tok)
    h2 = compute_tokenizer_hash(tok)
    assert h1 == h2 and len(h1) == 64

    items = load_suite("builtin_fast_v1")
    sh1 = compute_suite_hash(items)
    sh2 = compute_suite_hash(items)
    assert sh1 == sh2 and len(sh1) == 64

    chat_item = SuiteItem(
        id="t1",
        skill="factual",
        messages=[ChatMessage(role="user", content="test")],
        canonical_target="ok",
    )
    prompt_ids, target_ids = extract_teacher_forced_ids(tok, chat_item)
    assert prompt_ids[-1] == 9
    assert target_ids[-1] == 2  # EOS included via fallback since generation marker differs

    assert compute_chat_template_hash(None) is None

    raw_item = SuiteItem(
        id="t2",
        skill="factual",
        prompt="hello",
        canonical_target=" world",
    )
    raw_prompt_ids, raw_target_ids = extract_teacher_forced_ids(tok, raw_item)
    assert raw_prompt_ids[0] == 1
    assert raw_target_ids[-1] == 2


def test_extract_teacher_forced_ids_handles_dict_and_batch_encoding() -> None:
    class _BatchEncodingLike:
        def __init__(self, ids: list[int]) -> None:
            self.input_ids = ids

    class _PrefixPreservingTokenizer(_DummyTokenizer):
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            add_generation_prompt: bool = False,
            tokenize: bool = True,
        ) -> Any:
            if add_generation_prompt:
                return {"input_ids": [1, 10, 11]}
            return _BatchEncodingLike([1, 10, 11, 20, 21, 2])

    item = SuiteItem(
        id="t3",
        skill="factual",
        messages=[ChatMessage(role="user", content="hi")],
        canonical_target="yo",
    )
    p_ids, t_ids = extract_teacher_forced_ids(_PrefixPreservingTokenizer(), item)
    assert p_ids == [1, 10, 11]
    assert t_ids == [20, 21, 2]
