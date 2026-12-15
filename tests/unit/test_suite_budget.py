"""Contract tests for the frozen 64-prompt built-in diagnostic suite and <20 MB budget."""

from __future__ import annotations

import json
from collections import Counter

import jsonschema

from posttune_audit.core.hashing import compute_suite_hash
from posttune_audit.core.snapshot import load_suite

FROZEN_BUILTIN_FAST_V1_HASH = "4f3e0557b798b68de6764fac31b96c8284401a1c74cdf3d3368aeb63dd589451"


def test_builtin_fast_v1_schema_balance_and_json_gold_validity() -> None:
    items = load_suite("builtin_fast_v1")
    assert len(items) == 64

    skill_counts = Counter(item.skill for item in items)
    assert skill_counts == {
        "reasoning": 14,
        "coding": 14,
        "instruction": 12,
        "json": 14,
        "factual": 10,
    }

    tool_items = 0
    for item in items:
        assert item.messages is not None
        assert item.metadata.get("license") == "MIT"
        assert item.metadata.get("author") == "human_gold"

        if item.json_schema is not None:
            parsed = json.loads(item.canonical_target)
            jsonschema.validate(instance=parsed, schema=item.json_schema)
            if item.expected_tool_call is not None:
                assert parsed == item.expected_tool_call
                tool_items += 1

    assert tool_items == 6


def test_builtin_fast_v1_worst_case_storage_budget_under_20mb() -> None:
    """Verify conservative character-level ceiling implies <20.0 MB at k_max=512."""
    items = load_suite("builtin_fast_v1")
    # Conservative upper bound: even at 1 token per 2.5 chars + 2 EOS/special tokens,
    # every target stays strictly well under 76 tokens.
    max_est_tokens = max(int(len(item.canonical_target) / 2.5) + 2 for item in items)
    assert max_est_tokens <= 76

    max_positions = 64 * 76  # 4,864
    worst_case_bytes = max_positions * 512 * 8 + 40_000
    assert worst_case_bytes < 20_000_000  # strictly < 20.0 MB decimal (and < 20.0 MiB binary)


def test_builtin_fast_v1_canonical_hash_is_frozen() -> None:
    """Guard against accidental edits to the frozen v1.0.0 suite (docs/suite_spec.md)."""
    items = load_suite("builtin_fast_v1")
    assert compute_suite_hash(items) == FROZEN_BUILTIN_FAST_V1_HASH
