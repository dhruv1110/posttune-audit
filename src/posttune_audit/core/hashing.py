"""Deterministic SHA-256 hashing for suites, tokenizers, and chat templates."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from posttune_audit.core.schemas import SuiteItem


def compute_suite_hash(items: Sequence[SuiteItem]) -> str:
    """Compute a deterministic SHA-256 hex digest over a sequence of SuiteItem entries."""
    hasher = hashlib.sha256()
    for item in items:
        canonical = json.dumps(
            item.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        hasher.update(canonical.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def compute_chat_template_hash(chat_template: str | None) -> str | None:
    """Compute a deterministic SHA-256 hex digest over a Jinja2 chat template string."""
    if chat_template is None:
        return None
    return hashlib.sha256(chat_template.encode("utf-8")).hexdigest()


def compute_tokenizer_hash(tokenizer: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over tokenizer vocabulary and special IDs."""
    vocab: dict[str, int] = dict(tokenizer.get_vocab())
    sorted_vocab = sorted(((token, int(idx)) for token, idx in vocab.items()), key=lambda kv: kv[1])

    added_decoder = getattr(tokenizer, "added_tokens_decoder", None) or {}
    sorted_added = [
        {
            "id": int(tok_id),
            "content": str(getattr(tok_obj, "content", tok_obj)),
            "special": bool(getattr(tok_obj, "special", False)),
        }
        for tok_id, tok_obj in sorted(added_decoder.items(), key=lambda kv: int(kv[0]))
    ]

    payload = {
        "vocab": sorted_vocab,
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "unk_token_id": getattr(tokenizer, "unk_token_id", None),
        "added_tokens": sorted_added,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()
