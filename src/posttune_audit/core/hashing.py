"""Deterministic suite/tokenizer/template hashing and teacher-forced token slicing."""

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


def _normalize_token_id_output(raw: Any) -> list[int]:
    """Normalize transformers tokenize outputs (list[int] or BatchEncoding/dict) to list[int]."""
    if isinstance(raw, list):
        return [int(x) for x in raw]
    if isinstance(raw, dict) and "input_ids" in raw:
        return [int(x) for x in raw["input_ids"]]
    if hasattr(raw, "input_ids"):
        return [int(x) for x in raw.input_ids]
    raise TypeError(f"Unsupported tokenizer output type: {type(raw)!r}")


def extract_teacher_forced_ids(tokenizer: Any, item: SuiteItem) -> tuple[list[int], list[int]]:
    """Return identical (prompt_ids, canonical_target_ids) including turn-end EOS token.

    For chat-formatted items, slices `apply_chat_template(messages + [assistant])` by
    `len(prompt_ids)` so assistant turn-end/EOS tokens are scored directly. Falls back to
    standalone target tokenization + explicit EOS append if BPE boundary merging alters
    the prompt prefix.
    """
    eos_id: int | None = getattr(tokenizer, "eos_token_id", None)

    if item.messages is not None:
        msgs = [{"role": m.role, "content": m.content} for m in item.messages]
        prompt_ids = _normalize_token_id_output(
            tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
            )
        )
        full_ids = _normalize_token_id_output(
            tokenizer.apply_chat_template(
                msgs + [{"role": "assistant", "content": item.canonical_target}],
                add_generation_prompt=False,
                tokenize=True,
            )
        )
        if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
            target_ids = full_ids[len(prompt_ids) :]
        else:
            target_ids = [
                int(x) for x in tokenizer.encode(item.canonical_target, add_special_tokens=False)
            ]
            if eos_id is not None and (not target_ids or target_ids[-1] != int(eos_id)):
                target_ids.append(int(eos_id))
    else:
        assert item.prompt is not None
        prompt_ids = [int(x) for x in tokenizer.encode(item.prompt, add_special_tokens=True)]
        full_ids = [
            int(x)
            for x in tokenizer.encode(item.prompt + item.canonical_target, add_special_tokens=True)
        ]
        if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
            target_ids = full_ids[len(prompt_ids) :]
        else:
            target_ids = [
                int(x) for x in tokenizer.encode(item.canonical_target, add_special_tokens=False)
            ]
        if eos_id is not None and (not target_ids or target_ids[-1] != int(eos_id)):
            target_ids.append(int(eos_id))

    if not prompt_ids:
        raise ValueError(f"Suite item {item.id!r} produced empty prompt_ids.")
    if not target_ids:
        raise ValueError(f"Suite item {item.id!r} produced empty target_ids.")

    return prompt_ids, target_ids
