"""Diagnostic suite JSONL loading and teacher-forced prompt/target token slicing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from posttune_audit.core.schemas import SuiteItem
from posttune_audit.data import get_builtin_suite_path


def load_suite(source: str | Path = "builtin_fast_v1") -> list[SuiteItem]:
    """Load and validate a built-in or custom JSONL diagnostic suite."""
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

    For chat-formatted items, slices ``apply_chat_template(messages + [assistant])`` by
    ``len(prompt_ids)`` so assistant turn-end/EOS tokens are scored directly. Falls back to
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
