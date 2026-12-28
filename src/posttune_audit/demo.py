"""An offline walkthrough with synthetic metadata. No model files are required."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from .templates import Report, check_template


def _text(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _header(template: str | None, eos: int) -> bytes:
    entries = [
        _text("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, 2)
        + _text("<start>")
        + _text("<end>"),
        _text("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, eos),
    ]
    if template is not None:
        entries.append(_text("tokenizer.chat_template") + struct.pack("<I", 8) + _text(template))
    return struct.pack("<4sIQQ", b"GGUF", 3, 0, len(entries)) + b"".join(entries)


def demo_files(folder: Path) -> Report:
    """Build a tiny comparison that can be repeated with the normal CLI."""
    folder.mkdir(parents=True, exist_ok=False)
    template = "{{ message }}<end>"
    config = {"chat_template": template, "eos_token_id": 1, "eos_token": "<end>"}
    (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    results = []
    for name, chat, eos in [
        ("unchanged", template, 1),
        ("custom", "Assistant: " + template, 1),
        ("missing", None, 1),
        ("bad-token", template, 99),
    ]:
        path = folder / (name + ".gguf")
        path.write_bytes(_header(chat, eos))
        results.append(check_template(str(folder), str(path)))
    return {"synthetic": True, "examples": results}
