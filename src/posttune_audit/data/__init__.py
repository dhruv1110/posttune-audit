"""Packaged diagnostic suite assets for posttune-audit."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

BUILTIN_FAST_V1_ID = "builtin_fast"
BUILTIN_FAST_V1_VERSION = "1.0.0"


def get_builtin_suite_path(suite_name: str = "builtin_fast_v1") -> Path:
    """Return the filesystem path to a packaged built-in JSONL diagnostic suite."""
    filename = f"{suite_name}.jsonl" if not suite_name.endswith(".jsonl") else suite_name
    ref = resources.files("posttune_audit.data").joinpath(filename)
    return Path(str(ref))
