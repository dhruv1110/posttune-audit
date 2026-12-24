"""Unit tests for the posttune-audit Typer CLI entrypoint and subcommands."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from typer.testing import CliRunner

from posttune_audit import (
    StageName,
    __version__,
    pack_adaptive_top_k,
    save_snapshot,
)
from posttune_audit.cli import app

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_ENV = {"NO_COLOR": "1", "TERM": "dumb"}


def _manifest_fields(stage: StageName, tokenizer_hash: str = "a" * 32) -> dict[str, Any]:
    return {
        "stage": stage,
        "base_repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "base_revision_sha": "a1b2c3d4e5f60718",
        "tokenizer_hash": tokenizer_hash,
        "suite_id": "builtin_fast",
        "suite_version": "1.0.0",
        "suite_hash": "b" * 32,
        "runtime_versions": {"transformers": "4.46.0"},
        "dtype": "float16" if stage == StageName.BASE else "gguf_q4_k_m",
        "device_class": "cpu",
        "package_version": __version__,
        "created_at": datetime(2026, 12, 24, tzinfo=timezone.utc),
    }


def test_cli_version_flag_outputs_package_version() -> None:
    for flag in ("--version", "-V"):
        result = runner.invoke(app, [flag], env=_ENV)
        assert result.exit_code == 0
        assert _ANSI_RE.sub("", result.stdout).strip() == f"posttune-audit {__version__}"


def test_cli_help_succeeds() -> None:
    result = runner.invoke(app, ["--help"], env=_ENV)
    assert result.exit_code == 0
    plain = _ANSI_RE.sub("", result.stdout)
    assert "posttune-audit" in plain
    assert "--version" in plain
    assert "suite-info" in plain
    assert "inspect" in plain
    assert "diff" in plain


def test_installed_metadata_matches_module_version() -> None:
    assert metadata.version("posttune-audit") == __version__


def test_cli_suite_info_table_json_and_missing() -> None:
    res_table = runner.invoke(app, ["suite-info"], env=_ENV)
    assert res_table.exit_code == 0
    plain = _ANSI_RE.sub("", res_table.stdout)
    assert "64" in plain
    assert "4f3e0557b798b68d" in plain

    res_json = runner.invoke(app, ["suite-info", "builtin_fast_v1", "--json"], env=_ENV)
    assert res_json.exit_code == 0
    data = json.loads(res_json.stdout)
    assert data["num_prompts"] == 64
    assert data["suite_hash"] == "4f3e0557b798b68de6764fac31b96c8284401a1c74cdf3d3368aeb63dd589451"
    assert data["skills"]["json"] == 14

    res_missing = runner.invoke(app, ["suite-info", "does_not_exist"], env=_ENV)
    assert res_missing.exit_code == 1


def test_cli_inspect_and_diff_workflows_and_exit_codes(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    logits_a = [rng.normal(0.0, 2.5, size=(3, 128)).astype(np.float32)]
    logits_b = [logits_a[0] + rng.normal(0.0, 0.25, size=(3, 128)).astype(np.float32)]

    snap_a = pack_adaptive_top_k(logits_a, mass_threshold=0.999, k_max=64)
    snap_b = pack_adaptive_top_k(logits_b, mass_threshold=0.999, k_max=64)

    prefix_a = tmp_path / "stage0_base"
    prefix_b = tmp_path / "stage3_quant"
    st_a, _ = save_snapshot(snap_a, _manifest_fields(StageName.BASE), prefix_a)
    save_snapshot(snap_b, _manifest_fields(StageName.QUANT), prefix_b)

    # inspect (table + json)
    res_inspect = runner.invoke(app, ["inspect", str(prefix_a)], env=_ENV)
    assert res_inspect.exit_code == 0
    assert "verified" in _ANSI_RE.sub("", res_inspect.stdout)

    res_inspect_json = runner.invoke(app, ["inspect", str(prefix_a), "--json"], env=_ENV)
    assert res_inspect_json.exit_code == 0
    assert json.loads(res_inspect_json.stdout)["stage"] == "base"

    # inspect missing -> exit 1
    assert runner.invoke(app, ["inspect", str(tmp_path / "missing")], env=_ENV).exit_code == 1

    # diff (table + json)
    res_diff = runner.invoke(app, ["diff", str(prefix_a), str(prefix_b)], env=_ENV)
    assert res_diff.exit_code == 0
    assert "offline_intersection" in _ANSI_RE.sub("", res_diff.stdout)

    res_diff_json = runner.invoke(app, ["diff", str(prefix_a), str(prefix_b), "--json"], env=_ENV)
    assert res_diff_json.exit_code == 0
    diff_data = json.loads(res_diff_json.stdout)
    assert diff_data["stage_a"] == "base"
    assert diff_data["stage_b"] == "quant"
    assert diff_data["jsd_upper_mean"] >= diff_data["jsd_lower_mean"] >= 0.0

    # diff missing -> exit 1
    assert (
        runner.invoke(app, ["diff", str(prefix_a), str(tmp_path / "nope")], env=_ENV).exit_code == 1
    )

    # comparability mismatch -> exit 3
    prefix_bad_tok = tmp_path / "bad_tok"
    save_snapshot(
        snap_b, _manifest_fields(StageName.QUANT, tokenizer_hash="f" * 32), prefix_bad_tok
    )
    assert runner.invoke(app, ["diff", str(prefix_a), str(prefix_bad_tok)], env=_ENV).exit_code == 3

    # SHA-256 tamper detection -> exit 3 for both inspect and diff
    raw = bytearray(st_a.read_bytes())
    raw[-1] ^= 0xFF
    st_a.write_bytes(bytes(raw))
    assert runner.invoke(app, ["inspect", str(prefix_a)], env=_ENV).exit_code == 3
    assert runner.invoke(app, ["diff", str(prefix_a), str(prefix_b)], env=_ENV).exit_code == 3
