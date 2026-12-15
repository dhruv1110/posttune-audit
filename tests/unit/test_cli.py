"""Unit tests for the posttune-audit Typer CLI entrypoint and version parity."""

from __future__ import annotations

import re
from importlib import metadata

from typer.testing import CliRunner

from posttune_audit import __version__
from posttune_audit.cli import app

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def test_cli_version_flag_outputs_package_version() -> None:
    for flag in ("--version", "-V"):
        result = runner.invoke(app, [flag], env={"NO_COLOR": "1", "TERM": "dumb"})
        assert result.exit_code == 0
        assert _ANSI_RE.sub("", result.stdout).strip() == f"posttune-audit {__version__}"


def test_cli_help_succeeds() -> None:
    result = runner.invoke(app, ["--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert result.exit_code == 0
    plain = _ANSI_RE.sub("", result.stdout)
    assert "posttune-audit" in plain
    assert "--version" in plain


def test_installed_metadata_matches_module_version() -> None:
    assert metadata.version("posttune-audit") == __version__
