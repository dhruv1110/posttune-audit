"""Unit tests for the posttune-audit Typer CLI entrypoint and version parity."""

from __future__ import annotations

from importlib import metadata

from typer.testing import CliRunner

from posttune_audit import __version__
from posttune_audit.cli import app

runner = CliRunner()


def test_cli_version_flag_outputs_package_version() -> None:
    for flag in ("--version", "-V"):
        result = runner.invoke(app, [flag])
        assert result.exit_code == 0
        assert result.stdout.strip() == f"posttune-audit {__version__}"


def test_cli_help_succeeds() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "posttune-audit" in result.stdout
    assert "--version" in result.stdout


def test_installed_metadata_matches_module_version() -> None:
    assert metadata.version("posttune-audit") == __version__
