"""Command-line interface entrypoint for posttune-audit."""

from __future__ import annotations

import typer

from posttune_audit import __version__

app = typer.Typer(
    name="posttune-audit",
    help="Stage-attributed, cross-runtime regression auditor for post-training LLM pipelines.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"posttune-audit {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show package version and exit.",
    ),
) -> None:
    """posttune-audit CLI root."""
