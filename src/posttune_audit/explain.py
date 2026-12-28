"""Plain-language summaries for the terminal. Keep JSON reports machine-readable."""

from __future__ import annotations

import json
from typing import Any

import typer

from .templates import Report

NAMES = {
    "template": "Chat format",
    "eos": "End of reply",
    "bos": "Start of message",
    "eot": "End of turn",
    "add_bos_token": "automatic start marker",
    "add_eos_token": "automatic end marker",
    "additional_stop_ids": "extra stop tokens",
    "stop_strings": "stop phrases",
}


def prediction_summary(rate: float, total: int) -> str:
    changed = round(rate * total)
    return (
        f"The most likely next token changed at {changed:,} of {total:,} "
        f"tested positions ({rate:.2%}). This measures prediction changes. "
        "Test actual answers to judge quality."
    )


def _display(value: Any) -> str:
    if value is None:
        return "missing"
    if isinstance(value, dict) and "id" in value and "text" in value:
        return f"ID {value['id']!a}  {json.dumps(value['text'])}"[:140]
    if isinstance(value, str) and value.isprintable() and value == value.strip():
        return value[:140]
    return json.dumps(value)[:140]


def _changed_lines(before: str, after: str) -> tuple[str, str]:
    """Show the first changed line. Preserve the raw excerpts for ambiguous edits."""

    def lines(text: str) -> list[str]:
        return text.replace(r"\n", "\n").replace(r"\"", '"').split("\n")

    for left, right in zip(lines(before), lines(after), strict=False):
        if left != right:
            return left, right
    return before, after


def show_settings(report: Report, *, example: bool) -> None:
    status = report["status"]
    colors = {"MATCH": "green", "REVIEW": "yellow", "FAIL": "red", "ERROR": "red"}
    headings = {
        "MATCH": "The required chat settings agree.",
        "REVIEW": "Check whether the difference was intentional.",
        "FAIL": "Fix the invalid token setting before publishing.",
        "INCONCLUSIVE": "More information is needed to compare these files.",
        "ERROR": "The check could not finish.",
    }
    typer.secho(f"{status}   {headings[status]}", fg=colors.get(status, "yellow"), bold=True)
    if "message" in report:
        typer.echo(report["message"])
        if "template_present" in report:
            typer.echo(
                "Export template   " + ("present" if report["template_present"] else "missing")
            )
            typer.echo("Export end ID     " + _display(report["export_eos_id"]))
    if status == "REVIEW" and report["strict"]:
        typer.echo("Strict mode blocks this release until you review the difference.")
    matched = []
    for item in report["findings"]:
        name = NAMES.get(item["field"], item["field"])
        if item["status"] == "MATCH":
            matched.append(name.lower())
            continue
        typer.echo(f"\n{name} · {item['status']}")
        before, after = item["source"], item["export"]
        change = item.get("first_difference")
        if change:
            before, after = _changed_lines(before, after)
        if example and change and "{{" in after and "{{" not in before:
            typer.echo(
                "The Qwen file adds braces to a tool-call example.\nTry the same tool "
                "request with both formats before changing the file."
            )
        else:
            typer.echo(item["next_step"])
        if change:
            typer.echo(f"First change at character {change['character']:,}")
        typer.echo("  Source   " + _display(before))
        typer.echo("  Export   " + _display(after))
    if matched:
        typer.echo("\nMatched   " + ", ".join(matched))
    if report.get("skipped"):
        names = [NAMES.get(k, k).lower() for k in report["skipped"]]
        typer.echo("Check in your app   " + ", ".join(names))
    typer.echo("Only file settings were checked. Your app can override them.")
    if report["fetched_bytes"]:
        typer.echo(f"{report['fetched_bytes']:,} bytes read in {report['elapsed_seconds']}s")
    if "error" not in report:
        typer.echo("Use --json for exact excerpts, token IDs and pinned versions.")
        if example:
            return
        cmd = report["rerun"]
        typer.echo("Repeat   " + (cmd if cmd.isprintable() else ascii(cmd)[1:-1]))
