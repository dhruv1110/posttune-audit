"""Command-line interface entrypoint for posttune-audit."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from posttune_audit import __version__, commands
from posttune_audit.core.hashing import compute_suite_hash
from posttune_audit.core.snapshot import load_snapshot
from posttune_audit.core.suite import load_suite
from posttune_audit.metrics.divergence import compare_snapshots

app = typer.Typer(
    name="posttune-audit",
    help="Check GGUF chat settings and compare model predictions across training and export.",
    no_args_is_help=True,
)
console = Console()
app.add_typer(commands.snapshots, name="snapshot", help="Save portable model predictions.")
app.command()(commands.demo)
app.command()(commands.check)
app.command()(commands.run)
app.command()(commands.sweep)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"posttune-audit {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show package version and exit.",
        ),
    ] = False,
) -> None:
    """posttune-audit CLI root."""


@app.command("suite-info")
def suite_info(
    suite: Annotated[
        str,
        typer.Argument(help="Built-in suite name (e.g. builtin_fast_v1) or path to a JSONL file."),
    ] = "builtin_fast_v1",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output."),
    ] = False,
) -> None:
    """Inspect a built-in or custom diagnostic suite and print its canonical SHA-256 hash."""
    try:
        items = load_suite(suite)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    suite_hash = compute_suite_hash(items)
    skill_counts = dict(sorted(Counter(item.skill for item in items).items()))
    payload = {
        "suite": suite,
        "num_prompts": len(items),
        "suite_hash": suite_hash,
        "skills": skill_counts,
    }
    if json_output:
        typer.echo(json.dumps(payload, indent=2))
        return

    table = Table(title=f"Diagnostic Suite: {suite}")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Prompts", str(len(items)))
    table.add_row("Canonical SHA-256", suite_hash)
    table.add_row(
        "Skills",
        ", ".join(f"{skill}={count}" for skill, count in skill_counts.items()),
    )
    console.print(table)


@app.command("inspect")
def inspect_snapshot(
    snapshot: Annotated[
        Path,
        typer.Argument(help="Snapshot prefix, .safetensors file, or .manifest.json file."),
    ],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output."),
    ] = False,
) -> None:
    """Verify SHA-256 integrity and display metadata for a Snapshot Schema v1 artifact."""
    try:
        _logprobs, manifest = load_snapshot(snapshot)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        typer.echo(f"Integrity error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if json_output:
        typer.echo(manifest.model_dump_json(indent=2))
        return

    table = Table(title=f"Snapshot Manifest ({manifest.stage.value})")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Base Model", f"{manifest.base_repo_id}@{manifest.base_revision_sha}")
    table.add_row(
        "Stage / Dtype / Device",
        f"{manifest.stage.value} / {manifest.dtype} / {manifest.device_class}",
    )
    table.add_row(
        "Suite", f"{manifest.suite_id} v{manifest.suite_version} ({manifest.suite_hash[:16]}...)"
    )
    table.add_row("Tokenizer Hash", f"{manifest.tokenizer_hash[:16]}...")
    table.add_row("Prompts / Positions", f"{manifest.num_prompts} / {manifest.num_positions}")
    table.add_row(
        "Adaptive Top-k (min/mean/p95/max)",
        f"{manifest.k_summary.min} / {manifest.k_summary.mean:.2f} / "
        f"{manifest.k_summary.p95:.1f} / {manifest.k_summary.max}",
    )
    table.add_row(
        "Tail Mass (mean/p95/max)",
        f"{manifest.tail_mass_summary.mean:.2e} / "
        f"{manifest.tail_mass_summary.p95:.2e} / {manifest.tail_mass_summary.max:.2e}",
    )
    table.add_row("Artifact SHA-256", f"{manifest.artifact_sha256[:16]}... (verified)")
    console.print(table)


@app.command("diff")
def diff_snapshots(
    snapshot_a: Annotated[
        Path,
        typer.Argument(
            help="Reference snapshot (Stage A) prefix, .safetensors, or .manifest.json."
        ),
    ],
    snapshot_b: Annotated[
        Path,
        typer.Argument(help="Target snapshot (Stage B) prefix, .safetensors, or .manifest.json."),
    ],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output."),
    ] = False,
) -> None:
    """Compare two saved snapshots (Offline Intersection Mode) with hard comparability checks."""
    try:
        logprobs_a, manifest_a = load_snapshot(snapshot_a)
        logprobs_b, manifest_b = load_snapshot(snapshot_b)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        typer.echo(f"Integrity error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    try:
        manifest_a.check_comparable(manifest_b)
    except ValueError as exc:
        typer.echo(f"Comparability precondition failed: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    try:
        from posttune_audit.reference import load_bundle

        prefixes = [
            Path(str(p).removesuffix(".safetensors").removesuffix(".manifest.json"))
            for p in (snapshot_a, snapshot_b)
        ]
        verified = any(Path(f"{p}.inputs.json").exists() for p in prefixes)
        if verified and load_bundle(prefixes[0])[2] != load_bundle(prefixes[1])[2]:
            raise ValueError("Stored scoring inputs differ.")
        summary = compare_snapshots(logprobs_a, logprobs_b)
    except (OSError, KeyError, ValueError) as exc:
        typer.echo(f"Input validation failed: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    payload = {
        "inputs_verified": verified,
        "mode": summary.mode,
        "stage_a": manifest_a.stage.value,
        "stage_b": manifest_b.stage.value,
        "num_prompts": summary.num_prompts,
        "num_positions": summary.num_positions,
        "jsd_lower_mean": summary.jsd_lower_mean,
        "jsd_upper_mean": summary.jsd_upper_mean,
        "jsd_width_mean": summary.jsd_width_mean,
        "tvd_lower_mean": summary.tvd_lower_mean,
        "tvd_upper_mean": summary.tvd_upper_mean,
        "kld_lower_mean": summary.kld_lower_mean,
        "kld_lower_p95": summary.kld_lower_p95,
        "top1_flip_rate": summary.top1_flip_rate,
    }
    if json_output:
        clean = {
            k: "infinite" if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in payload.items()
        }
        typer.echo(json.dumps(clean, indent=2, allow_nan=False))
        return

    table = Table(
        title=f"Snapshot Diff: {manifest_a.stage.value} ({manifest_a.dtype}) -> "
        f"{manifest_b.stage.value} ({manifest_b.dtype})"
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Mode", summary.mode)
    table.add_row("Scoring inputs", "Verified" if verified else "Legacy pair, manifests only")
    table.add_row("Prompts / Positions", f"{summary.num_prompts} / {summary.num_positions}")
    table.add_row(
        "Mean JSD Interval (nats)",
        f"[{summary.jsd_lower_mean:.6f}, {summary.jsd_upper_mean:.6f}] "
        f"(width {summary.jsd_width_mean:.2e})",
    )
    table.add_row(
        "Mean TVD Interval",
        f"[{summary.tvd_lower_mean:.6f}, {summary.tvd_upper_mean:.6f}]",
    )
    table.add_row(
        "KLD Lower Bound (mean / p95)",
        f"{summary.kld_lower_mean:.6f} / {summary.kld_lower_p95:.6f}",
    )
    table.add_row("Top-1 Flip Rate", f"{summary.top1_flip_rate:.2%}")
    console.print(table)


@app.command("check-template")
def template_command(
    gguf: Annotated[
        str | None, typer.Option(help="Local GGUF v3 file or hf://owner/repo@revision/file.gguf.")
    ] = None,
    base: Annotated[
        str | None, typer.Option(help="Source config folder or public owner/model@revision.")
    ] = None,
    example: Annotated[
        bool, typer.Option(help="Check a fixed public Qwen example online.")
    ] = False,
    strict: Annotated[bool, typer.Option(help="Also fail on differences needing review.")] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print a versioned JSON report.")
    ] = False,
) -> None:
    """Check a GGUF chat template and special tokens without loading weights."""
    from posttune_audit.templates import check_template

    if example:
        if base is not None or gguf is not None:
            raise typer.BadParameter("Use --example alone or provide --base and --gguf.")
        base = "Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
        gguf = (
            "hf://Qwen/Qwen2.5-1.5B-Instruct-GGUF@91cad51170dc346986eccefdc2dd33a9da36ead9/"
            "qwen2.5-1.5b-instruct-q4_k_m.gguf"
        )
    if not base or not gguf:
        raise typer.BadParameter("Supply --base and --gguf, or use --example for a public file.")
    report = check_template(base, gguf, strict)
    if json_output:
        typer.echo(json.dumps(report, indent=2, allow_nan=False))
    else:
        colors = {"MATCH": "green", "REVIEW": "yellow", "FAIL": "red", "ERROR": "red"}
        typer.secho(
            f"{report['status']}  |  {report['coverage']}  |  file settings only",
            fg=colors.get(report["status"], "yellow"),
            bold=True,
        )
        if "message" in report:
            typer.echo(report["message"])
            if "template_present" in report:
                typer.echo(
                    "  Export template   "
                    + ("present" if report["template_present"] else "missing")
                )
                typer.echo("  Export end ID     " + json.dumps(report["export_eos_id"])[:120])
        names = {
            "template": "chat format",
            "eos": "end of sequence",
            "bos": "start of sequence",
            "eot": "end of turn",
        }
        for item in report["findings"]:
            typer.echo(f"  {item['status']:<13} {names.get(item['field'], item['field'])}")
            if item["next_step"]:
                if "first_difference" in item:
                    change = item["first_difference"]
                    typer.echo(f"    First change at character {change['character']}")
                    if change.get("inserted"):
                        typer.echo("    Added text   " + json.dumps(change["inserted"]))
                for key in ("source", "export"):
                    typer.echo(f"    {key:<7} {json.dumps(item[key])[:400]}")
                typer.echo("    " + item["next_step"])
        if example and report.get("status") == "REVIEW":
            typer.echo(
                "The Qwen export uses extra braces in a tool-call example. "
                "Compare a tool request in your app before changing the file."
            )
        if "skipped" in report:
            typer.echo("  Unchecked     " + (", ".join(report["skipped"]) or "none"))
            typer.echo("  Source stop IDs   " + json.dumps(report["source_stop_ids"])[:120])
            if report["export_end_of_turn"] is not None:
                typer.echo(
                    "  Export end-of-turn ID   " + json.dumps(report["export_end_of_turn"])[:120]
                )
            if report["source_stop_strings"]:
                typer.echo(
                    "  Source stop strings   " + json.dumps(report["source_stop_strings"])[:120]
                )
            if "additional_stop_ids" in report["skipped"] or report["source_stop_strings"]:
                typer.echo("  Verify additional stop settings in your server configuration.")
        typer.echo("No server settings, model answers or safety properties were tested.")
        typer.echo(f"{report['fetched_bytes']:,} bytes fetched in {report['elapsed_seconds']}s")
        if report["exit_code"] in (0, 1) and "error" not in report:
            typer.echo(
                "Repeat   " + ascii(report["rerun"])[1:-1]
                if not report["rerun"].isprintable()
                else "Repeat   " + report["rerun"]
            )
    raise typer.Exit(report["exit_code"])
