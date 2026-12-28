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
from posttune_audit.explain import prediction_summary, show_settings
from posttune_audit.metrics.divergence import compare_snapshots

app = typer.Typer(
    name="posttune-audit",
    help="Check a converted model's chat settings or compare its predictions. "
    "Try posttune-audit demo offline or posttune-audit check-template --example online.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()
app.add_typer(
    commands.snapshots,
    name="snapshot",
    rich_help_panel="Compare local models",
    help="Save predictions from the original model.",
)
app.command(rich_help_panel="Start here")(commands.demo)
app.command(rich_help_panel="Compare local models")(commands.check)
app.command(rich_help_panel="Compare local models")(commands.run)
app.command(rich_help_panel="Compare local models")(commands.sweep)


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


@app.command("suite-info", rich_help_panel="Explore saved results")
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
    """See which prompts and skills are tested."""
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


@app.command("inspect", rich_help_panel="Explore saved results")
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
    """Verify a saved prediction file and see how it was made."""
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


@app.command("diff", rich_help_panel="Explore saved results")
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
    """Compare two sets of saved predictions without loading a model."""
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

    if verified:
        console.print(prediction_summary(summary.top1_flip_rate, summary.num_positions))
    else:
        console.print(
            "Older snapshots lack the exact inputs. Confirm the prompts and answers "
            "match before interpreting these scores."
        )
    console.print(
        "JSD measures prediction differences. TVD measures how much probability moved. "
        "KLD measures how much the second model underweights the first model's choices. "
        "Ranges account for omitted tokens."
    )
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


@app.command("check-template", rich_help_panel="Start here")
def template_command(
    gguf: Annotated[
        str | None, typer.Option(help="Paste a Hugging Face .gguf file link or use a local file.")
    ] = None,
    base: Annotated[
        str | None, typer.Option(help="Original model page, owner/model or local settings folder.")
    ] = None,
    example: Annotated[
        bool, typer.Option(help="Check a fixed public Qwen example online.")
    ] = False,
    strict: Annotated[bool, typer.Option(help="Also fail on differences needing review.")] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print a versioned JSON report.")
    ] = False,
) -> None:
    """Compare chat formatting and stop tokens without running a model.

    Use --example for a public check. For your own conversion, copy the original
    model page into --base and a link from Files and versions into --gguf.
    """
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
        raise typer.BadParameter(
            "Provide the original model page with --base and the converted file with --gguf. "
            "Try --example for a guided check."
        )
    report = check_template(base, gguf, strict)
    if json_output:
        typer.echo(json.dumps(report, indent=2, allow_nan=False))
    else:
        show_settings(report, example=example)
    raise typer.Exit(report["exit_code"])
