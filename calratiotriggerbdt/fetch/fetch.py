from pathlib import Path
from typing import Optional

import typer
from rich.progress import track

from calratiotriggerbdt.core.config import set_logging
from calratiotriggerbdt.core.report_paths import report_path_for

from .clear import clear

app = typer.Typer()
app.command()(clear)

def run_plan(plan, n_total: int, config, model) -> tuple[int, int, int]:
    from calratiotriggerbdt.core.query import servicex_name
    from .driver import run_fetch
    from .query import build_sample, deliver_all

    n_ok = n_fail = 0
    total_jets = 0

    if not plan:
        return 0, 0, 0

    samples = [build_sample(item.name, item.dataset, item.is_signal, config) for item in plan]
    results = deliver_all(samples, config)
    for item in track(plan, description="Processing datasets"):
        try:
            name = servicex_name(item.name, config.input_format, step="fetch")
            count = run_fetch(item.dataset, results[name], item.info, config, str(item.output), model=model)
            total_jets += count
            n_ok += 1
            print(f"{item.info.tag}: {count:,} jets")
        except Exception as exc:
            print(f"{item.info.tag}: {exc}")
            n_fail += 1
    return n_ok, n_fail, total_jets


@app.callback(invoke_without_command=True)
def fetch(
    ctx: typer.Context,
    config_file: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        exists=True,
        help="YAML config listing the signal/background datasets "
        "(defaults to samples_daod.yaml with --daod, samples.yaml otherwise)",
    ),
    output_dir: Optional[Path] = typer.Option(
        None, "--output-dir", "-d", help="Override output_dir from the config"
    ),
    max_events: Optional[int] = typer.Option(
        None, "--max-events", help="Maximum events to read per training dataset (default 20,000 unless configured)."
    ),
    num_files: Optional[int] = typer.Option(
        None, "--num-files", "-f", help="Override limits.num_files from the config"
    ),
    daod: bool = typer.Option(False, "--daod", help="Use DAOD offline containers."),
    only: Optional[str] = typer.Option(
        None,
        "--only",
        help="Only fetch datasets whose DID contains this substring (e.g. 'JZ4')",
    ),
    report_path: Optional[Path] = typer.Option(
        None,
        "--report-path",
        "-r",
        help="Where to write the fetch report (self-contained HTML)",
    ),
    report: bool = typer.Option(
        True,
        "--report/--no-report",
        help="Write the fetch report after fetching (on by default)",
    ),
    version: Optional[str] = typer.Option(
        None, "--version", help="Version recorded in reports and ServiceX names (default: package version).",
    ),
    verbosity: int = typer.Option(
        0, "--verbose", "-v", count=True, help="-v for INFO, -vv for DEBUG"
    ),
):
    """Fetch BDT training parquet for every dataset in the YAML config."""
    if ctx.invoked_subcommand:
        return
    set_logging(verbosity)
    report_path = report_path or report_path_for("fetch", daod)

    from calratiotriggerbdt.core.debug_logs import record_report_debug_logs
    from calratiotriggerbdt.core.versioning import using_run_version

    with using_run_version(version), record_report_debug_logs(report_path if report else None):
        from calratiotriggerbdt.core.config import (
            build_fetch_plan,
            load_study_config,
            validate_output_dir,
        )
        from .query import load_track_model

        config = load_study_config(config_file, daod)

        if output_dir is not None:
            config.output_dir = output_dir
        if max_events is not None:
            config.max_events = max_events
        if num_files is not None:
            config.num_files = num_files

        config.output_dir.mkdir(parents=True, exist_ok=True)
        validate_output_dir(config.output_dir)

        datasets = config.datasets()
        if only:
            datasets = [(d, s) for d, s in datasets if only in d]
            if not datasets:
                raise ValueError(f"--only '{only}' matched no datasets in the config")

        if not config.track_model.exists():
            raise FileNotFoundError(f"Track-pileup model not found: {config.track_model}")

        print(f"Fetching {config.input_format.upper()} jets from {config.containers.jets}")
        model = load_track_model(config.track_model)
        plan, n_skip = build_fetch_plan(datasets, config)
        print(f"{len(plan)} to fetch, {n_skip} already fetched (skipped)")

        n_ok, n_fail, total_jets = run_plan(plan, len(datasets), config, model)

        print(f"{n_ok} succeeded, {n_skip} skipped, {n_fail} failed; {total_jets:,} jets in {config.output_dir}")
        if report:
            from .check import write_check_report

            outcome = write_check_report(config.output_dir, report_path, config.background_xsec, config.luminosity_fb)
            if outcome is not None:
                print(f"{report_path}: {outcome[0]} datasets, {outcome[1]} warnings")

if __name__ == "__main__":
    app()
