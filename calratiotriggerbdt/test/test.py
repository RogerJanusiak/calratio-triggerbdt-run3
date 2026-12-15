from hashlib import sha256
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeElapsedColumn

from calratiotriggerbdt.core.config import (
    DEFAULT_CONFIG_FILE,
    DEFAULT_DAOD_MODEL_PATH,
    DEFAULT_VETO_MODEL_PATH,
    select_input_format,
    set_logging,
    without_width_path,
)
from calratiotriggerbdt.core.report_paths import report_path_for

app = typer.Typer()

SCORE_CUTS = np.concatenate([
    np.linspace(0.0, 0.7, 140, endpoint=False),
    np.linspace(0.7, 0.8, 200, endpoint=False),
    np.linspace(0.8, 0.9, 20, endpoint=False),
    np.linspace(0.9, 0.99, 40, endpoint=False),
    np.linspace(0.99, 1.0, 20),
])


@app.command(name="test")
def test(
    config_file: Path = typer.Option(
        DEFAULT_CONFIG_FILE, "--config", "-c", exists=True,
        help="YAML config listing the signal/background datasets (defaults to calratiotriggerbdt/core/samples.yaml)",
    ),
    daod: bool = typer.Option(False, "--daod", help="Compare DAOD models with and without jet width on one delivery."),
    training_dir: Optional[Path] = typer.Option(None, "--training-dir", help="Fetch outputs used to train this model."),
    veto_model: Optional[Path] = typer.Option(
        None, "--model", "-m",
        help="Trained veto BDT to score (defaults to rjbdt train's own default --output path). "
        "Not required with --fetch-only. DAOD also loads the sibling _without_width model.",
    ),
    num_files_multiplier: int = typer.Option(
        3, "--num-files-multiplier",
        help="Multiply the configured file limits when using --limited-events.",
    ),
    all_events: bool = typer.Option(
        True, "--all-events/--limited-events",
        help="Score all held-out events (default), or up to 10,000 per dataset with --limited-events.",
    ),
    report_path: Optional[Path] = typer.Option(
        None, "--report-path", "-r",
        help="Where to write the results report (self-contained HTML)",
    ),
    fetch_only: bool = typer.Option(
        False, "--fetch-only",
        help="Download scoring inputs without running the scan.",
    ),
    workers: Optional[int] = typer.Option(
        None, "--workers", "-j",
        help="Parallel worker processes for scoring files (defaults to one per CPU core)",
    ),
    checkpoint_dir: Optional[Path] = typer.Option(
        None, "--checkpoint-dir",
        help="Directory for per-file scoring checkpoints.",
    ),
    resume: bool = typer.Option(
        True, "--resume/--no-resume",
        help="Reuse per-file results already in --checkpoint-dir. --no-resume rescores "
        "everything, still writing checkpoints as it goes",
    ),
    version: Optional[str] = typer.Option(
        None, "--version", help="Version recorded in reports and ServiceX names (default: package version).",
    ),
    verbosity: int = typer.Option(0, "--verbose", "-v", count=True, help="-v for INFO, -vv for DEBUG"),
):
    """Score the veto BDT and the current trigger emulation on held-out data, and write a report."""
    set_logging(verbosity)
    veto_model = veto_model or (DEFAULT_DAOD_MODEL_PATH if daod else DEFAULT_VETO_MODEL_PATH)
    report_path = report_path or report_path_for("test", daod)

    from calratiotriggerbdt.core.debug_logs import record_report_debug_logs
    from calratiotriggerbdt.core.versioning import using_run_version

    with using_run_version(version), record_report_debug_logs(report_path if not fetch_only else None):
        from dataclasses import replace

        import calratiotriggerbdt.test.queries as queries
        import calratiotriggerbdt.test.veto_emulation as veto_emulation
        from calratiotriggerbdt.core.config import load_config

        if not fetch_only:
            models = [veto_model]
            if daod:
                models.append(without_width_path(veto_model))
            for path in models:
                if not path.is_file():
                    raise typer.BadParameter(f"Trained veto BDT not found: {path}", param_hint="--model")
            if daod:
                _validate_pair(*models)

            if not veto_emulation.track_model_path.exists():
                raise typer.BadParameter(
                    f"Track-pileup model not found: {veto_emulation.track_model_path}\n"
                    "It is expected alongside this checkout, at "
                    "../calratio-trackbdt-run3/models/track_pileup_xgb.json",
                    param_hint="track model",
                )

        config = load_config(config_file)
        select_input_format(config, daod)
        if training_dir is not None:
            config.output_dir = training_dir
        if checkpoint_dir is None:
            mode = "all" if all_events else "limited"
            checkpoint_dir = Path(f"test_checkpoints_inclusive_{mode}")
            legacy_dir = Path(f"results_checkpoints_inclusive_{mode}")
            if not checkpoint_dir.exists() and legacy_dir.is_dir():
                checkpoint_dir = legacy_dir
        if all_events:
            config = replace(config, num_files=None, num_files_overrides={})
        else:
            config = replace(
                config,
                num_files=None if config.num_files is None else config.num_files * num_files_multiplier,
                num_files_overrides={d: n * num_files_multiplier for d, n in config.num_files_overrides.items()},
            )

        print(f"Fetching {config.input_format.upper()} inputs from {len(config.datasets())} datasets")
        delivered = queries.deliver_all(queries.build_samples(config), config)
        print(f"Delivered {len(delivered)} datasets")

        if fetch_only:
            return

        scans = []
        for path in models:
            veto_emulation.veto_model_path = path
            veto_emulation._veto_bdt = None
            directory = checkpoint_dir
            if daod:
                # Retraining at the same path must not silently reuse old scores.
                digest = sha256(path.read_bytes()).hexdigest()
                directory = checkpoint_dir / f"{path.stem}-{digest}"
            print(f"Scoring {path}")
            scans.append(_scan_with_progress(
                config, delivered, all_events, workers, directory, resume,
            ))

        from calratiotriggerbdt.test.report import render_report

        render_report(scans[0], report_path, without_width=scans[1] if daod else None)
        print(f"Report written to {report_path.resolve()}")


def _validate_pair(primary, companion):
    import xgboost as xgb

    from calratiotriggerbdt.core.processing import FEATURES

    for path, expected in [(primary, FEATURES), (companion, [f for f in FEATURES if f != "jet_width"])]:
        model = xgb.Booster()
        model.load_model(str(path))
        if model.feature_names != expected:
            raise typer.BadParameter(
                f"Unexpected features in {path}. Rebuild both models with rjbdt train --daod.",
                param_hint="--model",
            )


def _scan_with_progress(config, delivered, all_events, workers, checkpoint_dir, resume):
    from calratiotriggerbdt.test.scan import run_scan

    with Progress("{task.description}", BarColumn(), MofNCompleteColumn(), TimeElapsedColumn()) as progress:
        checking = progress.add_task("Checking held-out files and checkpoints", total=len(config.datasets()))
        datasets = progress.add_task("Scoring datasets", visible=False)
        files = progress.add_task("Scoring files", visible=False)
        workers_task = progress.add_task("Workers busy", visible=False)
        dataset_files = {}

        def show_plan(pending, total_datasets, resumed):
            progress.remove_task(checking)
            print(f"{total_datasets} datasets: {resumed} files restored, {pending} to score", flush=True)
            progress.update(datasets, total=total_datasets, visible=True)
            progress.update(files, completed=resumed, total=resumed + pending, visible=True)

        def file_done(name, completed, total):
            if name not in dataset_files:
                dataset_files[name] = progress.add_task(name, total=total)
            progress.update(dataset_files[name], completed=completed)
            progress.advance(files)

        def dataset_done(name):
            if name in dataset_files:
                progress.remove_task(dataset_files.pop(name))
            progress.advance(datasets)
            if not progress.console.is_terminal:
                print(f"Scored {name}", flush=True)

        return run_scan(
            config, SCORE_CUTS, delivered, all_events=all_events, max_workers=workers,
            checkpoint_dir=checkpoint_dir, resume=resume, on_plan=show_plan,
            on_dataset=dataset_done, on_file_progress=file_done,
            on_resume_progress=lambda done, total: progress.update(checking, completed=done, total=total),
            on_worker_activity=lambda active, total: progress.update(
                workers_task, completed=active, total=total, visible=True),
        )


if __name__ == "__main__":
    app()
