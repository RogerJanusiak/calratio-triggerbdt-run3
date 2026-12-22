from pathlib import Path
from typing import Optional

import typer

from calratiotriggerbdt.core.config import (
    DEFAULT_DAOD_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_VETO_MODEL_PATH,
    set_logging,
)
from calratiotriggerbdt.core.report_paths import report_path_for

app = typer.Typer()


@app.command()
def train(
    input_dir: Path = typer.Argument(
        DEFAULT_OUTPUT_DIR, exists=True, file_okay=False, dir_okay=True,
        help="Directory of fetch's output (all *.parquet files are used, "
        "defaults to the fetch default output dir)",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Path to save the trained model (XGBoost JSON format). "
        "DAOD also saves a sibling model with _without_width before the extension.",
    ),
    config_file: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        exists=True,
        help="YAML config to read background_xsec/luminosity_fb from, for "
        "cross-section-weighting background training rows across JZ slices "
        "(defaults to samples_daod.yaml with --daod, samples.yaml otherwise)",
    ),
    plot_dir: Optional[Path] = typer.Option(
        None,
        "--plot-dir",
        help="If set, also save the diagnostic plots here as standalone PNGs",
    ),
    report_path: Optional[Path] = typer.Option(
        None,
        "--report-path",
        "-r",
        help="Where to write the training report (self-contained HTML with "
        "the training log and diagnostic plots)",
    ),
    report: bool = typer.Option(
        True,
        "--report/--no-report",
        help="Write the training report (on by default)",
    ),
    daod: bool = typer.Option(
        False, "--daod", help="Train DAOD models with and without jet width.",
    ),
    gev_cut: bool = typer.Option(
        False,
        "--gev-cut",
        help="Restrict training to jets passing the trigger's GEV cut "
        "(default: train on all jets)",
    ),
    calratio_cut: bool = typer.Option(
        False,
        "--calratio-cut",
        help="Restrict training to jets passing the trigger's CalRatio cut "
        "(default: train on all jets)",
    ),
    weight_background: bool = typer.Option(
        False,
        "--weight-background/--no-weight-background",
        help="Cross-section-weight background rows in the training split "
        "(default: off, so the BDT trains on all backgrounds flat/"
        "unweighted). Validation is always cross-section-weighted "
        "regardless of this setting.",
    ),
    feature_config: Optional[Path] = typer.Option(None, "--feature-config", exists=True),
    model_seed: Optional[int] = typer.Option(
        None, "--model-seed", min=0, help="XGBoost seed. The event split stays fixed.",
    ),
    version: Optional[str] = typer.Option(
        None, "--version", help="Version recorded in reports and ServiceX names (default: package version).",
    ),
    verbosity: int = typer.Option(
        0, "--verbose", "-v", count=True, help="-v for INFO, -vv for DEBUG"
    ),
):
    set_logging(verbosity)
    if feature_config and output is None:
        raise typer.BadParameter("Specify --output for study models")
    output = output or (DEFAULT_DAOD_MODEL_PATH if daod else DEFAULT_VETO_MODEL_PATH)
    report_path = report_path or report_path_for("train", daod)

    from calratiotriggerbdt.core.versioning import using_run_version

    with using_run_version(version):
        from calratiotriggerbdt.core.config import load_study_config

        from .training import train as run_train

        config = load_study_config(config_file, daod)

        run_train(
            input_dir,
            output,
            plot_dir,
            report_path=report_path if report else None,
            apply_gev_cut=gev_cut,
            apply_calratio_cut=calratio_cut,
            background_xsec=config.background_xsec,
            luminosity_fb=config.luminosity_fb,
            weight_background=weight_background,
            daod=daod,
            **({"model_seed": model_seed} if model_seed is not None else {}),
            **({"feature_config": feature_config} if feature_config else {}),
        )

if __name__ == "__main__":
    app()
