from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from calratiotriggerbdt.pages.combine import combine_reports
from calratiotriggerbdt.core.report_paths import report_path_for

app = typer.Typer()
console = Console()


@app.command()
def pages(
    daod: bool = typer.Option(False, "--daod", help="Build the DAOD page from pages/run3_daod_*_report.html."),
    fetch_report: Optional[Path] = typer.Option(
        None, "--fetch-report",
        help="rjbdt fetch's report - skipped if it doesn't exist",
    ),
    train_report: Optional[Path] = typer.Option(
        None, "--train-report",
        help="rjbdt train's report - skipped if it doesn't exist",
    ),
    test_report: Optional[Path] = typer.Option(
        None, "--test-report", "--results-report",
        help="Report produced by rjbdt test - skipped if it doesn't exist",
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o",
        help="Combined HTML under pages/site/ (index.html for AOD, daod.html for DAOD).",
    ),
) -> None:
    """Combine the fetch, train and test reports into one HTML file."""
    fetch_report = fetch_report or report_path_for("fetch", daod)
    train_report = train_report or report_path_for("train", daod)
    test_report = test_report or report_path_for("test", daod)
    output = output or Path("pages/site") / ("daod.html" if daod else "index.html")
    written = combine_reports(fetch_report, train_report, test_report, output, daod=daod)

    if not written:
        console.print("[yellow]No reports found - nothing written[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"[green]✓[/green] Wrote {', '.join(written)} to {output.resolve()}")
    missing = {"fetch", "train", "results"} - set(written)
    if missing:
        console.print(f"[dim]Skipped (not found): {', '.join(sorted(missing))}[/dim]")


if __name__ == "__main__":
    app()
