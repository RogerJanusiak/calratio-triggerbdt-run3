"""Default filenames shared by report writers and the website builder."""
from pathlib import Path


def report_path_for(stage: str, daod: bool) -> Path:
    study = "daod" if daod else "aod"
    return Path("pages") / f"run3_{study}_{stage}_report.html"
