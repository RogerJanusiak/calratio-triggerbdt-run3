"""One version for report provenance, ServiceX names and releases."""

import html
import re
from contextlib import contextmanager
from contextvars import ContextVar

from calratiotriggerbdt import __version__

_run_version = ContextVar("rjbdt_run_version", default=None)


def get_run_version() -> str:
    return _run_version.get() or __version__


@contextmanager
def using_run_version(version=None):
    version = __version__ if version is None else version
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        import typer

        raise typer.BadParameter(
            "Use letters, numbers, dots, underscores or hyphens, starting with a letter or number.",
            param_hint="--version",
        )
    token = _run_version.set(version)
    try:
        yield version
    finally:
        _run_version.reset(token)


def version_metadata_html() -> str:
    version = html.escape(get_run_version())
    package = html.escape(__version__)
    return (f'<div class="meta report-version" data-run-version="{version}" '
            f'data-package-version="{package}">Run version: {version}'
            f' &middot; Package version: {package}</div>')


def validate_release_tag(tag: str) -> str:
    if tag != __version__:
        raise ValueError(f"Release tag {tag!r} must match package version {__version__!r}")
    return __version__
