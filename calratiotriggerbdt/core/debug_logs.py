"""Capture Python debug records and console output for self-contained reports."""

import html
import io
import logging
import sys
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path


_active_handlers = []


def record_suppressed_log(record):
    """Retain ServiceX records that the terminal summary deliberately hides."""
    for handler in tuple(_active_handlers):
        handler.handle(record)


class _Tee:
    def __init__(self, console, buffer):
        self.console = console
        self.buffer = buffer

    def write(self, text):
        self.buffer.write(text)
        return self.console.write(text)

    def flush(self):
        self.console.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


@contextmanager
def capture_debug_logs(*, echo=True):
    buffer = io.StringIO()
    root = logging.getLogger()
    loggers = [root] + [item for item in logging.root.manager.loggerDict.values()
                        if isinstance(item, logging.Logger)]
    levels = {logger: logger.level for logger in loggers}
    handlers = {handler: handler.level for logger in loggers for handler in logger.handlers}
    capture = logging.StreamHandler(buffer)
    capture.setLevel(logging.DEBUG)
    capture.setFormatter(logging.Formatter('%(asctime)s %(levelname)s [%(processName)s] %(name)s: %(message)s'))
    # Keep terminal verbosity unchanged while recording DEBUG regardless of -v.
    for handler, level in handlers.items():
        handler.setLevel(max(level, root.level) if echo else logging.CRITICAL + 1)
    for logger in loggers:
        logger.setLevel(logging.DEBUG)
    targets = [root] + [logger for logger in loggers if logger is not root and not logger.propagate]
    for logger in targets:
        logger.addHandler(capture)
    _active_handlers.append(capture)
    try:
        with redirect_stdout(_Tee(sys.stdout, buffer) if echo else buffer), \
             redirect_stderr(_Tee(sys.stderr, buffer) if echo else buffer):
            yield buffer
    finally:
        _active_handlers.remove(capture)
        for logger in targets:
            logger.removeHandler(capture)
        for logger, level in levels.items():
            logger.setLevel(level)
        for handler, level in handlers.items():
            handler.setLevel(level)
        capture.close()


@contextmanager
def record_report_debug_logs(report_path):
    """Append logs only to a report written by this invocation."""
    if report_path is None:
        yield
        return
    path = Path(report_path)
    previous = path.stat().st_mtime_ns if path.exists() else None
    with capture_debug_logs() as logs:
        from calratiotriggerbdt import __version__
        from calratiotriggerbdt.core.versioning import get_run_version

        print(f"Run started: {datetime.now(timezone.utc).isoformat()}", file=logs)
        print(f"Run version: {get_run_version()}; Package version: {__version__}", file=logs)
        print(f"Command: {sys.argv!r}\nWorking directory: {Path.cwd()}", file=logs)
        try:
            yield
        except BaseException:
            traceback.print_exc(file=logs)
            raise
        finally:
            print(f"Run finished: {datetime.now(timezone.utc).isoformat()}", file=logs)
            if path.exists() and path.stat().st_mtime_ns != previous:
                document = path.read_text(encoding='utf-8')
                section = ('<main><div class="wrap"><section class="card debug-logs">'
                           '<h2>Full debug logs</h2><details><summary>Show full run log</summary>'
                           f'<pre class="log">{html.escape(logs.getvalue())}</pre>'
                           '</details></section></div></main>')
                path.write_text(document.replace('</body>', section + '\n</body>', 1), encoding='utf-8')
