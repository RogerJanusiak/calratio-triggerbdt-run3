"""Capture Python debug records and console output for worker diagnostics."""

import io
import logging
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout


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
