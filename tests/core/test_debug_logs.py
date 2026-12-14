import logging
import sys

import pytest
from typer.testing import CliRunner

from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.core.debug_logs import capture_debug_logs, record_report_debug_logs
from calratiotriggerbdt.core.report import write_report


def test_debug_capture_keeps_terminal_verbosity_and_restores_logging(capsys):
    logger = logging.getLogger('rjbdt_capture_test')
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    root = logging.getLogger()
    root_level = root.level
    console = logging.StreamHandler(sys.stderr)
    root.addHandler(console)
    root.setLevel(logging.WARNING)
    try:
        with capture_debug_logs() as logs:
            logger.debug('debug detail')
            logger.warning('warning detail')
            print('standard output')
            print('standard error', file=sys.stderr)
        assert 'debug detail' in logs.getvalue()
        assert 'DEBUG' in logs.getvalue()
        assert logs.getvalue().count('warning detail') == 1
        assert 'standard output' in logs.getvalue()
        assert 'standard error' in logs.getvalue()
        terminal = capsys.readouterr()
        assert 'debug detail' not in terminal.err
        assert 'warning detail' in terminal.err
        assert logger.level == logging.INFO
        assert root.level == logging.WARNING
        assert console.level == logging.NOTSET
    finally:
        root.removeHandler(console)
        root.setLevel(root_level)
        logger.setLevel(previous_level)


def test_unchanged_report_is_not_relabelled_with_logs_from_failed_run(tmp_path):
    path = tmp_path / 'report.html'
    path.write_text('previous report')
    with pytest.raises(ValueError), record_report_debug_logs(path):
        raise ValueError('failed before writing a report')
    assert path.read_text() == 'previous report'


@pytest.mark.parametrize('version', [None, '2.3.4-study'])
@pytest.mark.parametrize('command', ['fetch', 'train', 'test'])
def test_each_command_embeds_full_debug_and_console_logs(monkeypatch, tmp_path, command, version):
    from calratiotriggerbdt.cli import app

    monkeypatch.chdir(tmp_path)
    module = {'fetch': 'fetch.fetch', 'train': 'train.train', 'test': 'test.test'}[command]
    monkeypatch.setattr(f'calratiotriggerbdt.{module}.set_logging', lambda verbosity: None)
    model = tmp_path / 'model.json'
    model.touch()
    config = FetchConfig(output_dir=tmp_path, track_model=model)
    monkeypatch.setattr('calratiotriggerbdt.core.config.load_config', lambda path: config)
    path = tmp_path / f'{command}.html'

    def write_fake_report(*args, **kwargs):
        logging.getLogger('rjbdt_log_test').debug('private debug detail <tag>')
        print('run stdout')
        print('run stderr', file=sys.stderr)
        write_report(path, command, 'Report', [], {})
        logging.getLogger('rjbdt_log_test').debug('after report generation')
        return (1, 0)

    if command == 'fetch':
        monkeypatch.setattr('calratiotriggerbdt.fetch.query.load_track_model', lambda path: None)
        monkeypatch.setattr('calratiotriggerbdt.core.config.build_fetch_plan', lambda *args: ([], 0))
        monkeypatch.setattr('calratiotriggerbdt.fetch.check.write_check_report', write_fake_report)
        args = ['fetch']
    elif command == 'train':
        monkeypatch.setattr('calratiotriggerbdt.train.training.train', write_fake_report)
        args = ['train', str(tmp_path)]
    else:
        monkeypatch.setattr('calratiotriggerbdt.test.veto_emulation.track_model_path', model)
        monkeypatch.setattr('calratiotriggerbdt.test.queries.deliver_all', lambda *args: {'fake': []})
        monkeypatch.setattr('calratiotriggerbdt.test.scan.run_scan', lambda *args, **kwargs: {})
        monkeypatch.setattr('calratiotriggerbdt.test.report.render_report', write_fake_report)
        args = ['test', '--model', str(model)]
    version_args = [] if version is None else ['--version', version]
    result = CliRunner().invoke(app, [*args, '--report-path', str(path), *version_args])
    assert result.exit_code == 0, result.output
    document = path.read_text()
    from calratiotriggerbdt import __version__
    assert f'data-run-version="{version or __version__}"' in document
    assert f'data-package-version="{__version__}"' in document
    assert f'Run version: {version or __version__}; Package version: {__version__}' in document
    assert document.count('<h2>Full debug logs</h2>') == 1
    for text in ['private debug detail &lt;tag&gt;', 'run stdout', 'run stderr',
                 'after report generation', 'Run started:', 'Run finished:']:
        assert text in document
    assert 'private debug detail' not in result.output


def test_worker_returns_its_logs_with_the_scoring_result(monkeypatch):
    from calratiotriggerbdt.test.scan import _process_file_with_logs

    def score(*args):
        logging.getLogger('worker_test').debug('worker debug detail')
        print('worker stdout')
        return {'result': 'scored'}

    monkeypatch.setattr('calratiotriggerbdt.test.scan._process_file', score)
    result, logs = _process_file_with_logs()
    assert result == {'result': 'scored'}
    assert 'worker debug detail' in logs
    assert 'worker stdout' in logs


def test_full_logs_keep_servicex_details_hidden_by_terminal_summary():
    from calratiotriggerbdt.core.query import _DeliveryFailures

    logger = logging.getLogger('servicex.query_core')
    summary = _DeliveryFailures()
    logger.addFilter(summary)
    try:
        with capture_debug_logs(echo=False) as logs:
            logger.error('Transform "sample" completed with failures: 1/2 files failed.')
            logger.error('Transform Request id: request-id')
        assert '1/2 files failed' in logs.getvalue()
        assert 'Transform Request id: request-id' in logs.getvalue()
    finally:
        logger.removeFilter(summary)
