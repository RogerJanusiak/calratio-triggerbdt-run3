import pytest
import typer

from calratiotriggerbdt import __version__
from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.core.query import servicex_name
from calratiotriggerbdt.core.report import write_report
from calratiotriggerbdt.core.versioning import get_run_version, using_run_version, validate_release_tag
from calratiotriggerbdt.fetch.query import build_sample
from calratiotriggerbdt.test.queries import build_samples, dataset_name


def test_run_version_defaults_to_package_version():
    assert get_run_version() == __version__
    assert servicex_name('0001_JZ2', 'aod', step='fetch') == f'run3_triggerbdt_AOD_{__version__}_fetch_0001_JZ2'


@pytest.mark.parametrize('input_format', ['aod', 'daod'])
def test_override_versions_both_query_paths_and_result_lookup_names(input_format):
    config = FetchConfig(input_format=input_format, background=['mc:mc.801167.JZ2'])
    with using_run_version('2.3.4-study'):
        prefix = f'run3_triggerbdt_{input_format.upper()}_2.3.4-study'
        fetch = build_sample('0001_JZ2', config.background[0], False, config)
        assert fetch.Name == f'{prefix}_fetch_0001_JZ2'
        assert build_samples(config)[0].Name == f'{prefix}_test_0001_JZ2'
        assert dataset_name(1, 'JZ2', input_format) == f'{prefix}_test_0001_JZ2'
        assert servicex_name('0', input_format, step='preselection') == f'{prefix}_preselection_0'
    assert get_run_version() == __version__


@pytest.mark.parametrize('version', ['', 'a/b', '../1.0', '1.0 space', '<script>', '1.0\n'])
def test_invalid_run_versions_are_rejected_before_queries(version):
    with pytest.raises(typer.BadParameter), using_run_version(version):
        pytest.fail('invalid version was accepted')
    assert get_run_version() == __version__


def test_run_version_restored_after_failure():
    with pytest.raises(RuntimeError), using_run_version('test-run'):
        raise RuntimeError('failed')
    assert get_run_version() == __version__


def test_release_tag_must_match_actual_package_even_during_override():
    with using_run_version('experimental'):
        assert validate_release_tag(__version__) == __version__
        for tag in [f'v{__version__}', f'v.{__version__}', 'experimental', '0.0.0']:
            with pytest.raises(ValueError, match='must match package version'):
                validate_release_tag(tag)


def test_combining_preserves_versions_and_removes_legacy_debug_logs(tmp_path):
    from calratiotriggerbdt.pages.combine import combine_reports

    paths = []
    for command, version in [('fetch', '1.0.0'), ('train', '2.0.0'), ('test', '3.0.0')]:
        path = tmp_path / f'{command}.html'
        with using_run_version(version):
            write_report(path, command, command, [], {})
        legacy = ('<main><div class="wrap"><section class="card debug-logs">'
                  f'<h2>Full debug logs</h2><pre>{command} debug output</pre></section></div></main>')
        path.write_text(path.read_text().replace('</body>', legacy + '</body>'))
        paths.append(path)
    output = tmp_path / 'combined.html'
    combine_reports(*paths, output)
    document = output.read_text()
    for command, version in [('fetch', '1.0.0'), ('train', '2.0.0'), ('test', '3.0.0')]:
        assert f'data-run-version="{version}"' in document
        assert f'{command} debug output' not in document
    assert 'Full debug logs' not in document
    assert '<nav class="report-navigation"' in document
    assert '<section id="fetch" data-report-page>' in document
    assert '<section id="train" data-report-page hidden>' in document
    assert '<section id="results" data-report-page hidden>' in document
