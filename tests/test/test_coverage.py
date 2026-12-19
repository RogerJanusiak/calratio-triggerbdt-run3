from html.parser import HTMLParser
from unittest.mock import patch

import numpy as np
import pytest

from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.test import report
from calratiotriggerbdt.test.queries import dataset_name
from calratiotriggerbdt.test.report import build_coverage_section, render_report
from calratiotriggerbdt.test.scan import JET_PT_BINS, run_scan
from calratiotriggerbdt.test.split import MissingTrainingMetadata
from calratiotriggerbdt.test.utils import WeightedCounter


class CoverageTable(HTMLParser):
    def __init__(self, document):
        super().__init__()
        self.rows = []
        self.cell = None
        self.feed(document)

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.rows.append([])
        elif tag == 'td':
            self.cell = ''

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag == 'td':
            self.rows[-1].append(self.cell)
            self.cell = None


def _scored_result(is_signal):
    current, veto = WeightedCounter(), WeightedCounter(1)
    for counter in (current, veto):
        counter.add(np.ones(10), [np.arange(10) < 3])
    return dict(inclusive_count=10, inclusive_weight_sq=10., raw_sum_of_weights=10.,
                event_count=10, is_signal=is_signal, trigger_counter=current, veto_counter=veto,
                jet_pt_sum_w=np.zeros(len(JET_PT_BINS) - 1),
                jet_pt_sum_w_sq=np.zeros(len(JET_PT_BINS) - 1))


def _run_with_delivery(monkeypatch, *, skip_reason=None, all_events=False):
    signal, background, missing = 'mc:mc.mH125_mS55_ct1', 'mc:mc.801167.JZ2', 'mc:mc.801168.JZ3'
    config = FetchConfig(
        signal=[signal], background=[background, missing], num_files=1,
        num_files_overrides={background: 4, missing: 2},
        file_lists={signal: ['sig.root'], background: ['bg1.root', 'bg2.root', 'bg3.root', 'bg4.root'],
                    missing: ['missing1.root', 'missing2.root']},
        background_xsec={801167: dict(cross_section_pb=1., filter_efficiency=1.)},
    )
    delivered = {dataset_name(1, 'mH125_mS55_ct1', 'aod'): ['sig.root'],
                 dataset_name(2, 'JZ2', 'aod'): ['bg1.root', 'bg2.root']}
    if skip_reason is not None:
        delivered[dataset_name(3, 'JZ3', 'aod')] = ['missing1.root', 'missing2.root']

    def heldout(files, directory, dataset, *args, **kwargs):
        if dataset == missing and skip_reason == 'metadata':
            raise MissingTrainingMetadata('missing training IDs')
        if dataset == missing and skip_reason == 'heldout':
            return []
        return [(file, None) for file in files]

    def score(jobs, *args):
        for name, dataset, is_signal, file, entries in jobs:
            yield name, None if dataset == missing else _scored_result(is_signal)

    monkeypatch.setattr('calratiotriggerbdt.test.scan.heldout_files', heldout)
    monkeypatch.setattr('calratiotriggerbdt.test.scan._run_on_process_pool', score)
    return run_scan(config, np.array([0.5]), delivered, all_events=all_events), signal, background, missing


def test_full_rucio_coverage_does_not_use_training_file_counts(monkeypatch):
    scan, signal, background, missing = _run_with_delivery(monkeypatch, all_events=True)
    assert scan['file_coverage'] == {signal: (1, None), background: (2, None), missing: (0, None)}


def test_missing_and_partial_delivery_are_visible_beside_aggregate_roc(monkeypatch, tmp_path):
    scan, signal, background, missing = _run_with_delivery(monkeypatch)
    assert scan['file_coverage'] == {signal: (1, 1), background: (2, 4), missing: (0, 2)}
    assert set(scan['per_dataset']) == {signal, background}
    path = tmp_path / 'report.html'
    with patch.object(report, 'build_roc_figure', wraps=report.build_roc_figure) as plot:
        render_report(scan, path)
    document = path.read_text()
    assert 'Incomplete dataset coverage.' in document
    assert '>Contributing datasets (incomplete coverage)</option>' in document
    assert '>All datasets</option>' not in document
    assert document.index('Dataset coverage') < document.index('<select id="roc-dataset"')
    rows = {row[0]: row[1:] for row in CoverageTable(document).rows if row}
    assert rows[signal] == ['signal', '1 / 1', 'Included', 'Scored; full delivery']
    assert rows[background] == ['background', '2 / 4', 'Included', 'Scored; partially delivered']
    assert rows[missing] == ['background', '0 / 2', 'Excluded', 'No delivery; no usable files delivered']
    assert '2 of 3 configured datasets included' in document
    # Reporting coverage must preserve both existing ROC calculations.
    assert plot.call_args_list[0].args[:4] == (
        scan['full_trigger']['veto_signal'], scan['full_trigger']['veto_background'],
        scan['full_trigger']['current_trigger_signal'], scan['full_trigger']['current_trigger_background'])
    assert plot.call_args_list[1].args[:4] == (
        scan['veto_signal'], scan['veto_background'], scan['current_trigger_signal'], scan['current_trigger_background'])


@pytest.mark.parametrize('reason, expected', [
    ('metadata', 'Skipped due to missing training metadata'),
    ('heldout', 'No held-out events'),
    ('empty', 'No held-out events'),
])
def test_skipped_datasets_show_reason_even_when_all_files_were_delivered(monkeypatch, reason, expected):
    scan, signal, background, missing = _run_with_delivery(monkeypatch, skip_reason=reason)
    assert scan['file_coverage'][missing] == (2, 2)
    assert scan['dataset_status'][missing] == expected
    assert missing not in scan['per_dataset']
    section, label = build_coverage_section(scan)
    rows = {row[0]: row[1:] for row in CoverageTable(section).rows if row}
    assert rows[missing] == ['background', '2 / 2', 'Excluded', expected + '; full delivery']
    assert 'incomplete coverage' in label


def test_unknown_requested_count_does_not_claim_complete_delivery():
    did = 'mc:mc.801167.JZ2'
    scan = dict(dataset_status={did: 'Scored'}, per_dataset={did: ()},
                signal_datasets=[], file_coverage={did: (3, None)})
    section, label = build_coverage_section(scan)
    assert label == 'Contributing datasets (coverage unverified)'
    assert '3 / unknown' in section
    assert 'complete delivery cannot be confirmed' in section


def test_complete_delivery_has_no_incomplete_warning():
    did = 'mc:mc.801167.JZ2'
    scan = dict(dataset_status={did: 'Scored'}, per_dataset={did: ()},
                signal_datasets=[], file_coverage={did: (4, 4)})
    section, label = build_coverage_section(scan)
    assert label == 'All datasets'
    assert 'class="warnings"' not in section
    assert '1 of 1 configured datasets included' in section


def test_coverage_escapes_dataset_and_skip_reason():
    did = '<dataset>'
    scan = dict(dataset_status={did: '<reason>'}, per_dataset={}, signal_datasets=[], file_coverage={did: (0, 2)})
    section, _label = build_coverage_section(scan)
    assert '&lt;dataset&gt;' in section
    assert '&lt;reason&gt;' in section
    assert '<dataset>' not in section
    assert '<reason>' not in section


def test_width_comparison_uses_trigger_limit_and_reports_signed_gain(monkeypatch, tmp_path):
    from copy import deepcopy

    scan, _, _, _ = _run_with_delivery(monkeypatch)
    companion = deepcopy(scan)
    for result, efficiency in [(scan, 0.47), (companion, 0.42)]:
        for view in (result, result["full_trigger"]):
            view["veto_signal"].fired_weight[:] = efficiency * view["veto_signal"].total_weight
    path = tmp_path / "paired.html"
    render_report(scan, path, without_width=companion)
    document = path.read_text()
    for stage in ("Full trigger", "After preselection"):
        assert f"{stage} · Jet width effect +5.0000 percentage points" in document
    assert "Without jet width" in document
    assert "+17.0000 pp" in document
    assert "Incomplete dataset coverage" in document
    companion["heldout_digest"] = "different"
    with pytest.raises(ValueError, match="identical held-out"):
        render_report(scan, path, without_width=companion)


def test_width_comparison_selects_cuts_independently():
    def counter(values):
        result = WeightedCounter(len(values))
        result.total_weight = 100
        result.fired_weight[:] = values
        return result

    primary = (counter([90, 60, 45]), counter([20, 10, 5]), counter([50]), counter([10]))
    companion = (counter([95, 70, 55]), counter([30, 11, 8]))
    table = report._width_comparison("Full trigger", [.1, .2, .3], primary, companion)
    assert "+5.0000 percentage points" in table
    assert "With jet width</td><td>0.2" in table
    assert "Without jet width</td><td>0.3" in table


def test_width_roc_draws_both_models_and_current_trigger():
    import matplotlib.pyplot as plt

    current = WeightedCounter()
    current.add(np.ones(2), [np.array([True, False])])
    other = WeightedCounter()
    other.add(np.ones(2), [np.array([True, True])])
    fig = report.build_roc_figure(current, current, current, current, True, without_width=(other, current))
    try:
        axes = fig.axes[0]
        labels = axes.get_legend_handles_labels()[1]
        assert labels[:2] == ["With jet width", "Without jet width"]
        assert labels[2].startswith("Current trigger")
        assert axes.containers[1].lines[0].get_ydata()[0] == 1.0
    finally:
        plt.close(fig)


def test_jz2_filter_keeps_other_backgrounds_and_both_width_models(monkeypatch, tmp_path):
    from copy import deepcopy

    scan, signal, jz2, jz3 = _run_with_delivery(monkeypatch)
    scan["dataset_status"][jz3] = "Scored"
    for view in (scan, scan["full_trigger"]):
        for did, weight in ((jz3, 2.), ("mc.801169.JZ4", 3.)):
            data = deepcopy(view["per_dataset"][jz2])
            for counter in data[1:]:
                counter.scale(weight / counter.total_weight)
            view["per_dataset"][did] = data
            view["veto_background"] += data[2]
            view["current_trigger_background"] += data[1]
    path = tmp_path / "report.html"
    with patch.object(report, "build_roc_figure", wraps=report.build_roc_figure) as plot:
        render_report(scan, path, without_width=deepcopy(scan))
    for call in plot.call_args_list[:2]:
        assert call.args[1].total_weight == call.args[3].total_weight == 5
        assert call.args[1].total_weight_sq == pytest.approx((2**2 + 3**2) / 20)
        assert call.kwargs["without_width"][1].total_weight == 5
    assert plot.call_args_list[2].args[1] is scan["full_trigger"]["veto_background"]
    document = path.read_text()
    assert document.index("datasets without JZ2") < document.index("datasets with JZ2")
