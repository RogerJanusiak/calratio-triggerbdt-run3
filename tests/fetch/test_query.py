from calratiotriggerbdt import __version__

from pathlib import Path

import xgboost as xgb
from servicex import Sample

from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.fetch.query import build_sample, load_track_model

TINY_MODEL_PATH = Path(__file__).parent / "fixtures" / "tiny_model.json"


def test_load_track_model_returns_usable_booster():
    model = load_track_model(TINY_MODEL_PATH)

    assert isinstance(model, xgb.Booster)


def test_build_sample_sets_name_dataset_and_num_files():
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.some_name"
    config = FetchConfig(num_files=1, num_files_overrides={dataset: 5})

    sample = build_sample("0001_JZ4", dataset, is_signal=False, config=config)

    assert isinstance(sample, Sample)
    assert sample.Name == f"run3_triggerbdt_AOD_{__version__}_fetch_0001_JZ4"
    assert sample.Dataset.dataset == dataset
    assert sample.Dataset.num_files == 5
    assert sample.Query is not None


def test_build_sample_requests_full_rucio_dataset_without_limit():
    dataset = "user.someone:user.someone.crbdt.02.train.x"
    sample = build_sample("0001_x", dataset, is_signal=True, config=FetchConfig(num_files=None))

    assert sample.Dataset.dataset == dataset
    assert sample.Dataset.num_files is None
