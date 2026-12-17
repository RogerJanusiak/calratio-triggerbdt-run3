import logging

import xgboost as xgb
from servicex import Sample

from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.core.event_query import build_event_query
from calratiotriggerbdt.core.query import deliver_all, servicex_dataset, servicex_name


def load_track_model(model_path) -> xgb.Booster:
    logging.info(f"Loading track-pileup model from {model_path}")
    model = xgb.Booster()
    model.load_model(str(model_path))
    return model


def build_query(config: FetchConfig, is_signal: bool):
    return build_event_query(config, is_signal, scoring=False)


def build_sample(name: str, dataset: str, is_signal: bool, config: FetchConfig) -> Sample:
    return Sample(
        Name=servicex_name(name, config.input_format, step="fetch"),
        Dataset=servicex_dataset(dataset, config),
        Query=build_query(config, is_signal),
    )

