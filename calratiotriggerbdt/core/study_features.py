"""Shared per-jet feature contract. Only load explicitly trusted Python files."""
import hashlib
import json
from pathlib import Path
import re
import runpy

import awkward as ak
import numpy as np

from .processing import FEATURES, track_features

VERSION = 2
TRACKS = dict(pt="pt", eta="eta", phi="phi", d0="d0", qOverP="qOverP",
              delta_z0="delta_z0", theta="raw_theta", pileup_score="score")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def training_digest(directory):
    return fingerprint({p.name: digest(p) for pat in ("*.parquet", "*_n_events.json")
                        for p in directory.glob(pat)})


def standard(daod):
    return [f for f in FEATURES if daod or f != "jet_width"]


def flatten_inputs(jets, tracks, dr):
    fields = {"jet_" + key: getattr(jets, key)
              for key in ("pt", "eta", "phi", "timing", "width", "emf")}
    fields.update({"track_" + key: getattr(tracks, attr) for key, attr in TRACKS.items()})
    fields["track_dr"] = dr
    return {k: ak.flatten(v, axis=1) for k, v in fields.items()}


class FeatureSet:
    def __init__(self, daod, module=None):
        self.standard = standard(daod)
        self.module_hash = digest(module) if module else None
        self.recipes = runpy.run_path(str(module))["FEATURES"] if module else {}
        inputs = set(self.standard) | {"jet_phi", "track_dr"} | {"track_" + k for k in TRACKS}
        reserved = set("signal weight eval_weight runNumber eventNumber event_idx dsid is_signal tag full".split())
        for name, (deps, fn) in self.recipes.items():
            if (not re.fullmatch(r"[A-Za-z_]\w*", name) or name in inputs or name in FEATURES
                    or name in reserved
                    or not callable(fn) or not deps or not set(deps) <= inputs):
                raise ValueError(f"Invalid feature or inputs: {name} {deps}")
            inputs.add(name)
        self.names = self.standard + list(self.recipes)

    def validate(self, names):
        if (not isinstance(names, list) or not names or len(names) != len(set(names))
                or not set(names) <= set(self.names)):
            raise ValueError(f"Invalid feature selection {names}")

    def evaluate(self, data):
        columns = track_features(
            data["jet_pt"], data["track_pt"], data["track_pileup_score"], data["track_dr"],
        )
        names = set(data.fields if isinstance(data, ak.Array) else data)
        for name in self.standard:
            if name not in columns:
                columns[name] = data[name]
        for name, (deps, fn) in self.recipes.items():
            if not set(deps) <= names | columns.keys():
                raise ValueError(f"Missing cached input for {name}: {deps}")
            values = fn(*(columns[d] if d in columns else data[d] for d in deps))
            array = ak.to_numpy(values, allow_missing=False)
            if (array.shape != (len(data["jet_pt"]),) or array.dtype.kind not in "biuf"
                    or np.isinf(array).any()):
                raise ValueError(f"{name} must return one numeric value per jet")
            columns[name] = array
        return columns


def selection(path, daod):
    obj = json.loads(path.read_text())
    if obj["protocol_version"] != VERSION:
        raise ValueError("Unsupported study protocol")
    module = path.parent / obj["module"] if obj.get("module") else None
    fs = FeatureSet(daod, module)
    fs.validate(obj["features"])
    return fs, obj["features"]
