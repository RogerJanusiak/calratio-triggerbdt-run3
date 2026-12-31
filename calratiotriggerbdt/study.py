"""Local-only study operations. No ServiceX delivery API is imported here."""
from dataclasses import asdict
import json
from pathlib import Path
from typing import Optional

import typer

from .core.config import L1_SEEDS, load_study_config, parse_dataset, sanitize_for_filename

app = typer.Typer()
OBS = {"average_mu": "interactions/crossing", "jet_pt": "GeV", "llp_pt": "GeV", "llp_Lxy": "mm"}


@app.command()
def capabilities(format: str = "aod", module: Optional[Path] = None,
                 as_json: bool = typer.Option(False, "--json")):
    from .core.study_features import VERSION, FeatureSet
    if format not in ("aod", "daod"):
        raise typer.BadParameter("Expected aod or daod")
    fs = FeatureSet(format == "daod", module)
    typer.echo(json.dumps(dict(protocol_version=VERSION, run="run3", format=format,
                               features=fs.names, observables=OBS, operations=["check", "train", "score"])))


def inspect_cache(config, training, cache, version, smoke):
    import uproot
    import pyarrow.parquet as pq
    from .test.split import training_ids
    records = list(json.loads((cache / ".servicex/db.json").read_text())["_default"].values())
    result, issues = {}, []
    seen = set()
    for i, (did, signal) in enumerate(config.datasets(), 1):
        info = parse_dataset(did, signal)
        stem = sanitize_for_filename(did)
        meta = json.loads((training / (stem + "_n_events.json")).read_text())
        if "reserved_events" not in meta or len(training_ids(training, did)) != meta["n_events"]:
            raise ValueError(f"Missing or duplicate reservations: {did}")
        tables = sorted(training.glob(stem + "_*.parquet"))
        if not tables or sum(pq.read_metadata(f).num_rows for f in tables) != meta["n_jets"]:
            raise ValueError(f"Incomplete training tables: {did}")
        title = f"run3_triggerbdt_{config.input_format.upper()}_{version}_test_{i:04d}_{info.tag}"
        matches = [x for x in records if x["title"] == title]
        if len(matches) != 1:
            raise ValueError(f"Expected one local cache entry for {title}, found {len(matches)}")
        record = matches[0]
        directory = cache / record["request_id"]
        files = sorted(directory.glob("_*.root"))
        listed = set(map(Path, record.get("file_list") or []))
        expected = record.get("files_total") or record.get("files")
        if (record["status"] != "COMPLETE" or set(files) != listed or
                len(files) != expected or not files):
            issues.append(f"{info.tag}: {len(files)} local / {expected} expected, {record['status']}")
        if not files or seen.intersection(files):
            raise ValueError(f"Missing or repeated inputs for {title}")
        seen.update(files)
        required = set("runNumber eventNumber passedPreselection mcEventWeight mu jet_pt jet_eta jet_phi jet_emf jet_width jet_timing track_pt track_eta track_phi track_d0 track_z0 track_vz track_pv_z track_qOverP track_theta".split())
        required.update(L1_SEEDS)
        if signal:
            required.update(("llp_pt", "llp_eta", "llp_phi", "llp_Lxy"))
        with uproot.open(files[0]) as root:
            missing = required - set(root["atlas_xaod_tree"].keys())
            if missing:
                raise ValueError(f"{title} lacks {missing}")
        if smoke or (signal and len(files) <= 3):
            from .test.split import heldout_files
            sample = next(heldout_files(files, training, did, True), None)
            if sample is None:
                if not signal:
                    raise ValueError(f"No held-out background: {did}")
                issues.append(f"{info.tag}: no held-out preselected events")
                result[did] = []
                continue
            if smoke:
                files = [sample[0]] if signal else files[:24]
        result[did] = files
    return result, issues


def checked(config, training_dir, cache, version, smoke):
    files, issues = inspect_cache(config, training_dir, cache, version, smoke)
    for issue in issues:
        typer.echo(issue, err=True)
    if issues and not smoke:
        raise typer.BadParameter("Unverified cache coverage. No download attempted.")
    return files, issues


@app.command()
def check(training_dir: Path = typer.Option(...), cache: Path = typer.Option(...),
          version: str = typer.Option(...), daod: bool = False,
          config: Optional[Path] = None, smoke: bool = False):
    files, issues = checked(load_study_config(config, daod), training_dir, cache, version, smoke)
    typer.echo(json.dumps({"files": {d: len(v) for d, v in files.items()}, "issues": issues}))


def load_models(request, spec, fs, training_dir, daod):
    import xgboost as xgb
    from .core.study_features import digest, training_digest, VERSION
    training = training_digest(training_dir)
    models, metadata = {}, {}
    for label, path in spec["models"].items():
        path = request.parent / path
        meta = json.loads(path.with_suffix(".study.json").read_text())
        model = xgb.Booster()
        model.load_model(path)
        fs.validate(meta["features"])
        if (meta["model_sha256"] != digest(path) or model.feature_names != meta["features"]
                or meta["protocol_version"] != VERSION or meta["module_sha256"] != fs.module_hash
                or meta["training_digest"] != training or meta["format"] != ("daod" if daod else "aod")):
            raise ValueError(f"Incompatible model: {label}")
        models[label], metadata[label] = model, meta
    if len(models) < 2:
        raise ValueError("Supply a baseline and at least one omission")
    if "full" not in models or models["full"].feature_names != fs.names:
        raise ValueError("Expected the full feature baseline")
    for label, meta in metadata.items():
        for key in meta.keys() - {"model_sha256", "features"}:
            if meta[key] != metadata["full"][key]:
                raise ValueError(f"Mismatch in {key} for {label}")
        if label != "full" and (not label.startswith("without_") or label[8:] not in fs.names
                or meta["features"] != [n for n in fs.names if n != label[8:]]):
            raise ValueError(f"Unexpected omission for {label}")
    return models, metadata


def score_batch(rows, config, signal, track, models, fs):
    import awkward as ak
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    from .core import processing as proc
    from .core.study_features import flatten_inputs
    from .test.base_emulation import apply_emulation
    from .test.scan import JET_PT_CUT

    jets = proc.build_jets(rows)
    tracks = proc.build_tracks(rows, proc.score_tracks(rows, track))
    near, dr = proc.match_tracks_to_jets(jets, tracks, config.track_jet_delta_r)
    frame = pd.DataFrame({k: ak.to_numpy(v) for k, v in
                          fs.evaluate(flatten_inputs(jets, near, dr)).items()})
    eligible = jets.pt >= JET_PT_CUT
    ref = apply_emulation(rows)["jet_passed"]
    result = {"average_mu": ak.to_numpy(rows.mu), "llp_pt": np.nan, "llp_Lxy": np.nan}
    if signal:
        fid = proc.llp_fiducial_mask(rows, config)
        matched = proc.jets_near_llps(rows, jets, config, fid)
        eligible = eligible & matched
        ref = ref & matched
        index = ak.argmax(rows.llp_pt[fid], axis=1, keepdims=True)
        for key in ("llp_pt", "llp_Lxy"):
            result[key] = ak.to_numpy(ak.firsts(rows[key][fid][index]))
    result["reference"] = ak.to_numpy(ak.any(ref, axis=1))
    result["jet_pt"] = ak.to_numpy(ak.fill_none(ak.max(jets.pt[eligible], axis=1), np.nan))
    for label, model in models.items():
        values = model.predict(xgb.DMatrix(frame[model.feature_names])) if len(frame) else np.empty(0)
        scores = ak.unflatten(values, ak.num(jets.pt))
        result["score__" + label] = ak.to_numpy(ak.fill_none(ak.max(scores[eligible], axis=1), np.nan))
    return pd.DataFrame(result)


def process_group(files, did, signal, config, training, track, models, fs, smoke):
    import awkward as ak
    import numpy as np
    import pandas as pd
    from .core.processing import llp_fiducial_mask
    from .test.split import heldout_files, selected_batches
    frames = []
    totals = np.zeros(2)
    for file, entries in heldout_files(files, training, did, True, include_unselected=True):
        for rows in selected_batches(file, entries):
            if signal:
                rows = rows[ak.any(llp_fiducial_mask(rows, config), axis=1)]
                if not len(rows):
                    continue
            keys = pd.DataFrame({k: ak.to_numpy(rows[k]).astype("uint64") for k in ("runNumber", "eventNumber")})
            keys["dataset"] = did
            hashes = pd.util.hash_pandas_object(keys, index=False, hash_key="0000000000000821")
            cal = ((hashes % 2) == 0).to_numpy() & (not signal)
            weight = ak.to_numpy(rows.mcEventWeight).astype(float)
            totals += np.bincount(cal.astype(int), weights=weight, minlength=2)
            keep = ak.to_numpy(rows.passedPreselection == 1)
            if not keep.any():
                continue
            frame = score_batch(rows[keep], config, signal, track, models, fs)
            frame[["runNumber", "eventNumber", "dataset"]] = keys[keep].reset_index(drop=True)
            frame["calibration"], frame["weight"] = cal[keep], weight[keep]
            frame["signal"], frame["preselected"] = signal, True
            frames.append(frame)
            if smoke and signal:
                break
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), totals.tolist()


@app.command()
def score(training_dir: Path = typer.Option(...), cache: Path = typer.Option(...),
          version: str = typer.Option(...), request: Path = typer.Option(...),
          output_dir: Path = typer.Option(...),
          daod: bool = False, config: Optional[Path] = None, smoke: bool = False):
    import pandas as pd
    import numpy as np
    import pyarrow.parquet as pq
    import xgboost as xgb
    from .core.study_features import VERSION, FeatureSet, fingerprint, digest
    from .core.weighting import expected_background_yield
    cfg = load_study_config(config, daod)
    files, issues = checked(cfg, training_dir, cache, version, smoke)
    spec = json.loads(request.read_text())
    if spec["protocol_version"] != VERSION:
        raise ValueError("Unsupported study protocol")
    fs = FeatureSet(daod, request.parent / spec["module"] if spec.get("module") else None)
    models, metadata = load_models(request, spec, fs, training_dir, daod)
    track = xgb.Booster()
    track.load_model(cfg.track_model)
    package = Path(__file__).parent
    identity = dict(models=metadata, config=fingerprint(asdict(cfg)), smoke=smoke,
                    cache_version=version, track=digest(cfg.track_model), observables=OBS,
                    source=fingerprint({str(p.relative_to(package)): digest(p) for p in package.rglob("*.py")}),
                    pandas=pd.__version__, split="pandas uint64 run,event,dataset hash 821 even calibration")
    key = fingerprint(identity)
    parts = output_dir / "parts" / key
    parts.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.json"
    manifest.unlink(missing_ok=True)
    datasets = {}
    writer = None
    temp = output_dir / "events.tmp"
    try:
        for did, signal in cfg.datasets():
            info = parse_dataset(did, signal)
            totals = np.zeros(2)
            ids, group_ids = [], []
            for start in range(0, len(files[did]), 32):
                group = files[did][start:start + 32]
                token = fingerprint([did, [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in group]])
                group_ids.append(token)
                parquet, done = parts / (token + ".parquet"), parts / (token + ".json")
                if not done.exists() or not parquet.exists() or json.loads(done.read_text())["sha"] != digest(parquet):
                    frame, sums = process_group(group, did, signal, cfg, training_dir, track, models, fs, smoke)
                    frame.to_parquet(parquet, index=False)
                    tmp = done.with_suffix(".tmp")
                    tmp.write_text(json.dumps({"sha": digest(parquet), "totals": sums}))
                    tmp.replace(done)
                totals += json.loads(done.read_text())["totals"]
                table = pq.read_table(parquet)
                if not len(table):
                    continue
                ids.append(table.select(["runNumber", "eventNumber"]).to_pandas())
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema)
                writer.write_table(table)
            if not ids and smoke and signal:
                if files[did]:
                    issues.append(f"{info.tag}: no eligible smoke events")
                continue
            if not ids:
                raise ValueError(f"No held-out preselected events: {did}")
            keys = pd.concat(ids, ignore_index=True)
            if keys.duplicated().any():
                raise ValueError(f"Duplicate events: {did}")
            datasets[did] = dict(tag=info.tag, signal=signal, inclusive=totals.tolist(),
                                 rows=len(keys), files=len(files[did]), inputs=fingerprint(group_ids),
                                 event_digest=fingerprint_bytes(keys),
                                 normalization=None if signal else cfg.background_xsec[info.dsid],
                                 expected=0 if signal else
                                 expected_background_yield(cfg.background_xsec[info.dsid], cfg.luminosity_fb))
    finally:
        if writer:
            writer.close()
    dest = output_dir / "events.parquet"
    temp.replace(dest)
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(**identity, datasets=datasets, issues=issues,
                                   events_sha256=digest(dest)), indent=2))
    tmp.replace(manifest)


def fingerprint_bytes(keys):
    import hashlib
    return hashlib.sha256(keys.to_numpy(dtype="uint64").tobytes()).hexdigest()
