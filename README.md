# CalRatio BDT

The `rjbdt` CLI fetches training data, trains the per-jet veto BDT, scores held-out events, and combines the reports.

| Analysis step | Where to read the code |
| --- | --- |
| Input containers, datasets, cuts and units | [calratiotriggerbdt/core/config.py](calratiotriggerbdt/core/config.py), [calratiotriggerbdt/core/samples.yaml](calratiotriggerbdt/core/samples.yaml) |
| Events and objects requested from ServiceX | [calratiotriggerbdt/fetch/query.py](calratiotriggerbdt/fetch/query.py) for training, [calratiotriggerbdt/test/queries.py](calratiotriggerbdt/test/queries.py) for evaluation |
| CalRatio cut, LLP matching and track features | [calratiotriggerbdt/core/processing.py](calratiotriggerbdt/core/processing.py) |
| Jet labels, training weights and train/validation split | [calratiotriggerbdt/fetch/processing.py](calratiotriggerbdt/fetch/processing.py), [calratiotriggerbdt/train/training.py](calratiotriggerbdt/train/training.py) |
| Current trigger and BDT decisions | [calratiotriggerbdt/test/base_emulation.py](calratiotriggerbdt/test/base_emulation.py), [calratiotriggerbdt/test/veto_emulation.py](calratiotriggerbdt/test/veto_emulation.py) |
| Event counts and JZ normalization | `_score_file` and `_combine_datasets` in [calratiotriggerbdt/test/scan.py](calratiotriggerbdt/test/scan.py), [calratiotriggerbdt/core/weighting.py](calratiotriggerbdt/core/weighting.py) |

The Python package lives in `calratiotriggerbdt/`. Training and scoring default to the [AOD model](models/veto_bdt_aod.json). With `--daod`, they use the [DAOD model](models/veto_bdt_daod.json) and its companion trained without jet width. For track scores, the editable checkout reads `../calratio-trackbdt-run3/models/track_pileup_xgb.json` from the sibling repository.

## Setup

Install it editable into your venv:

```bash
pip install -e ".[dev]"
```

## CERN GitLab mirror

GitLab pulls branches and tags from GitHub automatically. Under **Settings → Repository → Mirroring repositories**, check the last successful pull and the error message before retrying with **Update now**.

A failed pull can leave tags current while branches are stale. If GitLab reports a protected ref error, check the mirror owner's individual permissions in this project.

- Under **Protected tags**, the `*.*.*` rule allows the owner to create release tags. This pattern matches any tag with at least two dots, including nonnumeric names. Keep the default `*` tag restriction in place.
- Under **Protected branches**, the mirror pulls all branches, so the owner needs **Allowed to push and merge** on the `*` rule. Keep force pushes disabled.

Review both exceptions if the mirror owner changes.

Compare the commit IDs from both remotes after a pull, using a checkout with GitHub as `origin` and the Run 3 GitLab project as `cern`.

```bash
git ls-remote origin refs/heads/main 'refs/tags/*'
git ls-remote cern refs/heads/main 'refs/tags/*'
```

## Versions and saved logs

The package version is defined in `calratiotriggerbdt/__init__.py`; setuptools uses that same value for package metadata. Each fetch, train and test report records its run version and package version, along with full debug logs, stdout and stderr. Debug capture does not require `-vv`.

The run version defaults to the package version. Override it independently for a command:

```bash
rjbdt fetch --version 1.2.0-study1
rjbdt train --version 1.2.0-study1
rjbdt test --version 1.2.0-study1
```

ServiceX sample names include the input format, run version and step. For example, the same dataset uses `run3_triggerbdt_AOD_1.2.0-study1_fetch_0001_JZ2` during fetch and `run3_triggerbdt_AOD_1.2.0-study1_test_0001_JZ2` during scoring. Separate preselection queries use `preselection`. Scoring checkpoints also use the versioned names. Combining reports preserves the version recorded by each step, even when their versions differ. The combined page shows one report at a time with navigation pinned at the top.

Release tags must exactly match the package version, for example `1.2.0` (without a `v` prefix). The release workflow checks this match and creates a GitHub release when a matching numeric version tag is pushed. A command's `--version` label does not change the package or release version.

## `rjbdt fetch` - pull training data from ServiceX

Fetch and test retry ServiceX HTTP 500 errors twice, after one and two seconds.
When ServiceX reports individual sample failures, only those with HTTP 500
are retried. A request that fails before returning sample results retries
the pending batch.

Reads a YAML config listing signal/background datasets, submits them to ServiceX, scores tracks with the track-pileup model, and writes one parquet (plus a `_n_events.json` metadata sidecar) per dataset.

```bash
rjbdt fetch -v
```

`rjbdt fetch` and `rjbdt test` default to AOD and read the HLT jets, HLT tracks, and `TruthParticles`. Pass `--daod` to select the offline DAOD collections, including when the config specifies DAOD.

For AODs the query is also restricted to the `HLT_j0_L1jJ160` trigger (`trigger:` in the YAML; null disables it for fetch only): only events that fired it, and only jets matching an HLT jet from it (dR < 0.01), are kept. HLT jets also have no `Width` attribute, so on AOD `jet_width` is NaN.

With `--daod`, fetch and test require the recorded `L1_jJ160` event decision by default. Fetch skips failed events. Test keeps their event metadata for inclusive efficiency calculations and downloads physics objects only for passing events. All offline jets in passing events remain eligible without HLT matching. Fetch alone supports `trigger: null`. Test requires a trigger for both input formats. Use fresh fetch outputs and scoring checkpoints when switching from unfiltered DAOD samples.

Fetch, train and test use `core/samples.yaml` for AOD and `core/samples_daod.yaml` for DAOD. Both lists cover the same 14 signal points and JZ2–JZ3 in the same order. DAOD uses one mc23a (`s4159`) dataset per point. Pass `--config` to override. See `rjbdt fetch --help` for options like `--output-dir`, `--max-events`, `--num-files`, and `--only`.

By default, fetch reads up to 20,000 events per dataset before the training/validation split. This counts events after the ServiceX trigger selection. The configured files can yield fewer events. Use `--max-events N` for a smaller sample. Fetch skips existing datasets, so use a fresh `--output-dir` when rebuilding an older sample.

Every jet is written regardless of whether it would pass the trigger's GEV/CalRatio cuts - `passes_gev`/`passes_calratio` are kept as columns so those cuts can be applied (or changed) downstream without re-fetching.

Once fetching is done, every run also writes a fetch report by default: it scans every dataset's output parquet in `output_dir` (not just what this run just fetched - so previously-skipped datasets are included too), summarizes each one (event/jet counts, signal/background split, GEV/CalRatio pass counts, sanity-check warnings), and writes a single self-contained HTML report with signal-vs-background histograms - one section per dataset, plus an aggregate section across every dataset found. Writes `pages/run3_aod_fetch_report.html` by default; pass `--report-path`/`-r` for a different location, or `--no-report` to skip it entirely.

## `rjbdt fetch clear` - delete fetched output

Deletes `rjbdt fetch`'s output files (chunked `*.parquet` + `*_n_events.json` sidecars) from a directory - anything else in the directory (like a fetch report) is left alone.

```bash
rjbdt fetch clear
```

Defaults to the fetch default output directory; pass a path to target a different one. Prompts for confirmation before deleting - pass `--yes`/`-y` to skip the prompt.

## `rjbdt train` - train the jet-level veto BDT

AOD training uses nine features including jet timing. For DAOD, use a separate fetch directory and the same DAOD dataset configuration throughout.

```bash
rjbdt fetch --daod -c daod.yaml --output-dir training_data/daod
rjbdt train --daod -c daod.yaml training_data/daod
rjbdt test --daod -c daod.yaml --training-dir training_data/daod
rjbdt pages --daod
```

Replace `daod.yaml` with your DAOD sample config. Fetch once for training. Both fits use the same events, weights and validation split. The training report pairs each diagnostic for the ten-feature model (`models/veto_bdt_daod.json`) and its nine-feature companion (`models/veto_bdt_daod_without_width.json`). If you set `train --output path/model.json`, use `test --model path/model.json`. Both commands derive `path/model_without_width.json` automatically.

Testing requests the scoring files once and scans them twice, with separate checkpoint subdirectories keyed by model name and content hash. Each ROC overlays both models. For each view, the table gives the best scanned signal efficiency at or below the current trigger’s background acceptance. The two cuts can differ, so check the achieved acceptances. The jet width effect is the efficiency with width minus the efficiency without it, in percentage points. This is a descriptive comparison on the scanned sample.

Trains an XGBoost model to replace the fixed-dR track veto with a jet-level BDT, from `rjbdt fetch`'s parquet output. See [calratiotriggerbdt/train/README.md](calratiotriggerbdt/train/README.md) for full details (features, weighting, train/val split).

```bash
rjbdt train -o models/veto_bdt_aod.json
```

Defaults to the fetch default output directory; pass a path to target a different one. AOD training also writes `pages/run3_aod_train_report.html` by default - a self-contained report with the training log and the standard diagnostic plots (eval-metric curve, overtraining check, ROC, feature importance); pass `--no-report` to skip it, or `--report-path` for a different location.

## `rjbdt test` - score the veto BDT on held-out data

Results excludes training events by dataset DID, run number and event number. Point `--training-dir` to the fetch output used for the model (default `training_data/` or the configured `output_dir`). New fetch metadata records every reserved event. Older fetches exclude all IDs represented in the training parquet and verify its row count against the metadata. By default, results scores every eligible event in every available file. Use `--limited-events` to take up to 10,000 eligible events per dataset in sorted file order. When JZ2 and another background are available, the first combined view excludes only JZ2. The second includes every background. This ordering applies to Fetch, Training diagnostics, Results and Datasets. The Training selector changes score distributions and validation ROC statistics on the same split. Both views use the original fitted model. The fit history, feature importance, event selection and training inputs stay unchanged. Choose a signal dataset to compare it with the combined background, or a background dataset to compare it with the combined signal. Each ROC includes the corresponding current-trigger operating point.

```bash
rjbdt test
rjbdt test --limited-events
```

The default config ships with its AOD file lists. Fetch requests two files per signal dataset, 24 files for JZ2 and four files for JZ3. JZ1 is excluded from the default samples and bundled file lists. The bounded results run multiplies these limits by three, capped at the available inputs.

Running `rjbdt test` uses all held-out events by default. Each dataset selection shows a full-trigger ROC (all held-out events in the denominator) and an after-preselection ROC (events passing the seed, with a fiducial LLP required for signal). Both use the same passing events and show the current trigger.

The scoring query retains generator weights, event IDs and the preselection decision for both classes, including LLP truth for signal failing the seed. Training IDs are excluded before counting either denominator. Each JZ slice is normalized using its inclusive held-out generator weight and expected yield. Its selected yield therefore includes the preselection fraction once. Signal datasets contribute equally in each view. Selected-only checkpoints lack the inclusive signal denominator. Dual-ROC runs use a separate checkpoint directory.

Work is split one **file** per worker process, so a single large dataset uses the whole pool rather than one core, and only one file's events are ever in memory at a time. `--workers` defaults to the CPU quota this process is actually allowed (a cgroup quota on a cluster pod, not the node's core count), since oversubscribing makes every worker slower and multiplies memory.

Each file's contribution is written to `--checkpoint-dir` (default `test_checkpoints_inclusive_all/` for all events and `test_checkpoints_inclusive_limited/` for limited runs) as soon as it is scored, recording which dataset and file it came from. A rerun skips any file already recorded there and restores its saved contribution instead, so an interrupted scan resumes rather than starting over - a full `--all-events` scan is hours long, and analysis-facility pods get recycled mid-run. Resuming reproduces the uninterrupted totals exactly: restored files are folded in before any normalization, because a dataset's weight scaling depends on the sum of weights over all of its files.

If the corresponding default test checkpoint directory is absent, the command reuses the existing `results_checkpoints_inclusive_*` directory. Before restoring scores, the scan checks the SHA-256 hashes of both the track and veto models, the scoring cuts, input settings and held-out event selection. For older checkpoints or a mismatch, start a fresh scan with an unused directory such as `--checkpoint-dir test_checkpoints_new`. Use `--no-resume` to rescore all files in a compatible directory.

The test command shows progress while checking checkpoints and scoring files. Restored files count toward the total. Interactive runs show active datasets and worker counts, and redirected logs record each completed dataset.

The results report lists every configured dataset beside the ROC, with delivered/requested file counts, aggregate inclusion and any skip reason. Missing datasets or partial deliveries prominently flag the aggregate as incomplete. Unknown requested file counts are marked unverified.

## `rjbdt pages` - combine the reports into one file

The page builder groups the available stages under one header. Use `rjbdt pages` for AOD and `rjbdt pages --daod` for DAOD. A build with no matching inputs leaves the existing page unchanged.

The sticky toolbar keeps the dataset picker and log downloads in reach. Each step offers its debug log when recorded, and Training also offers its training log. On GitHub Pages, use **Switch to Run 4** to load the other report in place. Both repositories publish independently. The switch requires both sites to have the updated viewer. Local HTML remains standalone.

The **Datasets** tab (`#datasets`) lists the fetched samples with full Rucio `scope:name` identifiers, tags and available DSIDs. Expand a sample for event and jet counts, trigger passes, weights, warnings and background normalization. The fetch report also shows each identifier beside its plots. The catalog travels with the fetch HTML. Regenerate older fetch reports with `rjbdt fetch` before combining to include this tab.

### AOD and DAOD reports

The site root redirects to `aod.html` and preserves the selected tab. Use the AOD and DAOD selector to switch studies at the same report tab. The Run 4 switch is available on AOD only. The Run 3 DAOD page includes the fetch, training and evaluation reports and dataset catalog. The Run 3 DAOD jet width comparison uses the same 4,125 of 4,129 files across 16 datasets for both models. The previous UChicago ServiceX study supplied the expected counts. This comparison includes both complete background samples but omits the four signal files recovered separately for the previous study. The public page omits raw debug logs because they can contain signed URLs and local paths.

| Stage | Default AOD file | File with `--daod` |
| --- | --- | --- |
| Fetch | `pages/run3_aod_fetch_report.html` | `pages/run3_daod_fetch_report.html` |
| Training | `pages/run3_aod_train_report.html` | `pages/run3_daod_train_report.html` |
| Test | `pages/run3_aod_test_report.html` | `pages/run3_daod_test_report.html` |
| Pages | `pages/site/aod.html` | `pages/site/daod.html` |

Use the same format flag for each stage. Keep training inputs and model paths separate. An explicit `--report-path` overrides the stage filename. For older unprefixed reports, pass the input paths explicitly to `rjbdt pages` to avoid mixing studies.

### Add reports to the Version menu

Commit self-contained reports under `pages/site/`. The Pages build discovers
numeric versions automatically and sorts them newest first. No Git tag, manifest
or rerun command is required for these files.

| Filename | What appears in the menu |
| --- | --- |
| `aod-1.3.3.html` | 1.3.3 with AOD |
| `daod-1.3.3.html` | DAOD under the same 1.3.3 entry |
| `index-1.0.0.html` | 1.0.0 with one standalone report |

Use a combined report containing the actual HTML, not the small redirect from
the current `index.html`. Choose a single report or format-specific files for
each version. Duplicate formats across direct files and compressed reruns fail
the build. Direct files bypass rerun verification, so check coverage and logs
before committing. The unversioned files remain **Main**.

Run `python3 pages/releases.py build ../preview-site` with a new output directory,
then `python3 -m http.server --bind 127.0.0.1 --directory ../preview-site`.
Open http://127.0.0.1:8000/ to check the menu. Merging to main deploys it.
Both the original filename and `versions/1.3.3/` work as links.

### Rerun and publish a release

Use Python 3.11 on Linux or macOS with Git tags available (`git fetch origin --tags`),
your usual ServiceX access and a sibling `calratio-trackbdt-run3` checkout. Run from
the repository root. Keep the job directory outside the repository and private.
Each invocation needs a **new** directory. Start with a dry run to check the tag and commands.

```bash
python3 pages/releases.py run 1.0.0 ../study-100 --dry-run
python3 pages/releases.py run 1.0.0 ../study-100
python3 pages/releases.py run 1.3.3 ../study-133-aod
python3 pages/releases.py run 1.3.3 ../study-133-daod --study daod
```

Run only the studies you want. Each real run installs the tagged package in a new
virtual environment, fetches its configured training sample, trains new veto models,
scores all held-out events and builds HTML. No tagged HTML, veto models, training
data or local checkpoints are imported. ServiceX may reuse cached inputs. The
tag determines the source and sample definitions. Dependencies resolve at install
time and the external track model comes from the sibling checkout unless you pass
`--track-model PATH`. The runner records its SHA-256 alongside the tag commit,
report digest and completion time in `run.json`. Use the same model across studies
or supply the appropriate historical one. Local `servicex.yaml` is linked if present.

Tags 1.0.0 through 1.2.0 use the original single AOD workflow. From 1.3.0,
run AOD and DAOD independently. **Review** `source/combined.html` in the job
directory before publishing. Check sample counts, delivery warnings, test coverage
and embedded logs for sensitive information. Three stages do not guarantee full
file delivery. Older reports may lack coverage counts, so check ServiceX as well.

```bash
git switch -c reports/1.3.3
python3 pages/releases.py publish ../study-133-aod
python3 pages/releases.py publish ../study-133-daod
python3 pages/releases.py build ../preview-133
python3 -m http.server --bind 127.0.0.1 --directory ../preview-133
```

Preview at http://127.0.0.1:8000/ and stop the server with Ctrl+C.
`publish` prepares compressed HTML and metadata locally. Use `--replace` only
to supersede a previously published study. Commit just the reviewed files.

```bash
git add pages/reruns/1.3.3
git commit -m "Publish reviewed Run 3 reruns for 1.3.3"
git push -u origin HEAD
gh pr create --base main --fill
```

Merging deploys the reviewed runs under `versions/1.3.3/`. **Main** remains
the current site. Direct files and published reruns share the Version menu. A release
with one published format opens that format. For compressed reruns the builder verifies the tag commit,
HTML digest and three stage sections again before deployment.

### Update Main

Commit the updated file under `pages/site/` and merge its pull request to publish it.

The individual reports in `pages/` are gitignored. GitHub Actions runs the offline tests on pull requests and pushes to `main`. After the tests pass on `main`, it deploys the current site and reviewed reruns to GitHub Pages. Set the publishing source to **GitHub Actions** under **Settings → Pages**. Use `--fetch-report`, `--train-report`, and `--test-report` for custom input paths or `--output` for a different combined file.

## Testing

```bash
pytest
```

Merge requests and the default branch run the offline suite with `pytest -m "not servicex"`.

To run the live ServiceX integration test locally, use `pytest -m servicex` with your
usual ServiceX credentials. The test queries one JZ0 file, compares the fetched parquet
with the ServiceX output, and writes plots to `test-output/servicex_vs_parquet/`.
