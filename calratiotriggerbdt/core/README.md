# Shared analysis code

- `config.py` reads Rucio dataset IDs from `samples.yaml` or `samples_daod.yaml`, resolves dataset settings and builds the fetch plan.
- `query.py` handles ServiceX delivery.
- `events.py` builds the inclusive fetch and scoring queries. Both retain all three L1 decisions and apply the same event-level OR.
- `processing.py` defines the veto BDT input columns and builds the jet and track features used in training and scoring.
- `weighting.py` computes background cross-section weights and per-dataset signal normalization.
- `report.py` contains plotting and HTML helpers shared by the reports.

See the [package README](../../README.md) for the commands that use these modules.
