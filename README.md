# Delay Aware Traffic Forecasting

Applied traffic forecasting project for ICETA 2026 focused on lightweight delay-aware spatio-temporal prediction for smart-city IoT sensors.

## What is here

- `main.tex`: two-page conference-style paper source
- `ICETA2026_traffic_forecasting_2page_draft.md`: editable markdown draft
- `scripts/run_pems08_baselines.py`: reproducible PEMS08 baseline experiment
- `results/pems08_results_summary.md`: experiment summary with real test results
- `results/pems08_baselines.json`: machine-readable output from the baseline run
- `experiment_plan.md`: short execution plan and paper structure notes

## Data and experiments

The repository keeps code, paper source, and experiment summaries only. Raw datasets and compiled artifacts are ignored.

The current baseline run uses:

- PEMS08 traffic flow data
- 12-step input to 12-step forecast
- Historical last-value baseline
- GRU raw baseline
- GRU with traffic increment feature
- TopKGraph-GRU with top-3 road-network neighbors

## Environment

Required Python packages:

- `torch`
- `numpy`

The local environment used for the first experiment was:

- Python 3.11
- PyTorch 2.8.0+cu128

## Run the experiment

```powershell
python scripts\run_pems08_baselines.py --epochs 20 --batch-size 32 --hidden-size 48 --top-k 3
```

This writes the results to `results/pems08_baselines.json`.

## Build the paper PDF

```powershell
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## Notes

- The current submission draft is intentionally application-oriented rather than claiming a major new model.
- The tracked experiment results are real outputs from the PEMS08 run, not placeholders.
