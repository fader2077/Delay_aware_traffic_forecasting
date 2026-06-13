# PEMS08 Baseline Experiment Summary

## Data

- Dataset file: `data/PEMS08.npz`
- Adjacency file: `data/PEMS08.csv`
- Shape: 17,856 time steps x 170 sensor nodes
- Sampling: 5-minute traffic flow observations
- Task: use 12 historical steps to forecast 12 future steps
- Horizon: 60 minutes
- Split: 60% train, 20% validation, 20% test

## Command

```powershell
python scripts\run_pems08_baselines.py --epochs 20 --batch-size 32 --hidden-size 48 --top-k 3
```

## Test Results

| Model | MAE | RMSE | masked MAPE | Train seconds |
| --- | ---: | ---: | ---: | ---: |
| HistoricalLastValue | 25.24 | 38.68 | 14.17 | n/a |
| GRU raw | 20.39 | 31.58 | 11.38 | 33.23 |
| GRU raw + increment | 19.65 | 30.60 | 10.99 | 29.85 |
| TopKGraphGRU raw + increment | 19.43 | 30.34 | 10.61 | 67.43 |

## Notes

- `masked_MAPE` is computed only where ground-truth flow is greater than 10. This avoids unstable percentage errors when traffic flow is near zero.
- The graph model uses top-3 outgoing road-network neighbors from `PEMS08.csv`, weighted by inverse edge cost.
- The result supports the paper's current applied claim: traffic increments and local graph aggregation improve short-term traffic forecasting on a real benchmark.
