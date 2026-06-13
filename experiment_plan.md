# ICETA 2026 Traffic Forecasting Work Plan

## Selected Direction

**Delay-aware lightweight spatio-temporal forecasting for smart-city traffic IoT sensors.**

This is the most practical path for a two-page applied conference paper because it can be framed around smart cities, IoT sensing, and applied AI without requiring a fully novel architecture.

## Minimum Viable Paper

1. Problem: short-term traffic forecasting on graph-structured road sensor data.
2. Method: raw traffic state + traffic increment feature + adaptive local subgraph aggregation.
3. Dataset: one public benchmark first, then Taiwan traffic open data if preprocessing is ready.
4. Baselines: Historical Average, GRU/LSTM, STGCN or Graph WaveNet.
5. Metrics: MAE, RMSE, MAPE, inference time, memory usage.
6. Deliverable: 2-page English extended abstract with one framework figure and one result table.

## Suggested Paper Title Options

1. Delay-Aware Lightweight Spatio-Temporal Forecasting for Smart-City Traffic IoT Sensors
2. An Applied Study of Adaptive Subgraph Learning for Urban Traffic Forecasting
3. Traffic Increment-Aware Graph Forecasting for Smart-City IoT Data

## Two-Page Structure

| Section | Target Length | Content |
| --- | ---: | --- |
| Abstract | 120-150 words | Problem, method, application angle |
| Introduction | 2 paragraphs | Smart city need, STGNN limitation |
| Method | 2-3 paragraphs | Increment features, temporal encoder, adaptive subgraph |
| Experiment | 1 table + 2 paragraphs | Dataset, baseline, metrics |
| Conclusion | 1 paragraph | Practical contribution |
| References | 5-6 items | DCRNN, STGCN, Graph WaveNet, AGCRN, LargeST, DADiffNet |

## Next Implementation Steps

1. Download or prepare a small benchmark dataset: METR-LA or PEMS-BAY.
2. Implement a baseline pipeline in PyTorch.
3. Add traffic increment features as an input channel.
4. Add a simple top-k adaptive neighbor selector.
5. Produce one results table and one method diagram.
