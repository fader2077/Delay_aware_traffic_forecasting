# Delay-Aware Lightweight Spatio-Temporal Forecasting for Smart-City Traffic IoT Sensors

## Authors

Author Name, Advisor Name  
Department / Laboratory, University Name  
Email: author@example.com

## Abstract

Accurate short-term traffic forecasting is a practical requirement for smart-city traffic management, route guidance, and congestion-aware urban services. Existing spatio-temporal graph neural networks can model road-network dependencies, but their computational cost and reliance on static graph structures make them less convenient for large-scale or city-level IoT deployments. This work presents an application-oriented study of lightweight delay-aware traffic forecasting. Instead of only using absolute traffic states, the proposed framework uses traffic-flow increments to represent upstream traffic changes and their delayed downstream responses. A local adaptive subgraph selection module is then used to restrict graph aggregation to informative neighboring sensors, reducing redundant computation while preserving road-network structure. The study is designed for public traffic datasets and Taiwan smart-city traffic data, with evaluation based on forecasting accuracy and computational efficiency. The expected contribution is a reproducible applied workflow for traffic IoT forecasting that aligns spatio-temporal learning with practical smart-city deployment constraints.

**Keywords:** traffic forecasting, smart city, IoT sensors, spatio-temporal graph neural networks, delay-aware modeling, adaptive subgraphs

## 1. Introduction

Urban traffic systems generate continuous streams of sensor observations, including vehicle flow, speed, occupancy, and road-segment status. Forecasting these signals over short horizons is important for intelligent transportation systems because many downstream decisions, such as signal adjustment and route recommendation, depend on knowing near-future congestion conditions. From a machine learning perspective, traffic forecasting is a spatio-temporal prediction problem: each sensor or road segment forms a time series, and neighboring nodes are linked by road-network topology and traffic propagation effects.

Recent traffic forecasting models have moved from pure time-series models to spatio-temporal graph neural networks. Representative models such as DCRNN, STGCN, Graph WaveNet, and AGCRN combine temporal modeling with graph-based spatial dependency learning. However, two practical issues remain relevant for smart-city deployment. First, congestion and flow changes do not affect neighboring road segments instantly; traffic perturbations often propagate with delay. Second, full graph aggregation can be expensive when the number of sensors or road segments increases. These issues are especially relevant when traffic forecasting is extended from small benchmark networks to city-scale IoT sensing systems.

This paper therefore proposes a focused applied study: a lightweight delay-aware spatio-temporal forecasting framework for smart-city traffic IoT data. The goal is not to claim a completely new forecasting paradigm, but to validate whether a delay-aware input representation and adaptive local subgraph selection can provide a practical accuracy-efficiency trade-off for conference-scale application scenarios.

## 2. Proposed Framework

The forecasting task is defined on a road-network graph \(G=(V,E,A)\), where \(V\) denotes traffic sensors or road segments, \(E\) denotes road-network connectivity, and \(A\) is the adjacency matrix. Given historical traffic observations \(X_{t-T+1:t}\), the model predicts future traffic states \(X_{t+1:t+H}\), where \(T\) is the input length and \(H\) is the prediction horizon.

The proposed framework contains three components. First, raw observations are transformed into traffic increments:

\[
\Delta X_t = X_t - X_{t-1}.
\]

This representation highlights sudden changes in flow or speed and makes it easier to model trigger-response patterns between upstream and downstream nodes. The model can use both \(X_t\) and \(\Delta X_t\), allowing it to retain the base traffic state while emphasizing dynamic changes.

Second, temporal dependency is modeled with a lightweight temporal encoder, such as gated recurrent units or temporal convolution. The encoder extracts short-term patterns from recent observations and produces node-level temporal embeddings. This design keeps the model simple enough for a two-page applied paper while remaining compatible with established traffic forecasting baselines.

Third, spatial dependency is modeled through adaptive local subgraph aggregation. Instead of aggregating information from all nodes or relying only on a fixed adjacency matrix, each target node selects a small set of informative neighbors from its local road-network neighborhood. Neighbor importance can be computed from topology, recent increment correlation, or a learnable attention score. The resulting subgraph limits redundant graph computation and provides a direct way to analyze which neighboring road segments contribute to each prediction.

## 3. Preliminary Experiments

We conducted an initial experiment on the real PEMS08 traffic-flow benchmark. The dataset used in this experiment contains 17,856 time steps and 170 traffic sensor nodes. Each observation represents traffic flow sampled at 5-minute intervals. The forecasting task uses the past 12 time steps to predict the next 12 time steps, corresponding to a 60-minute forecasting horizon. The data is split chronologically into 60% training, 20% validation, and 20% testing.

Four models are compared in the first experiment:

- Historical last-value baseline.
- Node-wise GRU using raw traffic flow only.
- GRU using raw traffic flow and traffic increment features.
- TopKGraph-GRU using raw flow, increments, and top-3 road-network neighbor aggregation from the PEMS08 adjacency file.

The primary metrics are mean absolute error (MAE), root mean squared error (RMSE), and masked MAPE. Masked MAPE is computed only where ground-truth flow is greater than 10 to avoid unstable percentage error near zero-flow values.

| Model | MAE | RMSE | masked MAPE | Train seconds |
| --- | ---: | ---: | ---: | ---: |
| Historical last value | 25.24 | 38.68 | 14.17 | n/a |
| GRU raw | 20.39 | 31.58 | 11.38 | 33.23 |
| GRU raw + increment | 19.65 | 30.60 | 10.99 | 29.85 |
| TopKGraph-GRU raw + increment | **19.43** | **30.34** | **10.61** | 67.43 |

## 4. Expected Results and Discussion

The preliminary results show that increment-aware modeling improves the raw GRU baseline, reducing MAE from 20.39 to 19.65. Adding top-k graph neighbor aggregation further reduces MAE to 19.43 and masked MAPE to 10.61. This supports the paper's applied claim that traffic increments and local graph information are useful for short-term traffic forecasting.

The graph model requires longer training time in the current simple implementation, so the result should be framed as an accuracy-efficiency trade-off rather than a pure efficiency improvement. For a two-page conference submission, the main contribution can be positioned as an applied validation rather than a major algorithmic novelty. The next step is to either add Taiwan traffic open data or strengthen the graph model comparison with one established STGNN baseline.

## 5. Conclusion

This work proposes a lightweight delay-aware spatio-temporal forecasting framework for smart-city traffic IoT sensors. By combining traffic increment representation with adaptive local subgraph aggregation, the framework targets two practical challenges in traffic forecasting: delayed traffic propagation and road-network dependency modeling. Preliminary PEMS08 results show that both traffic increments and top-k graph aggregation improve 60-minute traffic-flow forecasting over last-value and raw GRU baselines.

## References

[1] Y. Li, R. Yu, C. Shahabi, and Y. Liu, "Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting," ICLR, 2018.

[2] B. Yu, H. Yin, and Z. Zhu, "Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting," IJCAI, 2018.

[3] Z. Wu, S. Pan, G. Long, J. Jiang, and C. Zhang, "Graph WaveNet for Deep Spatial-Temporal Graph Modeling," IJCAI, 2019.

[4] L. Bai, L. Yao, C. Li, X. Wang, and C. Wang, "Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting," NeurIPS, 2020.

[5] Z. Liu et al., "LargeST: A Benchmark Dataset for Large-Scale Traffic Forecasting," NeurIPS Datasets and Benchmarks, 2023.

[6] Y. Fan, J. Chen, W. Xu, and W. Peng, "DADiffNet: Delay-Aware Diffusion Networks with Adaptive Subgraphs for Large Scale Traffic Forecasting," Neural Networks, vol. 200, Article 108756, 2026.
