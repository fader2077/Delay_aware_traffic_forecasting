import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pems_npz(path: Path) -> np.ndarray:
    data = np.load(path)
    key = "data" if "data" in data.files else data.files[0]
    arr = data[key].astype(np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected [time, nodes] data, got shape {arr.shape}")
    return arr


def load_topk_adjacency(path: Path, nodes: int, top_k: int) -> np.ndarray:
    edges = []
    with path.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        for line in f:
            if not line.strip():
                continue
            src, dst, cost = line.strip().split(",")[:3]
            edges.append((int(src), int(dst), float(cost)))

    by_src: list[list[tuple[int, float]]] = [[] for _ in range(nodes)]
    for src, dst, cost in edges:
        if 0 <= src < nodes and 0 <= dst < nodes:
            by_src[src].append((dst, cost))

    adj = np.zeros((nodes, nodes), dtype=np.float32)
    for src, items in enumerate(by_src):
        chosen = sorted(items, key=lambda x: x[1])[:top_k]
        if not chosen:
            adj[src, src] = 1.0
            continue
        weights = np.array([1.0 / max(cost, 1e-6) for _, cost in chosen], dtype=np.float32)
        weights = weights / weights.sum()
        for (dst, _), weight in zip(chosen, weights):
            adj[src, dst] = weight
    return adj


class WindowDataset(Dataset):
    def __init__(
        self,
        values: np.ndarray,
        start: int,
        end: int,
        input_len: int,
        horizon: int,
        mean: np.ndarray,
        std: np.ndarray,
        use_increment: bool,
        adjacency: np.ndarray | None = None,
    ) -> None:
        self.values = values
        self.start = start
        self.end = end
        self.input_len = input_len
        self.horizon = horizon
        self.mean = mean
        self.std = std
        self.use_increment = use_increment
        self.adjacency = adjacency
        self.length = end - start - input_len - horizon + 1
        if self.length <= 0:
            raise ValueError("Split is too short for the requested window sizes.")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        s = self.start + idx
        x_raw = self.values[s : s + self.input_len]
        y = self.values[s + self.input_len : s + self.input_len + self.horizon]

        x_norm = (x_raw - self.mean) / self.std
        if self.use_increment:
            prev = self.values[s - 1 : s + self.input_len - 1] if s > 0 else np.vstack([x_raw[:1], x_raw[:-1]])
            inc = x_raw - prev
            inc_norm = inc / self.std
            x = np.stack([x_norm, inc_norm], axis=-1)
        else:
            x = x_norm[..., None]

        if self.adjacency is not None:
            graph_features = np.einsum("ij,tj->ti", self.adjacency, x_norm)
            if self.use_increment:
                graph_inc = np.einsum("ij,tj->ti", self.adjacency, inc_norm)
                graph_x = np.stack([graph_features, graph_inc], axis=-1)
            else:
                graph_x = graph_features[..., None]
            x = np.concatenate([x, graph_x], axis=-1)

        y_norm = (y - self.mean) / self.std
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y_norm.astype(np.float32))


class NodeGRU(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, horizon: int) -> None:
        super().__init__()
        self.gru = nn.GRU(in_features, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, input_len, nodes, features]
        b, t, n, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * n, t, f)
        _, h = self.gru(x)
        out = self.head(h[-1]).reshape(b, n, -1)
        return out.permute(0, 2, 1)


def metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    mae = np.mean(np.abs(pred - true))
    rmse = math.sqrt(np.mean((pred - true) ** 2))
    mask = np.abs(true) > 10.0
    mape = np.mean(np.abs((pred[mask] - true[mask]) / true[mask])) * 100
    return {"MAE": float(mae), "RMSE": float(rmse), "masked_MAPE": float(mape)}


def evaluate_model(model, loader, mean, std, device) -> dict:
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x).cpu().numpy()
            true = y.numpy()
            preds.append(pred * std + mean)
            trues.append(true * std + mean)
    return metrics(np.concatenate(preds, axis=0), np.concatenate(trues, axis=0))


def train_model(model, train_loader, val_loader, mean, std, device, epochs, lr, patience) -> tuple[dict, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(loss.item())

        val = evaluate_model(model, val_loader, mean, std, device)
        print(f"epoch={epoch:03d} train_mae_norm={np.mean(train_losses):.4f} val_MAE={val['MAE']:.4f}")
        if val["MAE"] < best_val:
            best_val = val["MAE"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    elapsed = time.perf_counter() - start_time
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_val_MAE": float(best_val)}, elapsed


def historical_average(values, test_start, test_end, input_len, horizon) -> tuple[np.ndarray, np.ndarray]:
    preds, trues = [], []
    last_start = test_end - input_len - horizon + 1
    for s in range(test_start, last_start):
        x = values[s : s + input_len]
        y = values[s + input_len : s + input_len + horizon]
        pred = np.repeat(x[-1:, :], horizon, axis=0)
        preds.append(pred)
        trues.append(y)
    return np.stack(preds), np.stack(trues)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/PEMS08.npz")
    parser.add_argument("--adjacency", default="data/PEMS08.csv")
    parser.add_argument("--output", default="results/pems08_baselines.json")
    parser.add_argument("--input-len", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    values = load_pems_npz(Path(args.data))
    total_steps, nodes = values.shape
    adjacency = load_topk_adjacency(Path(args.adjacency), nodes, args.top_k)
    train_end = int(total_steps * 0.6)
    val_end = int(total_steps * 0.8)

    mean = values[:train_end].mean(axis=0, keepdims=True)
    std = values[:train_end].std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0

    results = {
        "dataset": {
            "path": args.data,
            "shape": [int(total_steps), int(nodes)],
            "input_len": args.input_len,
            "horizon": args.horizon,
            "adjacency": args.adjacency,
            "top_k": args.top_k,
            "split": {"train_until": train_end, "val_until": val_end, "test_until": total_steps},
        },
        "device": str(device),
        "models": {},
    }

    ha_pred, ha_true = historical_average(values, val_end, total_steps, args.input_len, args.horizon)
    results["models"]["HistoricalLastValue"] = metrics(ha_pred, ha_true)
    print("HistoricalLastValue", results["models"]["HistoricalLastValue"])

    configs = [
        ("GRU_raw", False, None, 1),
        ("GRU_raw_plus_increment", True, None, 2),
        ("TopKGraphGRU_raw_plus_increment", True, adjacency, 4),
    ]
    for name, use_increment, graph_adj, in_features in configs:
        train_ds = WindowDataset(values, 0, train_end, args.input_len, args.horizon, mean, std, use_increment, graph_adj)
        val_ds = WindowDataset(values, train_end - args.input_len, val_end, args.input_len, args.horizon, mean, std, use_increment, graph_adj)
        test_ds = WindowDataset(values, val_end - args.input_len, total_steps, args.input_len, args.horizon, mean, std, use_increment, graph_adj)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        model = NodeGRU(in_features, args.hidden_size, args.horizon).to(device)
        train_info, elapsed = train_model(model, train_loader, val_loader, mean, std, device, args.epochs, args.lr, args.patience)
        test = evaluate_model(model, test_loader, mean, std, device)
        test["train_seconds"] = float(elapsed)
        test.update(train_info)
        results["models"][name] = test
        print(name, test)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
