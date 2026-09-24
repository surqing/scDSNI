import argparse
import copy
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from model import ScDSNI


CELL_TYPES = ("hESC", "hHEP", "mDC", "mESC", "mHSC-E", "mHSC-GM", "mHSC-L")


class PairDataset(Dataset):
    def __init__(self, data):
        self.samples = data[:, :-1].astype(np.int64)
        self.labels = data[:, -1].astype(np.float32)

    def __getitem__(self, index):
        return self.samples[index], self.labels[index]

    def __len__(self):
        return len(self.samples)


class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.best_state = None

    def update(self, score, model):
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter = 0
            return False
        self.counter += 1
        print(f"Early stopping counter: {self.counter}/{self.patience}")
        if self.counter >= self.patience:
            model.load_state_dict(self.best_state)
            return True
        return False


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_processed_data(dataset_dir):
    cache_path = dataset_dir / "pre-processed_data.pkl"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing {cache_path}. Run preprocess.py for this dataset first."
        )
    with cache_path.open("rb") as handle:
        train_data = pickle.load(handle)
        validation_data = pickle.load(handle)
        test_data = pickle.load(handle)
        gene_to_group = pickle.load(handle)
        cell_to_stage = pickle.load(handle)
        group_count = int(pickle.load(handle))
        stage_count = int(pickle.load(handle))
    if gene_to_group.shape[1] != group_count or cell_to_stage.shape[1] != stage_count:
        raise ValueError("The preprocessing cache has inconsistent dimensions")
    return train_data, validation_data, test_data, group_count, stage_count


def load_split(dataset_dir, name):
    return pd.read_csv(dataset_dir / name, index_col=0).values


def message_graph(samples):
    positive_edges = samples[samples[:, 2] == 1, :2].astype(np.int64)
    edges = np.concatenate((positive_edges, positive_edges[:, ::-1]), axis=0)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    return torch.from_numpy(edges.T.copy()).long()


def collect_predictions(model, loader, expression, graph, device):
    predictions = []
    labels = []
    model.eval()
    with torch.no_grad():
        for samples, batch_labels in loader:
            samples = samples.to(device)
            predictions.append(model(samples, expression, graph))
            labels.append(batch_labels.to(device))
    return torch.cat(labels), torch.cat(predictions)


def ranking_metrics(labels, logits):
    probabilities = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
    labels = labels.detach().cpu().numpy().reshape(-1).astype(int)
    return (
        float(roc_auc_score(labels, probabilities)),
        float(average_precision_score(labels, probabilities)),
    )


def validation_threshold(labels, logits):
    probabilities = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
    labels = labels.detach().cpu().numpy().reshape(-1).astype(int)
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if thresholds.size == 0:
        return 0.5
    precision = precision[:-1]
    recall = recall[:-1]
    denominator = precision + recall
    f1_values = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator > 0,
    )
    best_index = max(
        range(len(thresholds)),
        key=lambda index: (
            float(f1_values[index]),
            float(precision[index]),
            float(recall[index]),
            float(thresholds[index]),
        ),
    )
    return float(thresholds[best_index])


def early_precision_ratio(labels, probabilities):
    positive_count = int(labels.sum())
    if labels.size == 0 or positive_count == 0:
        return float("nan")
    cutoff = np.partition(probabilities, -positive_count)[-positive_count]
    selected = probabilities >= cutoff
    return float(labels[selected].mean() / labels.mean())


def test_metrics(labels, logits, threshold):
    probabilities = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
    labels = labels.detach().cpu().numpy().reshape(-1).astype(int)
    predictions = (probabilities >= threshold).astype(int)
    return {
        "AUROC": float(roc_auc_score(labels, probabilities)),
        "AUPRC": float(average_precision_score(labels, probabilities)),
        "F1": float(f1_score(labels, predictions, zero_division=0)),
        "Precision": float(precision_score(labels, predictions, zero_division=0)),
        "Recall": float(recall_score(labels, predictions, zero_division=0)),
        "EPR": early_precision_ratio(labels, probabilities),
    }


def run(args):
    start_time = time.time()
    set_seed(args.seed)
    device = torch.device(
        f"cuda:{args.device}"
        if args.device != "-1" and torch.cuda.is_available()
        else "cpu"
    )
    dataset_dir = args.data_root / args.cell_type / f"TFs+{args.num}"
    train_data, validation_data, test_data, group_count, stage_count = (
        load_processed_data(dataset_dir)
    )
    expression_values = pd.read_csv(
        dataset_dir / "BL--ExpressionData.csv", index_col=0
    ).values
    expression = StandardScaler().fit_transform(expression_values.T).T.astype(np.float32)
    expression = torch.from_numpy(expression).to(device)

    train_split = load_split(dataset_dir, "Train_set.csv")
    validation_split = load_split(dataset_dir, "Validation_set.csv")
    train_graph = message_graph(train_split).to(device)
    test_graph = message_graph(
        np.concatenate((train_split, validation_split), axis=0)
    ).to(device)

    train_loader = DataLoader(
        PairDataset(train_data), batch_size=args.batch_size, shuffle=True
    )
    validation_loader = DataLoader(
        PairDataset(validation_data), batch_size=args.batch_size, shuffle=False
    )
    test_loader = DataLoader(
        PairDataset(test_data), batch_size=args.batch_size, shuffle=False
    )
    model = ScDSNI(
        gene_count=expression.shape[0],
        cell_count=expression.shape[1],
        group_count=group_count,
        stage_count=stage_count,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
        verbose=True,
        min_lr=1e-6,
    )
    loss_function = torch.nn.BCEWithLogitsLoss()
    early_stopping = EarlyStopping(args.patience)
    for epoch in range(args.train_epoch):
        model.train()
        for samples, labels in train_loader:
            samples = samples.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(samples, expression, train_graph)
            loss = loss_function(logits, labels.view(-1, 1))
            loss.backward()
            optimizer.step()

        labels, logits = collect_predictions(
            model, validation_loader, expression, train_graph, device
        )
        auroc, auprc = ranking_metrics(labels, logits)
        scheduler.step(auroc)
        print(
            f"Epoch {epoch + 1}/{args.train_epoch} - "
            f"validation AUROC: {auroc:.4f}, AUPRC: {auprc:.4f}"
        )
        if early_stopping.update(auroc, model):
            print("Early stopping")
            break

    validation_labels, validation_logits = collect_predictions(
        model, validation_loader, expression, train_graph, device
    )
    threshold = validation_threshold(validation_labels, validation_logits)
    labels, logits = collect_predictions(
        model, test_loader, expression, test_graph, device
    )
    metrics = test_metrics(labels, logits, threshold)
    metric_text = ", ".join(f"{name}: {value:.6f}" for name, value in metrics.items())
    print(f"Test metrics - {metric_text}")
    print(f"Validation F1 threshold: {threshold:.6f}")
    print(f"Runtime: {time.time() - start_time:.2f} seconds")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train, validate, and test scDSNI on one dataset"
    )
    parser.add_argument("--cell-type", choices=CELL_TYPES, default="hESC")
    parser.add_argument("--num", choices=(500, 1000), default=500, type=int)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--weight-decay", default=1e-5, type=float)
    parser.add_argument("--train-epoch", default=200, type=int)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--patience", default=10, type=int)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
