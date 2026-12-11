"""Train and evaluate ASRT-Net on VEED with leave-one-subject-out folds."""

import argparse
import json
import os
import random
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from asrt_net import build_asrt_net
from preprocessing._io import write

SEED = 20261112
BATCH_SIZE = 64


def load_participants(directory):
    participants = {}
    for path in sorted(directory.glob("sub-*.npz")):
        with np.load(path, allow_pickle=False) as packet:
            x, y = packet["x"], packet["y"]
            if "subject" in packet and not np.all(packet["subject"] == path.stem):
                raise ValueError(f"{path.name}: subject IDs must match the filename.")
        if y.ndim != 1 or x.shape != (len(y), 21, 62, 5):
            raise ValueError(f"{path.name}: expected x shaped (N, 21, 62, 5) and y shaped (N,).")
        x = x.astype(np.float32, copy=False)
        if not np.isfinite(x).all() or set(y) != {0, 1}:
            raise ValueError(f"{path.name}: expected finite features and both classes 0 and 1.")
        participants[path.stem] = (x, y.astype(np.int64, copy=False))
    if len(participants) < 6:
        raise ValueError("Provide at least six sub-*.npz files for training, validation, and testing.")
    return participants


def make_folds(participants, path):
    subjects = set(participants)
    if path is not None:
        plan = json.loads(path.read_text(encoding="utf-8-sig"))
        folds = plan["custom_splits"]
        if (
            len(folds) != len(subjects)
            or {row["test"] for row in folds} != subjects
            or {row["fold"] for row in folds} != set(range(1, len(subjects) + 1))
        ):
            raise ValueError("The split file must specify one numbered fold for each participant.")
        for row in folds:
            pool = subjects - {row["test"]}
            train, val = row["inner_train"], row["validation"]
            if (
                len(val) != 4
                or len(train) + len(val) != len(pool)
                or len(row["train_pool"]) != len(pool)
                or set(row["train_pool"]) != pool
                or set(train + val) != pool
            ):
                raise ValueError(f"Invalid inner training, validation, or test split in fold {row['fold']}.")
        return sorted(folds, key=lambda row: row["fold"])

    folds = []
    for fold, test in enumerate(sorted(subjects), 1):
        pool = sorted(subjects - {test})
        indices = np.random.default_rng(SEED + fold).permutation(len(pool))[:4]
        val = sorted(pool[index] for index in indices)
        folds.append(dict(
            fold=fold, test=test, train_pool=pool, validation=val,
            inner_train=sorted(set(pool) - set(val)),
        ))
    return folds


def batches(participants, subjects, *, train=False, pin_memory=False):
    x = torch.from_numpy(np.concatenate([participants[subject][0] for subject in subjects]))
    y = torch.from_numpy(np.concatenate([participants[subject][1] for subject in subjects]))
    sampler = None
    if train:
        # Give each participant/class pair equal total sampling weight.
        weights = []
        for subject in subjects:
            labels = participants[subject][1]
            weights.append(1.0 / np.bincount(labels, minlength=2)[labels])
        sampler = WeightedRandomSampler(
            np.concatenate(weights), len(y), replacement=True,
            generator=torch.Generator().manual_seed(SEED),
        )
    return DataLoader(
        TensorDataset(x, y), batch_size=BATCH_SIZE, sampler=sampler, pin_memory=pin_memory,
    )


def initialize(device):
    random.seed(SEED)
    np.random.seed(SEED)
    model = build_asrt_net(seed=SEED).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    return model, optimizer


def train_epoch(model, optimizer, loader, device):
    model.train()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y, label_smoothing=0.10)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()


def scores(y, prediction):
    confusion = np.bincount(2 * y + prediction, minlength=4).reshape(2, 2)
    true_positives = confusion.diagonal()
    support = confusion.sum(axis=1)
    return dict(
        accuracy=float(true_positives.sum() / confusion.sum()),
        macro_f1=float((2 * true_positives / (support + confusion.sum(axis=0))).mean()),
        balanced_accuracy=float((true_positives / support).mean()),
    )


@torch.inference_mode()
def evaluate(model, loader, participants, subjects, device):
    model.eval()
    prediction = torch.cat([model(x.to(device)).cpu() for x, _ in loader])
    if not prediction.isfinite().all():
        raise ValueError("The model produced nonfinite predictions.")
    prediction = prediction.argmax(dim=1).numpy()
    results, offset = [], 0
    for subject in subjects:
        y = participants[subject][1]
        results.append(scores(y, prediction[offset:offset + len(y)]))
        offset += len(y)
    return {key: mean(row[key] for row in results) for key in results[0]}


def run_fold(participants, fold, epochs, device):
    val = fold["validation"]
    model, optimizer = initialize(device)
    training = batches(participants, fold["inner_train"], train=True, pin_memory=device.type == "cuda")
    validation = batches(participants, val)
    history = []
    for epoch in range(1, epochs + 1):
        train_epoch(model, optimizer, training, device)
        history.append(dict(epoch=epoch, **evaluate(model, validation, participants, val, device)))
    selected = max(history, key=lambda row: (row["accuracy"], row["macro_f1"]))
    del model, optimizer, training, validation

    model, optimizer = initialize(device)
    refit = batches(participants, fold["train_pool"], train=True, pin_memory=device.type == "cuda")
    for _ in range(selected["epoch"]):
        train_epoch(model, optimizer, refit, device)
    test = [fold["test"]]
    return dict(
        split=fold, selected=selected,
        test=evaluate(model, batches(participants, test), participants, test, device),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Directory of per-participant feature files")
    parser.add_argument("--output", type=Path, default=Path("runs/veed"), help="Evaluation output directory")
    parser.add_argument("--splits", type=Path, help="Optional archived JSON containing custom_splits")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum number of epochs for model selection")
    parser.add_argument("--fold", type=int, help="Run only this numbered fold")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    participants = load_participants(args.data)
    folds = make_folds(participants, args.splits)
    if args.fold is not None:
        folds = [row for row in folds if row["fold"] == args.fold]
        if not folds:
            parser.error("--fold is outside the available LOSO folds")

    results = []
    for fold in folds:
        result = run_fold(participants, fold, args.epochs, device)
        write(args.output / f"fold_{fold['fold']:02d}.json", result)
        print(f"Fold {fold['fold']}: accuracy {result['test']['accuracy']:.2%}", flush=True)
        results.append(result["test"])
    if args.fold is None:
        summary = {
            key: {"mean": mean(row[key] for row in results), "std": stdev(row[key] for row in results)}
            for key in results[0]
        }
        write(args.output / "summary.json", {"folds": len(folds), "test": summary})


if __name__ == "__main__":
    main()
