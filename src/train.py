"""Step 6: train the Part 1 MFCC-CNN (Step 7, wav2vec2, will be added here later).

Input: the Step 5 Parquet files. Each clip is a 301 x 120 matrix (frames x values),
where the 120 values are 40 MFCC, then 40 delta, then 40 delta-delta. The CNN reads
them as an image with 3 channels (MFCC, delta, delta-delta), each 40 coefficients
high and 301 frames wide.

Model: 4 conv blocks (conv 3x3 -> batch norm -> ReLU -> max pool 2x2 -> dropout),
global average pooling, a dense layer with dropout, and 8 outputs (softmax).

Training: train on actors 01-18 (clean + augmented), pick the best epoch by macro F1
on the validation actors 19-20 (early stopping), then test once on actors 21-24.

Outputs:
  - models/cnn.pt: best checkpoint (weights + config)
  - models/cnn_history.csv: loss / accuracy / macro F1 per epoch
  - models/cnn_results.json: test accuracy, macro F1, per-class scores, confusion matrix
  - ser.db -> table predictions: one row per test clip (model, label, pred, 8 probabilities)
  - reports/figures/06_cnn_training.png, 07_cnn_confusion.png

Usage:
    python src/train.py --model cnn [--config config.yaml]
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns
import torch
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("train", "val", "test")


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(path: Path, n_mfcc: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return X (clips, 3, n_mfcc, frames), labels, and the metadata columns."""
    table = pq.read_table(path)
    frames, values = json.loads(table.schema.metadata[b"feature_shape"])
    if values != 3 * n_mfcc:
        raise ValueError(f"{path.name}: {values} values per frame, expected {3 * n_mfcc}")
    flat = np.asarray(table.column("features").combine_chunks().flatten())
    X = flat.reshape(len(table), frames, 3, n_mfcc).transpose(0, 2, 3, 1)
    meta = table.drop(["features"]).to_pandas()
    return np.ascontiguousarray(X, dtype=np.float32), meta["label"].to_numpy(np.int64), meta


class MfccCnn(nn.Module):
    def __init__(self, n_classes: int, channels: list[int], conv_dropout: float,
                 hidden_units: int, dense_dropout: float):
        super().__init__()
        blocks, c_in = [], 3
        for c_out in channels:
            blocks += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout(conv_dropout)]
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(c_in, hidden_units), nn.ReLU(inplace=True),
            nn.Dropout(dense_dropout), nn.Linear(hidden_units, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Return the logits for every clip in X."""
    model.eval()
    return torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])


def save_training_plot(hist: pd.DataFrame, best_epoch: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(hist["epoch"], hist["train_loss"], label="train")
    axes[0].plot(hist["epoch"], hist["val_loss"], label="validation")
    axes[0].set(title="Loss", xlabel="epoch", ylabel="cross-entropy")
    axes[1].plot(hist["epoch"], hist["train_acc"], label="train accuracy")
    axes[1].plot(hist["epoch"], hist["val_acc"], label="validation accuracy")
    axes[1].plot(hist["epoch"], hist["val_f1"], label="validation macro F1")
    axes[1].set(title="Accuracy and macro F1", xlabel="epoch", ylim=(0, 1))
    for ax in axes:
        ax.axvline(best_epoch, color="grey", linestyle="--", linewidth=1)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"MFCC-CNN training (best epoch {best_epoch}, dashed line)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_confusion_plot(cm: np.ndarray, names: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_predictions(db_path: Path, model_name: str, meta: pd.DataFrame,
                     pred: np.ndarray, probs: np.ndarray) -> None:
    rows = pd.DataFrame({"model": model_name, "clip_id": meta["clip_id"], "split": meta["split"],
                         "label": meta["label"], "pred": pred})
    for k in range(probs.shape[1]):
        rows[f"p_{k}"] = probs[:, k]
    with sqlite3.connect(db_path) as conn:
        cols = ", ".join(f"p_{k} REAL" for k in range(probs.shape[1]))
        conn.execute(f"""CREATE TABLE IF NOT EXISTS predictions (
                           model TEXT, clip_id INTEGER, split TEXT, label INTEGER,
                           pred INTEGER, {cols}, PRIMARY KEY (model, clip_id))""")
        conn.execute("DELETE FROM predictions WHERE model = ?", (model_name,))
        rows.to_sql("predictions", conn, if_exists="append", index=False)
    conn.close()


def train_cnn(cfg: dict) -> int:
    cc, n_mfcc = cfg["cnn"], cfg["features"]["n_mfcc"]
    paths = cfg["paths"]
    feat_dir = PROJECT_ROOT / paths["features_dir"]
    models_dir = PROJECT_ROOT / paths["models_dir"]
    fig_dir = PROJECT_ROOT / paths["figures_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = [cfg["labels"]["emotions"][k] for k in sorted(cfg["labels"]["emotions"])]

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    try:
        data = {s: load_split(feat_dir / f"{s}.parquet", n_mfcc) for s in SPLITS}
    except FileNotFoundError as e:
        print(f"Missing feature file ({e.filename}). Run Step 5 first.", file=sys.stderr)
        return 1
    for s in SPLITS:
        X, y, meta = data[s]
        print(f"  {s:<5} {len(y):>5} clips, input {X.shape[1:]}, actors {sorted(int(a) for a in meta['actor'].unique())}")
    actors = {s: set(data[s][2]["actor"]) for s in SPLITS}
    if actors["train"] & actors["val"] or actors["train"] & actors["test"] or actors["val"] & actors["test"]:
        raise ValueError("an actor appears in more than one split")

    X_tr, y_tr = (torch.from_numpy(a).to(device) for a in data["train"][:2])
    X_va, y_va = (torch.from_numpy(a).to(device) for a in data["val"][:2])
    X_te = torch.from_numpy(data["test"][0]).to(device)
    y_te = data["test"][1]

    model = MfccCnn(len(names), cc["channels"], cc["conv_dropout"],
                    cc["hidden_units"], cc["dense_dropout"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters")
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=cc["learning_rate"], weight_decay=cc["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=cc["lr_patience"])
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])

    history, best_f1, best_epoch, best_state = [], -1.0, 0, None
    bs, start = cc["batch_size"], time.time()
    for epoch in range(1, cc["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(y_tr), generator=gen).to(device)
        total_loss, correct = 0.0, 0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            logits = model(X_tr[idx])
            loss = loss_fn(logits, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(1) == y_tr[idx]).sum().item()

        va_logits = predict(model, X_va, bs)
        va_loss = loss_fn(va_logits, y_va).item()
        va_pred = va_logits.argmax(1).cpu().numpy()
        va_true = y_va.cpu().numpy()
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"],
               "train_loss": total_loss / len(y_tr), "train_acc": correct / len(y_tr),
               "val_loss": va_loss, "val_acc": accuracy_score(va_true, va_pred),
               "val_f1": f1_score(va_true, va_pred, average="macro")}
        history.append(row)
        sched.step(va_loss)

        marker = ""
        if row["val_f1"] > best_f1:
            best_f1, best_epoch = row["val_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = "  *best"
        print(f"  epoch {epoch:>3}  train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f}  |  "
              f"val loss {va_loss:.3f} acc {row['val_acc']:.3f} F1 {row['val_f1']:.3f}  "
              f"lr {row['lr']:.0e}{marker}")
        if epoch - best_epoch >= cc["patience"]:
            print(f"Early stop: no validation F1 gain for {cc['patience']} epochs.")
            break
    minutes = (time.time() - start) / 60

    hist = pd.DataFrame(history)
    hist.to_csv(models_dir / "cnn_history.csv", index=False)
    save_training_plot(hist, best_epoch, fig_dir / "06_cnn_training.png")

    # Test once, with the best checkpoint.
    model.load_state_dict(best_state)
    torch.save({"model": "cnn", "state_dict": best_state, "config": cc, "n_mfcc": n_mfcc,
                "labels": names, "best_epoch": best_epoch, "val_f1": best_f1},
               models_dir / "cnn.pt")
    probs = torch.softmax(predict(model, X_te, bs), dim=1).cpu().numpy()
    pred = probs.argmax(1)
    acc = accuracy_score(y_te, pred)
    f1 = f1_score(y_te, pred, average="macro")
    cm = confusion_matrix(y_te, pred, labels=range(len(names)))
    report = classification_report(y_te, pred, labels=range(len(names)), target_names=names,
                                   output_dict=True, zero_division=0)
    save_confusion_plot(cm, names, f"MFCC-CNN on test actors 21-24 (acc {acc:.3f}, macro F1 {f1:.3f})",
                        fig_dir / "07_cnn_confusion.png")
    save_predictions(PROJECT_ROOT / paths["database"], "cnn", data["test"][2], pred, probs)

    with open(models_dir / "cnn_results.json", "w", encoding="utf-8") as f:
        json.dump({"model": "cnn", "parameters": n_params, "epochs_run": len(hist),
                   "best_epoch": best_epoch, "val_macro_f1": round(best_f1, 4),
                   "test_accuracy": round(acc, 4), "test_macro_f1": round(f1, 4),
                   "train_minutes": round(minutes, 1), "device": str(device),
                   "per_class": {n: {k: round(report[n][k], 4) for k in ("precision", "recall", "f1-score")}
                                 for n in names},
                   "confusion_matrix": cm.tolist(), "labels": names}, f, indent=2)

    print(f"\nTraining: {len(hist)} epochs in {minutes:.1f} min; best epoch {best_epoch} "
          f"(validation macro F1 {best_f1:.3f})")
    print(f"TEST (actors 21-24, {len(y_te)} clips): accuracy {acc:.3f}, macro F1 {f1:.3f}")
    print(f"  {'emotion':<10} precision  recall  F1")
    for n in names:
        r = report[n]
        print(f"  {n:<10} {r['precision']:>9.3f} {r['recall']:>7.3f} {r['f1-score']:>5.3f}")
    print(f"Saved: {paths['models_dir']}/cnn.pt, cnn_history.csv, cnn_results.json; "
          f"ser.db -> predictions; figures 06, 07")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["cnn", "wav2vec2"], required=True)
    parser.add_argument("--config", default=PROJECT_ROOT / "config.yaml", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.model == "wav2vec2":
        print("wav2vec2 fine-tuning is Step 7 and is not written yet.", file=sys.stderr)
        return 1
    return train_cnn(cfg)


if __name__ == "__main__":
    sys.exit(main())
