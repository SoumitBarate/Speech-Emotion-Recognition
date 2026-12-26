"""Steps 6 and 7: train the Part 1 MFCC-CNN or fine-tune the Part 2 wav2vec2 model.

Both models train on actors 01-18, pick the best epoch by macro F1 on the validation
actors 19-20 (early stopping), then test once on actors 21-24.

Step 6, --model cnn
  Input: the Step 5 Parquet files. Each clip is a 301 x 120 matrix (frames x values),
  where the 120 values are 40 MFCC, then 40 delta, then 40 delta-delta. The CNN reads
  them as an image with 3 channels (MFCC, delta, delta-delta), each 40 coefficients
  high and 301 frames wide. Training uses the clean + augmented clips.
  Model: 4 conv blocks (conv 3x3 -> batch norm -> ReLU -> max pool 2x2 -> dropout),
  global average pooling, a dense layer with dropout, and 8 outputs (softmax).

Step 7, --model wav2vec2
  Input: the raw 3 s clean clips at 16 kHz (Step 2), listed in ser.db (tables splits and
  clean_clips). Augmented training clips are added only if wav2vec2.use_augmented is true.
  Model: pretrained wav2vec2-base from torchaudio (torchaudio.pipelines.WAV2VEC2_BASE,
  no transformers library). Its CNN front end stays frozen; the 12 Transformer layers are
  fine-tuned. Head: mean over time -> dense -> ReLU -> dropout -> 8 outputs.

Outputs (<m> = cnn or wav2vec2):
  - models/<m>.pt: best checkpoint (weights + config)
  - models/<m>_history.csv: loss / accuracy / macro F1 per epoch
  - models/<m>_results.json: test accuracy, macro F1, per-class scores, confusion matrix
  - ser.db -> table predictions: one row per test clip (model, label, pred, 8 probabilities)
  - reports/figures/06_cnn_training.png, 07_cnn_confusion.png (CNN)
  - reports/figures/08_wav2vec2_training.png, 09_wav2vec2_confusion.png (wav2vec2)

Extra runs for Step 8: --seed N trains again with another seed and saves models/<m>_seedN_*.{csv,json}
and predictions as model '<m>_seedN' (no checkpoint, no charts), so the official run is kept.

Usage:
    python src/train.py --model cnn|wav2vec2 [--seed N] [--config config.yaml]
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
import soundfile as sf
import torch
import torchaudio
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


def save_training_plot(hist: pd.DataFrame, best_epoch: int, title: str, path: Path) -> None:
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
    fig.suptitle(f"{title} training (best epoch {best_epoch}, dashed line)")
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


def check_actor_split(metas: dict[str, pd.DataFrame]) -> None:
    actors = {s: set(metas[s]["actor"]) for s in SPLITS}
    if actors["train"] & actors["val"] or actors["train"] & actors["test"] or actors["val"] & actors["test"]:
        raise ValueError("an actor appears in more than one split")


def epoch_row(epoch: int, lr: float, train_loss: float, train_acc: float,
              va_logits: torch.Tensor, y_va: torch.Tensor, loss_fn: nn.Module) -> dict:
    va_pred = va_logits.argmax(1).cpu().numpy()
    va_true = y_va.cpu().numpy()
    return {"epoch": epoch, "lr": lr, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": loss_fn(va_logits, y_va).item(), "val_acc": accuracy_score(va_true, va_pred),
            "val_f1": f1_score(va_true, va_pred, average="macro")}


def print_epoch(row: dict, is_best: bool) -> None:
    print(f"  epoch {row['epoch']:>3}  train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f}  |  "
          f"val loss {row['val_loss']:.3f} acc {row['val_acc']:.3f} F1 {row['val_f1']:.3f}  "
          f"lr {row['lr']:.0e}{'  *best' if is_best else ''}")


def run_key(cfg: dict, model: str) -> str:
    """Name used for files and the predictions table: 'cnn' for the official run, 'cnn_seed1' etc. otherwise."""
    return model + cfg.get("run_tag", "")


def test_and_save(cfg: dict, key: str, title: str, figs: tuple[str, str] | None, probs: np.ndarray,
                  meta_te: pd.DataFrame, hist: pd.DataFrame, best_epoch: int, best_f1: float,
                  n_params: int, minutes: float, device: torch.device, extra: dict) -> None:
    """Score the test predictions once and save history, results, predictions and charts (figs=None: no charts)."""
    paths = cfg["paths"]
    models_dir = PROJECT_ROOT / paths["models_dir"]
    fig_dir = PROJECT_ROOT / paths["figures_dir"]
    names = [cfg["labels"]["emotions"][k] for k in sorted(cfg["labels"]["emotions"])]
    y_te = meta_te["label"].to_numpy(np.int64)

    hist.to_csv(models_dir / f"{key}_history.csv", index=False)
    if figs:
        save_training_plot(hist, best_epoch, title, fig_dir / figs[0])

    pred = probs.argmax(1)
    acc = accuracy_score(y_te, pred)
    f1 = f1_score(y_te, pred, average="macro")
    cm = confusion_matrix(y_te, pred, labels=range(len(names)))
    report = classification_report(y_te, pred, labels=range(len(names)), target_names=names,
                                   output_dict=True, zero_division=0)
    if figs:
        save_confusion_plot(cm, names, f"{title} on test actors 21-24 (acc {acc:.3f}, macro F1 {f1:.3f})",
                            fig_dir / figs[1])
    save_predictions(PROJECT_ROOT / paths["database"], key, meta_te, pred, probs)

    with open(models_dir / f"{key}_results.json", "w", encoding="utf-8") as f:
        json.dump({"model": key, "seed": cfg["seed"], "parameters": n_params, **extra, "epochs_run": len(hist),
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
    saved = f"{key}.pt, " if not cfg.get("run_tag") else ""
    print(f"Saved: {paths['models_dir']}/{saved}{key}_history.csv, {key}_results.json; "
          f"ser.db -> predictions (model = '{key}')" + (f"; figures {figs[0][:2]}, {figs[1][:2]}" if figs else ""))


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
    check_actor_split({s: data[s][2] for s in SPLITS})

    X_tr, y_tr = (torch.from_numpy(a).to(device) for a in data["train"][:2])
    X_va, y_va = (torch.from_numpy(a).to(device) for a in data["val"][:2])
    X_te = torch.from_numpy(data["test"][0]).to(device)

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
        row = epoch_row(epoch, opt.param_groups[0]["lr"], total_loss / len(y_tr), correct / len(y_tr),
                        va_logits, y_va, loss_fn)
        history.append(row)
        sched.step(row["val_loss"])

        is_best = row["val_f1"] > best_f1
        if is_best:
            best_f1, best_epoch = row["val_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print_epoch(row, is_best)
        if epoch - best_epoch >= cc["patience"]:
            print(f"Early stop: no validation F1 gain for {cc['patience']} epochs.")
            break
    minutes = (time.time() - start) / 60

    # Test once, with the best checkpoint.
    # Extra seed runs (Step 8) save only results and predictions, so the official checkpoint and charts stay.
    model.load_state_dict(best_state)
    official = not cfg.get("run_tag")
    if official:
        torch.save({"model": "cnn", "state_dict": best_state, "config": cc, "n_mfcc": n_mfcc,
                    "labels": names, "best_epoch": best_epoch, "val_f1": best_f1},
                   models_dir / "cnn.pt")
    probs = torch.softmax(predict(model, X_te, bs), dim=1).cpu().numpy()
    test_and_save(cfg, run_key(cfg, "cnn"), "MFCC-CNN",
                  ("06_cnn_training.png", "07_cnn_confusion.png") if official else None, probs,
                  data["test"][2], pd.DataFrame(history), best_epoch, best_f1, n_params, minutes,
                  device, {})
    return 0


# ---------------------------------------------------------------- Step 7: wav2vec2

def load_audio_split(cfg: dict, split: str, use_augmented: bool) -> tuple[np.ndarray, pd.DataFrame]:
    """Return the raw clips of one split as (clips, samples) float32, plus their metadata."""
    with sqlite3.connect(PROJECT_ROOT / cfg["paths"]["database"]) as conn:
        meta = pd.read_sql_query(
            """SELECT c.clip_id, c.actor, c.gender, c.emotion, c.emotion_code - 1 AS label,
                      s.split, 'none' AS aug_type, cc.clean_path AS path
               FROM clips c JOIN splits s USING (clip_id) JOIN clean_clips cc USING (clip_id)
               WHERE s.split = ? ORDER BY c.clip_id""", conn, params=(split,))
        if use_augmented and split == "train":
            aug = pd.read_sql_query(
                """SELECT c.clip_id, c.actor, c.gender, c.emotion, c.emotion_code - 1 AS label,
                          s.split, a.aug_type, a.aug_path AS path
                   FROM augmented_clips a JOIN clips c USING (clip_id) JOIN splits s USING (clip_id)
                   WHERE s.split = 'train' ORDER BY a.aug_id""", conn)
            meta = pd.concat([meta, aug], ignore_index=True)
    conn.close()
    if meta.empty:
        raise ValueError(f"no clips for split {split!r}: run Steps 2-3 first")

    sr = cfg["preprocess"]["sample_rate"]
    n = int(round(cfg["preprocess"]["clip_seconds"] * sr))
    X = np.empty((len(meta), n), dtype=np.float32)
    for i, p in enumerate(meta["path"]):
        x, file_sr = sf.read(PROJECT_ROOT / p, dtype="float32")
        if file_sr != sr or x.shape != (n,):
            raise ValueError(f"{p}: expected {n} mono samples at {sr} Hz, got {x.shape} at {file_sr} Hz")
        X[i] = x
    return X, meta


class Wav2Vec2Classifier(nn.Module):
    def __init__(self, n_classes: int, hidden_units: int, dropout: float, freeze_feature_encoder: bool):
        super().__init__()
        bundle = torchaudio.pipelines.WAV2VEC2_BASE
        self.sample_rate = bundle.sample_rate
        self.encoder = bundle.get_model()   # downloads the pretrained weights once (360 MB)
        if freeze_feature_encoder:
            for p in self.encoder.feature_extractor.parameters():
                p.requires_grad = False
        dim = self.encoder.encoder.transformer.layers[0].attention.embed_dim  # 768
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden_units), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(hidden_units, n_classes))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.encoder(wave)        # (batch, frames, 768); 149 frames for 3 s
        return self.head(hidden.mean(dim=1))  # average over time, then classify


@torch.no_grad()
def predict_wave(model: nn.Module, X: torch.Tensor, batch_size: int, device: torch.device,
                 bf16: bool) -> torch.Tensor:
    """Return float32 logits on the CPU for every clip in X (CPU tensor)."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            out.append(model(X[i:i + batch_size].to(device)).float().cpu())
    return torch.cat(out)


def train_wav2vec2(cfg: dict) -> int:
    wc = cfg["wav2vec2"]
    models_dir = PROJECT_ROOT / cfg["paths"]["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / cfg["paths"]["figures_dir"]).mkdir(parents=True, exist_ok=True)
    names = [cfg["labels"]["emotions"][k] for k in sorted(cfg["labels"]["emotions"])]

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    bf16 = bool(wc["bf16"]) and device.type == "cuda" and torch.cuda.is_bf16_supported()

    data = {s: load_audio_split(cfg, s, wc["use_augmented"]) for s in SPLITS}
    for s in SPLITS:
        X, meta = data[s]
        print(f"  {s:<5} {len(meta):>5} clips ({', '.join(f'{k} {v}' for k, v in meta['aug_type'].value_counts().items())}), "
              f"{X.shape[1]} samples each, actors {sorted(int(a) for a in meta['actor'].unique())}")
    check_actor_split({s: data[s][1] for s in SPLITS})

    X_tr = torch.from_numpy(data["train"][0])
    y_tr = torch.from_numpy(data["train"][1]["label"].to_numpy(np.int64).copy())
    X_va = torch.from_numpy(data["val"][0])
    y_va = torch.from_numpy(data["val"][1]["label"].to_numpy(np.int64).copy())
    X_te = torch.from_numpy(data["test"][0])

    model = Wav2Vec2Classifier(len(names), wc["hidden_units"], wc["head_dropout"],
                               wc["freeze_feature_encoder"]).to(device)
    if model.sample_rate != cfg["preprocess"]["sample_rate"]:
        raise ValueError(f"wav2vec2 expects {model.sample_rate} Hz audio")
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {n_params:,} parameters ({n_train:,} trained)" + (", bf16" if bf16 else ""))

    loss_fn = nn.CrossEntropyLoss()
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": wc["encoder_lr"]},
                             {"params": model.head.parameters(), "lr": wc["head_lr"]}],
                            weight_decay=wc["weight_decay"])
    bs = wc["batch_size"]
    steps_per_epoch = (len(y_tr) + bs - 1) // bs
    total_steps = steps_per_epoch * wc["max_epochs"]
    warmup = max(1, int(wc["warmup_fraction"] * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: (step + 1) / warmup if step < warmup
        else max(0.0, (total_steps - step) / (total_steps - warmup)))
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])

    history, best_f1, best_epoch, best_state = [], -1.0, 0, None
    start = time.time()
    for epoch in range(1, wc["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(y_tr), generator=gen)
        total_loss, correct = 0.0, 0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            xb, yb = X_tr[idx].to(device, non_blocking=True), y_tr[idx].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(xb)
            loss = loss_fn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), wc["grad_clip"])
            opt.step()
            sched.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()

        va_logits = predict_wave(model, X_va, bs, device, bf16)
        row = epoch_row(epoch, opt.param_groups[0]["lr"], total_loss / len(y_tr), correct / len(y_tr),
                        va_logits, y_va, loss_fn)
        row["minutes"] = round((time.time() - start) / 60, 2)
        history.append(row)

        is_best = row["val_f1"] > best_f1
        if is_best:
            best_f1, best_epoch = row["val_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print_epoch(row, is_best)
        if epoch - best_epoch >= wc["patience"]:
            print(f"Early stop: no validation F1 gain for {wc['patience']} epochs.")
            break
    minutes = (time.time() - start) / 60

    # Test once, with the best checkpoint.
    model.load_state_dict(best_state)
    official = not cfg.get("run_tag")
    if official:
        torch.save({"model": "wav2vec2", "base": "torchaudio.pipelines.WAV2VEC2_BASE", "state_dict": best_state,
                    "config": wc, "sample_rate": model.sample_rate, "labels": names,
                    "best_epoch": best_epoch, "val_f1": best_f1}, models_dir / "wav2vec2.pt")
    probs = torch.softmax(predict_wave(model, X_te, bs, device, bf16), dim=1).numpy()
    test_and_save(cfg, run_key(cfg, "wav2vec2"), "wav2vec2",
                  ("08_wav2vec2_training.png", "09_wav2vec2_confusion.png") if official else None, probs,
                  data["test"][1], pd.DataFrame(history), best_epoch, best_f1, n_params, minutes,
                  device, {"trained_parameters": n_train, "train_clips": len(y_tr),
                           "use_augmented": bool(wc["use_augmented"]), "bf16": bf16})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["cnn", "wav2vec2"], required=True)
    parser.add_argument("--config", default=PROJECT_ROOT / "config.yaml", type=Path)
    parser.add_argument("--seed", type=int, help="extra run with this seed (Step 8); results are saved as "
                        "<model>_seed<N>, without a checkpoint or charts. Default: the seed in config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None and args.seed != cfg["seed"]:
        cfg["seed"], cfg["run_tag"] = args.seed, f"_seed{args.seed}"
    return train_wav2vec2(cfg) if args.model == "wav2vec2" else train_cnn(cfg)


if __name__ == "__main__":
    sys.exit(main())
