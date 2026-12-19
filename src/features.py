"""Step 5: extract MFCC features for Part 1 (MFCC-CNN) and save them as Parquet.

For every clip (clean train/val/test clips + augmented train clips):
  1. cut the 3 s audio into 25 ms frames with a 10 ms hop (STFT)
  2. take 40 MFCCs per frame, plus their delta and delta-delta -> 120 values
     A 3 s clip gives 301 frames, so each clip is a 301 x 120 matrix.

Then scale each of the 120 values to mean 0 and standard deviation 1, using
statistics from the TRAINING clips only (clean + augmented). Validation and test
clips are scaled with those same numbers, so no information leaks from them.

Outputs (in features/):
  - train.parquet, val.parquet, test.parquet: one row per clip
      clip_id, aug_type ('none' for clean clips), actor, gender, emotion,
      label (0-7 = emotion_code - 1), split, features (301*120 float32,
      frame-major: reshape to (301, 120))
  - scaler.json: the training mean/std per value, plus the feature settings,
    so new clips (e.g. on the dashboard) can be processed the same way

Usage:
    python src/features.py [--config config.yaml]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("train", "val", "test")


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_mfcc(y: np.ndarray, sr: int, fc: dict) -> np.ndarray:
    """Return a (frames, 3 * n_mfcc) matrix: MFCC, delta, delta-delta per frame."""
    win = int(round(fc["frame_ms"] * sr / 1000))
    hop = int(round(fc["hop_ms"] * sr / 1000))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=fc["n_mfcc"], n_fft=fc["n_fft"],
                                win_length=win, hop_length=hop, n_mels=fc["n_mels"])
    d1 = librosa.feature.delta(mfcc, width=fc["delta_width"], order=1)
    d2 = librosa.feature.delta(mfcc, width=fc["delta_width"], order=2)
    return np.concatenate([mfcc, d1, d2], axis=0).T.astype(np.float32)


def load_clip_list(db_path: Path) -> pd.DataFrame:
    """All clean clips with their split, plus the augmented training clips."""
    with sqlite3.connect(db_path) as conn:
        clean = pd.read_sql_query(
            """SELECT c.clip_id, 'none' AS aug_type, c.actor, c.gender, c.emotion,
                      c.emotion_code, s.split, cc.clean_path AS path
               FROM clips c JOIN clean_clips cc USING (clip_id) JOIN splits s USING (clip_id)""",
            conn)
        aug = pd.read_sql_query(
            """SELECT c.clip_id, a.aug_type, c.actor, c.gender, c.emotion,
                      c.emotion_code, s.split, a.aug_path AS path
               FROM augmented_clips a JOIN clips c USING (clip_id) JOIN splits s USING (clip_id)""",
            conn)
    conn.close()
    if not aug.empty and (aug["split"] != "train").any():
        raise ValueError("augmented clips found outside the train split")
    df = pd.concat([clean, aug], ignore_index=True)
    df["label"] = df["emotion_code"] - 1
    return df.sort_values(["split", "clip_id", "aug_type"]).reset_index(drop=True)


def write_parquet(df: pd.DataFrame, feats: np.ndarray, path: Path, shape: tuple[int, int]) -> None:
    flat = pa.array(feats.reshape(-1), type=pa.float32())
    table = pa.table({
        "clip_id": pa.array(df["clip_id"], type=pa.int32()),
        "aug_type": pa.array(df["aug_type"]),
        "actor": pa.array(df["actor"], type=pa.int8()),
        "gender": pa.array(df["gender"]),
        "emotion": pa.array(df["emotion"]),
        "label": pa.array(df["label"], type=pa.int8()),
        "split": pa.array(df["split"]),
        "features": pa.FixedSizeListArray.from_arrays(flat, shape[0] * shape[1]),
    })
    table = table.replace_schema_metadata({"feature_shape": json.dumps(list(shape))})
    pq.write_table(table, path, compression="zstd")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=PROJECT_ROOT / "config.yaml", type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    fc, sr = cfg["features"], cfg["preprocess"]["sample_rate"]
    db_path = PROJECT_ROOT / cfg["paths"]["database"]
    out_dir = PROJECT_ROOT / cfg["paths"]["features_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        df = load_clip_list(db_path)
    except (pd.errors.DatabaseError, ValueError) as e:
        print(f"Cannot read the clip list ({e}). Run Steps 2-4 first.", file=sys.stderr)
        return 1

    feats = []
    for i, path in enumerate(df["path"], 1):
        y, file_sr = sf.read(PROJECT_ROOT / path, dtype="float32")
        if file_sr != sr:
            raise ValueError(f"{path} is {file_sr} Hz, expected {sr} Hz")
        feats.append(extract_mfcc(y, sr, fc))
        if i % 500 == 0 or i == len(df):
            print(f"  extracted {i}/{len(df)}")
    shapes = {f.shape for f in feats}
    if len(shapes) != 1:
        raise ValueError(f"clips gave different feature shapes: {shapes}")
    shape = shapes.pop()
    X = np.stack(feats)  # (clips, frames, 120)
    if not np.isfinite(X).all():
        raise ValueError("features contain NaN or infinite values")

    train = (df["split"] == "train").to_numpy()
    mean = X[train].mean(axis=(0, 1))
    std = X[train].std(axis=(0, 1))
    std[std < 1e-8] = 1.0  # avoid dividing by zero
    X = (X - mean) / std

    for name in SPLITS:
        m = (df["split"] == name).to_numpy()
        write_parquet(df[m], X[m], out_dir / f"{name}.parquet", shape)

    with open(out_dir / "scaler.json", "w", encoding="utf-8") as f:
        json.dump({
            "fitted_on": "train split (clean + augmented)",
            "n_train_clips": int(train.sum()),
            "feature_shape": list(shape),
            "layout": f"{fc['n_mfcc']} MFCC, then {fc['n_mfcc']} delta, then {fc['n_mfcc']} delta-delta",
            "sample_rate": sr,
            "settings": fc,
            "mean": mean.round(6).tolist(),
            "std": std.round(6).tolist(),
        }, f, indent=2)

    print(f"\nFeature shape per clip: {shape[0]} frames x {shape[1]} values")
    for name in SPLITS:
        m = (df["split"] == name).to_numpy()
        part = df[m]
        size_mb = (out_dir / f"{name}.parquet").stat().st_size / 1e6
        counts = part["aug_type"].value_counts().to_dict()
        print(f"  {name:<5} {m.sum():>5} clips {counts}  "
              f"scaled mean {X[m].mean():+.3f}, std {X[m].std():.3f}  ({size_mb:.0f} MB)")
    print(f"Saved to {out_dir.relative_to(PROJECT_ROOT)}/ (train/val/test.parquet, scaler.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
