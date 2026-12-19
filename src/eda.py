"""Step 2 EDA: class balance, clip lengths and volume.

Reads the `clips` and `clean_clips` tables (run ingest.py and preprocess.py first)
and saves charts to reports/figures/.

Usage:
    python src/eda.py [--config config.yaml]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save files only, no window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMOTION_ORDER = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=PROJECT_ROOT / "config.yaml", type=Path)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    db_path = PROJECT_ROOT / cfg["paths"]["database"]
    fig_dir = PROJECT_ROOT / cfg["paths"]["figures_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    limit = cfg["preprocess"]["clip_seconds"]

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql(
            "SELECT c.*, k.* FROM clips c JOIN clean_clips k USING (clip_id) WHERE c.is_valid = 1",
            conn,
        )
    if df.empty:
        print("No cleaned clips found. Run src/preprocess.py first.", file=sys.stderr)
        return 1
    df = df.loc[:, ~df.columns.duplicated()]
    sns.set_theme(style="whitegrid")
    saved = []

    # 1. Class balance
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.countplot(data=df, x="emotion", hue="gender", order=EMOTION_ORDER, ax=ax)
    ax.set(title="Clips per emotion and gender", xlabel="", ylabel="Clips")
    saved.append(_save(fig, fig_dir / "01_class_balance.png"))

    # 2. Clip lengths: before and after silence trimming
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(df["orig_duration_s"], bins=40, label="Original", ax=ax, alpha=0.5)
    sns.histplot(df["trimmed_duration_s"], bins=40, label="After trimming silence", ax=ax, alpha=0.5)
    ax.axvline(limit, color="black", linestyle="--", label=f"Fixed length ({limit} s)")
    ax.set(title="Clip length before and after trimming", xlabel="Seconds", ylabel="Clips")
    ax.legend()
    saved.append(_save(fig, fig_dir / "02_clip_lengths.png"))

    # 3. Speech length per emotion
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=df, x="emotion", y="trimmed_duration_s", order=EMOTION_ORDER, ax=ax)
    ax.axhline(limit, color="black", linestyle="--")
    ax.set(title="Speech length per emotion (after trimming)", xlabel="", ylabel="Seconds")
    saved.append(_save(fig, fig_dir / "03_length_by_emotion.png"))

    # 4. Volume per actor, before normalisation
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.boxplot(data=df, x="actor", y="orig_rms_db", hue="gender", dodge=False, ax=ax)
    ax.set(title="Original loudness per actor (before normalisation)",
           xlabel="Actor", ylabel="RMS (dB)")
    saved.append(_save(fig, fig_dir / "04_volume_by_actor.png"))

    # 5. Volume per emotion, after normalisation (the emotion cue that remains)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=df, x="emotion", y="clean_rms_db", order=EMOTION_ORDER, ax=ax)
    ax.set(title="Loudness per emotion after peak normalisation", xlabel="", ylabel="RMS (dB)")
    saved.append(_save(fig, fig_dir / "05_volume_by_emotion.png"))

    # Text summary
    print("Clips per emotion:\n" + df["emotion"].value_counts().reindex(EMOTION_ORDER).to_string())
    print("\nSpeech length after trimming, by emotion (s):")
    print(df.groupby("emotion")["trimmed_duration_s"].describe(percentiles=[0.5, 0.95])
          .reindex(EMOTION_ORDER)[["mean", "50%", "95%", "max"]].round(2).to_string())
    over = df["trimmed_duration_s"] > limit
    print(f"\nLonger than {limit} s after trimming: {over.sum()} clips ({over.mean():.1%})")
    for t in (3.0, 3.5, 4.0):
        print(f"  share fully kept at {t} s: {(df['trimmed_duration_s'] <= t).mean():.1%}")
    print(f"\nOriginal loudness range across actors (median RMS dB): "
          f"{df.groupby('actor')['orig_rms_db'].median().min():.1f} to "
          f"{df.groupby('actor')['orig_rms_db'].median().max():.1f}")
    print("\nSaved charts:\n" + "\n".join(f"  {p.relative_to(PROJECT_ROOT).as_posix()}" for p in saved))
    return 0


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


if __name__ == "__main__":
    sys.exit(main())
