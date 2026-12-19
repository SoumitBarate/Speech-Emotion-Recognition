"""Step 2: clean every valid clip and save it as a 16 kHz mono WAV.

For each clip in the `clips` table (is_valid = 1):
  1. load and resample to 16 kHz mono
  2. reduce background noise lightly (noisereduce)
  3. trim silence at the start and end
  4. peak-normalise the volume
  5. pad (with silence at the end) or cut to a fixed length

The original dataset is never modified. Cleaned clips go to `processed/clean/`,
and per-clip statistics go to the `clean_clips` table, which the EDA script uses.

Usage:
    python src/preprocess.py [--config config.yaml]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCHEMA = """
CREATE TABLE clean_clips (
    clip_id            INTEGER PRIMARY KEY REFERENCES clips(clip_id),
    clean_path         TEXT    NOT NULL,  -- relative to the project root
    orig_duration_s    REAL    NOT NULL,  -- after resampling, before trimming
    trimmed_duration_s REAL    NOT NULL,  -- speech length after silence removal
    lead_silence_s     REAL    NOT NULL,
    trail_silence_s    REAL    NOT NULL,
    orig_peak          REAL    NOT NULL,  -- volume before normalisation
    orig_rms_db        REAL    NOT NULL,
    clean_rms_db       REAL    NOT NULL,  -- volume after normalisation (speech part only)
    cut_s              REAL    NOT NULL,  -- seconds of speech removed by the fixed length
    pad_s              REAL    NOT NULL   -- seconds of silence added by the fixed length
);
"""


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def rms_db(y: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(y)))) if y.size else 0.0
    return 20.0 * np.log10(max(rms, 1e-10))


def fix_length(y: np.ndarray, size: int, cut_from: str) -> np.ndarray:
    if len(y) > size and cut_from == "center":
        start = (len(y) - size) // 2
        return y[start:start + size]
    return librosa.util.fix_length(y, size=size)  # cuts the end or pads zeros at the end


def clean_clip(path: Path, pp: dict) -> tuple[np.ndarray, dict]:
    sr = pp["sample_rate"]
    y, _ = librosa.load(path, sr=sr, mono=True)  # stereo clips are averaged to mono
    stats = {
        "orig_duration_s": len(y) / sr,
        "orig_peak": float(np.max(np.abs(y))),
        "orig_rms_db": rms_db(y),
    }

    nrc = pp["noise_reduction"]
    if nrc["enabled"]:
        # Run on the full clip: the silent parts help estimate the noise.
        y = nr.reduce_noise(y=y, sr=sr, stationary=nrc["stationary"],
                            prop_decrease=nrc["prop_decrease"]).astype(np.float32)

    trimmed, (start, end) = librosa.effects.trim(y, top_db=pp["trim_top_db"])
    stats["trimmed_duration_s"] = len(trimmed) / sr
    stats["lead_silence_s"] = start / sr
    stats["trail_silence_s"] = (len(y) - end) / sr

    peak = float(np.max(np.abs(trimmed)))
    if peak > 0:
        trimmed = trimmed * (pp["target_peak"] / peak)
    stats["clean_rms_db"] = rms_db(trimmed)

    size = int(round(pp["clip_seconds"] * sr))
    stats["cut_s"] = max(len(trimmed) - size, 0) / sr
    stats["pad_s"] = max(size - len(trimmed), 0) / sr
    return fix_length(trimmed, size, pp["cut_from"]).astype(np.float32), stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=PROJECT_ROOT / "config.yaml", type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pp = cfg["preprocess"]
    db_path = PROJECT_ROOT / cfg["paths"]["database"]
    dataset_dir = PROJECT_ROOT / cfg["paths"]["dataset_dir"]
    clean_dir = PROJECT_ROOT / cfg["paths"]["clean_dir"]

    with sqlite3.connect(db_path) as conn:
        clips = conn.execute(
            "SELECT clip_id, file_path FROM clips WHERE is_valid = 1 ORDER BY clip_id"
        ).fetchall()
    if not clips:
        print("No valid clips in the database. Run src/ingest.py first.", file=sys.stderr)
        return 1

    rows = []
    for i, (clip_id, rel_path) in enumerate(clips, 1):
        src = PROJECT_ROOT / rel_path
        y, stats = clean_clip(src, pp)
        out = clean_dir / src.relative_to(dataset_dir)  # same Actor_XX/ layout
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, y, pp["sample_rate"], subtype="FLOAT")
        rows.append((clip_id, out.relative_to(PROJECT_ROOT).as_posix(), *(
            round(stats[k], 4) for k in (
                "orig_duration_s", "trimmed_duration_s", "lead_silence_s", "trail_silence_s",
                "orig_peak", "orig_rms_db", "clean_rms_db", "cut_s", "pad_s"))))
        if i % 200 == 0 or i == len(clips):
            print(f"  cleaned {i}/{len(clips)}")

    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS clean_clips")
        conn.executescript(SCHEMA)
        conn.executemany(f"INSERT INTO clean_clips VALUES ({', '.join('?' * 11)})", rows)
    conn.close()

    trimmed = np.array([r[3] for r in rows])
    cut = np.array([r[9] for r in rows])
    limit = pp["clip_seconds"]
    print(f"\nCleaned {len(rows)} clips -> {clean_dir.relative_to(PROJECT_ROOT)}")
    print(f"Speech length after trimming (s): min {trimmed.min():.2f}, median "
          f"{np.median(trimmed):.2f}, 95th pct {np.percentile(trimmed, 95):.2f}, max {trimmed.max():.2f}")
    print(f"Clips longer than {limit} s (speech cut): {int((cut > 0).sum())} "
          f"({(cut > 0).mean():.1%}), mean cut {cut[cut > 0].mean() if (cut > 0).any() else 0:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
