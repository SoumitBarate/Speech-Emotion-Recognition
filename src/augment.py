"""Step 4: make extra training clips by augmentation (training split only).

For every cleaned clip in the train split, make one new clip of each type:
  - noise : add white noise at a random SNR (15-30 dB, relative to the speech)
  - pitch : shift the pitch up or down by 0.5-2 semitones (speed kept)
  - speed : play 3-10 % faster or slower, rate 0.90-1.10 (pitch kept)

Each new clip is then made 3.0 s long again (speed changes the length) and
peak-normalised like the clean clips. Validation and test clips are never
augmented: the script reads the `splits` table and refuses anything else.

Outputs:
  - WAV files in processed/augmented/Actor_XX/<name>_<type>.wav
  - `augmented_clips` table in ser.db (joins to `clips` on clip_id)

Usage:
    python src/augment.py [--config config.yaml]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import yaml

from preprocess import fix_length

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUG_TYPES = ("noise", "pitch", "speed")

SCHEMA = """
CREATE TABLE augmented_clips (
    aug_id   INTEGER PRIMARY KEY,
    clip_id  INTEGER NOT NULL REFERENCES clips(clip_id),  -- the clean clip it was made from
    aug_type TEXT    NOT NULL CHECK (aug_type IN ('noise', 'pitch', 'speed')),
    param    REAL    NOT NULL,  -- noise: SNR in dB; pitch: semitones; speed: rate
    aug_path TEXT    NOT NULL,  -- relative to the project root
    UNIQUE (clip_id, aug_type)
);
CREATE INDEX idx_aug_clip ON augmented_clips(clip_id);
"""


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def signed_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    """A value whose size is in [low, high], with a random sign."""
    return float(rng.uniform(low, high) * rng.choice([-1.0, 1.0]))


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    speech = y[np.abs(y) > 1e-4]  # ignore the zero padding at the end
    speech_rms = float(np.sqrt(np.mean(np.square(speech)))) if speech.size else 0.0
    noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    return y + rng.normal(0.0, noise_rms, size=y.shape).astype(np.float32)


def augment(y: np.ndarray, aug_type: str, sr: int, cfg: dict,
            rng: np.random.Generator) -> tuple[np.ndarray, float]:
    if aug_type == "noise":
        param = float(rng.uniform(*cfg["noise_snr_db"]))
        out = add_noise(y, param, rng)
    elif aug_type == "pitch":
        param = signed_uniform(rng, *cfg["pitch_semitones"])
        out = librosa.effects.pitch_shift(y, sr=sr, n_steps=param)
    elif aug_type == "speed":
        param = 1.0 + signed_uniform(rng, *cfg["speed_change"])
        out = librosa.effects.time_stretch(y, rate=param)
    else:
        raise ValueError(f"unknown augmentation type: {aug_type}")
    return out, param


def finish(y: np.ndarray, pp: dict) -> np.ndarray:
    """Same fixed length and peak level as the clean clips."""
    y = fix_length(y, int(round(pp["clip_seconds"] * pp["sample_rate"])), pp["cut_from"])
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y * (pp["target_peak"] / peak)
    return y.astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=PROJECT_ROOT / "config.yaml", type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pp, aug_cfg = cfg["preprocess"], cfg["augment"]
    sr = pp["sample_rate"]
    db_path = PROJECT_ROOT / cfg["paths"]["database"]
    clean_dir = PROJECT_ROOT / cfg["paths"]["clean_dir"]
    aug_dir = PROJECT_ROOT / cfg["paths"]["augmented_dir"]

    with sqlite3.connect(db_path) as conn:
        clips = conn.execute(
            """SELECT cc.clip_id, cc.clean_path, s.split
               FROM clean_clips cc JOIN splits s USING (clip_id)
               WHERE s.split = 'train'
               ORDER BY cc.clip_id"""
        ).fetchall()
    conn.close()
    if not clips:
        print("No training clips found. Run src/preprocess.py and src/split.py first.",
              file=sys.stderr)
        return 1
    assert all(split == "train" for _, _, split in clips), "only training clips may be augmented"

    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for i, (clip_id, clean_rel, _) in enumerate(clips, 1):
        src = PROJECT_ROOT / clean_rel
        y, file_sr = sf.read(src, dtype="float32")
        if file_sr != sr:
            raise ValueError(f"{clean_rel} is {file_sr} Hz, expected {sr} Hz")
        for aug_type in AUG_TYPES:
            out_y, param = augment(y, aug_type, sr, aug_cfg, rng)
            out = aug_dir / src.relative_to(clean_dir).with_name(f"{src.stem}_{aug_type}.wav")
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, finish(out_y, pp), sr, subtype="FLOAT")
            rows.append((clip_id, aug_type, round(param, 4),
                         out.relative_to(PROJECT_ROOT).as_posix()))
        if i % 200 == 0 or i == len(clips):
            print(f"  augmented {i}/{len(clips)}")

    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS augmented_clips")
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT INTO augmented_clips (clip_id, aug_type, param, aug_path) VALUES (?, ?, ?, ?)",
            rows)
    conn.close()

    print(f"\nMade {len(rows)} augmented clips from {len(clips)} training clips "
          f"-> {aug_dir.relative_to(PROJECT_ROOT)}")
    for aug_type, unit in zip(AUG_TYPES, ("SNR dB", "semitones", "rate")):
        p = np.array([r[2] for r in rows if r[1] == aug_type])
        print(f"  {aug_type:<5} {len(p)} clips, {unit} {p.min():.2f} to {p.max():.2f} "
              f"(mean {p.mean():.2f})")
    print(f"Training set size for Step 5: {len(clips)} clean + {len(rows)} augmented = "
          f"{len(clips) + len(rows)} clips")
    return 0


if __name__ == "__main__":
    sys.exit(main())
