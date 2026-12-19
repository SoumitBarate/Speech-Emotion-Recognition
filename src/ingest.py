"""Step 1: read the RAVDESS dataset and save the clip list in SQLite.

For every .wav file in the dataset folder:
  - parse the labels from the file name (emotion, intensity, actor, ...)
  - validate the audio (readable, expected sample rate, non-zero length)
  - store one row in the `clips` table of the database

Invalid files are kept in the table with is_valid = 0 and the reason,
so nothing disappears silently.

Usage:
    python src/ingest.py [--config config.yaml]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCHEMA = """
CREATE TABLE clips (
    clip_id         INTEGER PRIMARY KEY,
    file_path       TEXT    NOT NULL UNIQUE,  -- relative to the project root
    file_name       TEXT    NOT NULL,
    modality        INTEGER,
    vocal_channel   INTEGER,
    emotion_code    INTEGER,
    emotion         TEXT,
    intensity_code  INTEGER,
    intensity       TEXT,
    statement_code  INTEGER,
    statement       TEXT,
    repetition      INTEGER,
    actor           INTEGER,
    gender          TEXT,                     -- odd actor = male, even = female
    sample_rate     INTEGER,
    channels        INTEGER,
    num_samples     INTEGER,
    duration_s      REAL,
    audio_subtype   TEXT,
    is_valid        INTEGER NOT NULL,         -- 1 = usable, 0 = rejected
    error           TEXT                      -- why the clip was rejected
);
CREATE INDEX idx_clips_actor   ON clips(actor);
CREATE INDEX idx_clips_emotion ON clips(emotion);
"""


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_file_name(name: str, labels: dict) -> dict:
    """Parse 'MM-VV-EE-II-SS-RR-AA.wav' into label fields. Raises ValueError if malformed."""
    parts = Path(name).stem.split("-")
    if len(parts) != 7 or not all(p.isdigit() for p in parts):
        raise ValueError(f"file name is not in RAVDESS format: {name}")
    modality, vocal, emo, inten, stmt, rep, actor = (int(p) for p in parts)

    if emo not in labels["emotions"]:
        raise ValueError(f"unknown emotion code {emo:02d}")
    if inten not in labels["intensities"]:
        raise ValueError(f"unknown intensity code {inten:02d}")
    if stmt not in labels["statements"]:
        raise ValueError(f"unknown statement code {stmt:02d}")
    if emo == 1 and inten == 2:
        raise ValueError("neutral clips cannot have strong intensity")

    return {
        "modality": modality,
        "vocal_channel": vocal,
        "emotion_code": emo,
        "emotion": labels["emotions"][emo],
        "intensity_code": inten,
        "intensity": labels["intensities"][inten],
        "statement_code": stmt,
        "statement": labels["statements"][stmt],
        "repetition": rep,
        "actor": actor,
        "gender": "male" if actor % 2 == 1 else "female",
    }


def inspect_audio(path: Path) -> dict:
    """Read the audio header. Raises on unreadable files."""
    info = sf.info(str(path))
    return {
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "num_samples": info.frames,
        "duration_s": round(info.duration, 4),
        "audio_subtype": info.subtype,
    }


def build_row(path: Path, cfg: dict) -> dict:
    ing = cfg["ingest"]
    row: dict = {
        "file_path": path.relative_to(PROJECT_ROOT).as_posix(),
        "file_name": path.name,
    }
    errors: list[str] = []

    try:
        row.update(parse_file_name(path.name, cfg["labels"]))
    except ValueError as e:
        errors.append(str(e))
    else:
        if row["modality"] != ing["expected_modality"]:
            errors.append(f"modality {row['modality']:02d} is not audio-only")
        if row["vocal_channel"] != ing["expected_vocal_channel"]:
            errors.append(f"vocal channel {row['vocal_channel']:02d} is not speech")
        folder = path.parent.name  # e.g. Actor_14
        if folder != f"Actor_{row['actor']:02d}":
            errors.append(f"actor {row['actor']:02d} in name does not match folder {folder}")

    try:
        row.update(inspect_audio(path))
    except Exception as e:  # soundfile raises several error types
        errors.append(f"unreadable audio: {e}")
    else:
        if row["num_samples"] == 0:
            errors.append("audio has zero length")
        if row["sample_rate"] != ing["expected_sample_rate"]:
            errors.append(
                f"sample rate {row['sample_rate']} != expected {ing['expected_sample_rate']}"
            )

    row["is_valid"] = 0 if errors else 1
    row["error"] = "; ".join(errors) or None
    return row


def write_database(rows: list[dict], db_path: Path) -> None:
    columns = [
        "file_path", "file_name", "modality", "vocal_channel", "emotion_code", "emotion",
        "intensity_code", "intensity", "statement_code", "statement", "repetition", "actor",
        "gender", "sample_rate", "channels", "num_samples", "duration_s", "audio_subtype",
        "is_valid", "error",
    ]
    placeholders = ", ".join("?" for _ in columns)
    with sqlite3.connect(db_path) as conn:
        # Rebuild the table each run so the script is safe to re-run.
        conn.execute("DROP TABLE IF EXISTS clips")
        conn.executescript(SCHEMA)
        conn.executemany(
            f"INSERT INTO clips ({', '.join(columns)}) VALUES ({placeholders})",
            [tuple(r.get(c) for c in columns) for r in rows],
        )
    conn.close()


def print_summary(rows: list[dict]) -> None:
    valid = [r for r in rows if r["is_valid"]]
    invalid = [r for r in rows if not r["is_valid"]]
    print(f"\nFiles found : {len(rows)}")
    print(f"Valid       : {len(valid)}")
    print(f"Invalid     : {len(invalid)}")
    for r in invalid:
        print(f"  - {r['file_path']}: {r['error']}")

    if not valid:
        return
    print("\nClips per emotion:")
    for emo, n in sorted(Counter(r["emotion"] for r in valid).items(), key=lambda x: -x[1]):
        print(f"  {emo:<10} {n}")
    actors = Counter(r["actor"] for r in valid)
    genders = Counter(r["gender"] for r in valid)
    print(f"\nActors      : {len(actors)} ({genders['male']} male clips, {genders['female']} female clips)")
    durations = [r["duration_s"] for r in valid]
    print(f"Duration (s): min {min(durations):.2f}, mean {sum(durations) / len(durations):.2f}, "
          f"max {max(durations):.2f}")
    rates = Counter(r["sample_rate"] for r in valid)
    channels = Counter(r["channels"] for r in valid)
    print(f"Sample rates: {dict(rates)}   Channels: {dict(channels)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=PROJECT_ROOT / "config.yaml", type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_dir = PROJECT_ROOT / cfg["paths"]["dataset_dir"]
    db_path = PROJECT_ROOT / cfg["paths"]["database"]

    files = sorted(dataset_dir.rglob("*.wav"))
    if not files:
        print(f"No .wav files found in {dataset_dir}", file=sys.stderr)
        return 1

    rows = [build_row(p, cfg) for p in files]
    write_database(rows, db_path)
    print_summary(rows)
    print(f"\nSaved {len(rows)} rows to {db_path.relative_to(PROJECT_ROOT)} (table: clips)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
