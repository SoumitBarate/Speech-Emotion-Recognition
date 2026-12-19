"""Step 3: split the cleaned clips into train / validation / test by actor.

Splitting by actor (not by clip) means the model is tested only on voices it has
never heard, so the score is honest. The actor lists live in config.yaml.

Checks before saving:
  - every actor 1-24 is in exactly one split
  - every cleaned clip gets a split
  - each split has the same number of male and female clips

Outputs:
  - `splits` table in ser.db (joins to `clips` and `clean_clips` on clip_id)
  - a `split` column in clean_data/metadata.csv, so the shared copy carries it too

Usage:
    python src/split.py [--config config.yaml]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("train", "val", "test")

SCHEMA = """
CREATE TABLE splits (
    clip_id INTEGER PRIMARY KEY REFERENCES clips(clip_id),
    actor   INTEGER NOT NULL,
    split   TEXT    NOT NULL CHECK (split IN ('train', 'val', 'test'))
);
CREATE INDEX idx_splits_split ON splits(split);
"""


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def actor_to_split(split_cfg: dict, actors: set[int]) -> dict[int, str]:
    """Map each actor to its split. Raises ValueError if any actor is missing or repeated."""
    mapping: dict[int, str] = {}
    for name in SPLITS:
        for actor in split_cfg[name]:
            if actor in mapping:
                raise ValueError(f"actor {actor} is in both {mapping[actor]} and {name}")
            mapping[actor] = name
    missing = actors - mapping.keys()
    if missing:
        raise ValueError(f"actors not assigned to any split: {sorted(missing)}")
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=PROJECT_ROOT / "config.yaml", type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    db_path = PROJECT_ROOT / cfg["paths"]["database"]

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            """SELECT c.clip_id, c.actor, c.gender, c.emotion, c.file_name
               FROM clips c JOIN clean_clips cc USING (clip_id)
               ORDER BY c.clip_id""",
            conn,
        )
    conn.close()
    if df.empty:
        print("No cleaned clips in the database. Run src/preprocess.py first.", file=sys.stderr)
        return 1

    try:
        mapping = actor_to_split(cfg["split"], set(df["actor"]))
    except ValueError as e:
        print(f"Bad split in config.yaml: {e}", file=sys.stderr)
        return 1
    df["split"] = df["actor"].map(mapping)

    gender = pd.crosstab(df["split"], df["gender"]).reindex(SPLITS)
    unbalanced = gender[gender["male"] != gender["female"]]
    if not unbalanced.empty:
        print(f"Splits are not gender balanced:\n{unbalanced}", file=sys.stderr)
        return 1

    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS splits")
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO splits VALUES (?, ?, ?)",
                         df[["clip_id", "actor", "split"]].itertuples(index=False))
    conn.close()

    meta_path = PROJECT_ROOT / "clean_data" / "metadata.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
        meta["split"] = meta["file_name"].map(df.set_index("file_name")["split"])
        if meta["split"].isna().any():
            print(f"Warning: {int(meta['split'].isna().sum())} rows in metadata.csv have no split",
                  file=sys.stderr)
        meta.to_csv(meta_path, index=False)

    print("Clips per split:")
    for name in SPLITS:
        part = df[df["split"] == name]
        actors = sorted(part["actor"].unique())
        print(f"  {name:<5} {len(part):>5} clips, actors {actors[0]:02d}-{actors[-1]:02d} "
              f"({len(actors)}), male {gender.loc[name, 'male']}, female {gender.loc[name, 'female']}")
    print("\nClips per emotion and split:")
    print(pd.crosstab(df["emotion"], df["split"])[list(SPLITS)].to_string())
    print(f"\nSaved {len(df)} rows to {db_path.relative_to(PROJECT_ROOT)} (table: splits)")
    if meta_path.exists():
        print(f"Added split column to {meta_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
