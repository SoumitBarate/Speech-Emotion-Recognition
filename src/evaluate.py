"""Step 8: evaluate and compare the Part 1 MFCC-CNN and the Part 2 wav2vec2 model.

Reads the test predictions (actors 21-24) that src/train.py saved in ser.db -> predictions.
Each model has an official run (seed in config.yaml, model name 'cnn' / 'wav2vec2') and
extra runs with other seeds ('cnn_seed1', ...). GPU training is not exactly repeatable and
the validation set is small, so one run is a rough estimate: scores are averaged over runs.

Outputs (reports/results/):
  - run_scores.csv: accuracy, macro F1, macro precision, macro recall for every run
  - model_comparison.csv: mean, standard deviation, min and max over runs, per model
  - per_class_f1.csv: F1 per emotion, mean and standard deviation over runs
  - group_f1.csv: macro F1 per gender and per test actor, mean over runs
  - agreement.csv: same seed, CNN vs wav2vec2: how often they agree, who is right, McNemar test
  - comparison.json: all of the above in one file
Figures (reports/figures/):
  - 10_compare_runs.png: test macro F1 and accuracy of every run
  - 11_compare_per_class_f1.png: F1 per emotion (mean over runs, bars from min to max)
  - 12_compare_confusion.png: confusion matrices, all runs pooled, % of each true emotion

Usage:
    python src/evaluate.py [--config config.yaml]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DISPLAY = {"cnn": "MFCC-CNN (Part 1)", "wav2vec2": "wav2vec2 (Part 2)"}
COLORS = {"cnn": "#257de0", "wav2vec2": "#f47230"}  # validated categorical slots 1 and 2
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def style_axes(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def load_runs(cfg: dict) -> dict[str, dict[int, pd.DataFrame]]:
    """Return {model: {seed: predictions joined with clip metadata}} for every expected run."""
    ec = cfg["evaluate"]
    seeds = [cfg["seed"]] + list(ec["extra_seeds"])
    with sqlite3.connect(PROJECT_ROOT / cfg["paths"]["database"]) as conn:
        preds = pd.read_sql_query(
            """SELECT p.*, c.actor, c.gender FROM predictions p JOIN clips c USING (clip_id)
               WHERE p.split = 'test'""", conn)
    conn.close()

    runs, missing = {}, []
    for m in ec["models"]:
        runs[m] = {}
        for s in seeds:
            name = m if s == cfg["seed"] else f"{m}_seed{s}"
            df = preds[preds["model"] == name].sort_values("clip_id").reset_index(drop=True)
            if df.empty:
                missing.append(f"python src/train.py --model {m}" + ("" if s == cfg["seed"] else f" --seed {s}"))
            else:
                runs[m][s] = df
    if missing:
        raise SystemExit("Missing runs in ser.db -> predictions. Run first:\n  " + "\n  ".join(missing))

    ids = {tuple(df["clip_id"]) for r in runs.values() for df in r.values()}
    if len(ids) != 1:
        raise SystemExit("The runs were not scored on the same test clips.")
    return runs


def scores(df: pd.DataFrame) -> dict:
    y, p = df["label"], df["pred"]
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "macro_precision": precision_score(y, p, average="macro", zero_division=0),
            "macro_recall": recall_score(y, p, average="macro", zero_division=0)}


def plot_runs(run_scores: pd.DataFrame, models: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    for ax, metric, label in zip(axes, ("macro_f1", "accuracy"), ("test macro F1", "test accuracy")):
        for i, m in enumerate(models):
            v = run_scores.loc[run_scores["model"] == m, metric].to_numpy()
            ax.scatter(v, np.full(len(v), i), s=70, color=COLORS[m], edgecolor="white", linewidth=2, zorder=3)
            ax.plot([v.mean()] * 2, [i - 0.25, i + 0.25], color=INK, linewidth=2, zorder=4)
            ax.annotate(f"mean {v.mean():.3f}", (v.mean(), i + 0.28), ha="center", va="bottom",
                        color=INK, fontsize=9)
        ax.set(xlabel=label, xlim=(0.45, 0.85), ylim=(-0.6, len(models) - 0.3))
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        style_axes(ax)
    axes[0].set_yticks(range(len(models)), [DISPLAY[m] for m in models])
    fig.suptitle("Every training run on the test actors 21-24 (dot = one seed, bar = mean)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_per_class(pc: pd.DataFrame, models: list[str], names: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x, w = np.arange(len(names)), 0.38
    for j, m in enumerate(models):
        sub = pc[pc["model"] == m].set_index("emotion").loc[names]
        pos = x + (j - 0.5) * w
        ax.bar(pos, sub["f1_mean"], width=w - 0.03, color=COLORS[m], label=DISPLAY[m], zorder=2)
        ax.errorbar(pos, sub["f1_mean"], yerr=[sub["f1_mean"] - sub["f1_min"], sub["f1_max"] - sub["f1_mean"]],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    ax.set_xticks(x, names)
    ax.set(ylabel="F1 (mean of runs)", ylim=(0, 1))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, labelcolor=INK_2, loc="upper left", ncol=2)
    style_axes(ax)
    ax.set_title("F1 per emotion on the test actors (black line: lowest to highest run)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_confusions(cms: dict[str, np.ndarray], n_runs: dict[str, int], models: list[str],
                    names: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, len(models), figsize=(14, 6))
    for ax, m in zip(axes, models):
        cm = cms[m]
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
        for i in range(len(names)):
            for k in range(len(names)):
                if pct[i, k] >= 0.5:
                    ax.text(k, i, f"{pct[i, k]:.0f}", ha="center", va="center", fontsize=9,
                            color="white" if pct[i, k] >= 50 else INK)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel="predicted", ylabel="true emotion")
        ax.set_title(f"{DISPLAY[m]}, {n_runs[m]} runs pooled")
        style_axes(ax)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Confusion matrices: % of each true emotion (rows add up to 100)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=PROJECT_ROOT / "config.yaml", type=Path)
    cfg = load_config(parser.parse_args().config)
    ec = cfg["evaluate"]
    models = list(ec["models"])
    names = [cfg["labels"]["emotions"][k] for k in sorted(cfg["labels"]["emotions"])]
    res_dir = PROJECT_ROOT / ec["results_dir"]
    fig_dir = PROJECT_ROOT / cfg["paths"]["figures_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(cfg)
    n_clips = len(next(iter(runs[models[0]].values())))
    print(f"Test clips: {n_clips} (actors 21-24). Runs: "
          + ", ".join(f"{m} seeds {sorted(runs[m])}" for m in models))

    # 1. Overall scores per run, then mean / spread per model.
    run_scores = pd.DataFrame([{"model": m, "seed": s, "official": s == cfg["seed"], **scores(df)}
                               for m in models for s, df in runs[m].items()])
    metrics = ["accuracy", "macro_f1", "macro_precision", "macro_recall"]
    summary = run_scores.groupby("model", sort=False)[metrics].agg(["mean", "std", "min", "max"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.insert(0, "runs", run_scores.groupby("model", sort=False).size())
    summary = summary.reset_index()

    # 2. F1 per emotion, and pooled confusion matrices.
    pc_rows, cms = [], {}
    for m in models:
        f1s = np.array([f1_score(df["label"], df["pred"], labels=range(len(names)), average=None, zero_division=0)
                        for df in runs[m].values()])
        for k, n in enumerate(names):
            pc_rows.append({"model": m, "emotion": n, "f1_mean": f1s[:, k].mean(), "f1_std": f1s[:, k].std(ddof=1),
                            "f1_min": f1s[:, k].min(), "f1_max": f1s[:, k].max()})
        cms[m] = sum(confusion_matrix(df["label"], df["pred"], labels=range(len(names)))
                     for df in runs[m].values())
    per_class = pd.DataFrame(pc_rows)

    # 3. Macro F1 per gender and per test actor (mean over runs).
    g_rows = []
    for m in models:
        for col in ("gender", "actor"):
            for val in sorted(runs[m][cfg["seed"]][col].unique()):
                v = [f1_score(df.loc[df[col] == val, "label"], df.loc[df[col] == val, "pred"], average="macro")
                     for df in runs[m].values()]
                g_rows.append({"model": m, "group": col, "value": str(val), "clips": int((runs[m][cfg["seed"]][col] == val).sum()),
                               "macro_f1_mean": np.mean(v), "macro_f1_std": np.std(v, ddof=1)})
    groups = pd.DataFrame(g_rows)

    # 4. Same seed, CNN vs wav2vec2: agreement and McNemar's exact test on the clips only one gets right.
    a_rows = []
    a, b = models[0], models[1]
    for s in sorted(set(runs[a]) & set(runs[b])):
        ra, rb = runs[a][s], runs[b][s]
        ok_a, ok_b = ra["pred"] == ra["label"], rb["pred"] == rb["label"]
        only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
        a_rows.append({"seed": s, "same_prediction": float((ra["pred"] == rb["pred"]).mean()),
                       "both_right": int((ok_a & ok_b).sum()), f"only_{a}_right": only_a,
                       f"only_{b}_right": only_b, "both_wrong": int((~ok_a & ~ok_b).sum()),
                       "mcnemar_p": binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0})
    agreement = pd.DataFrame(a_rows)

    run_scores.to_csv(res_dir / "run_scores.csv", index=False)
    summary.to_csv(res_dir / "model_comparison.csv", index=False)
    per_class.to_csv(res_dir / "per_class_f1.csv", index=False)
    groups.to_csv(res_dir / "group_f1.csv", index=False)
    agreement.to_csv(res_dir / "agreement.csv", index=False)
    with open(res_dir / "comparison.json", "w", encoding="utf-8") as f:
        json.dump({"test_clips": n_clips, "seeds": [cfg["seed"]] + list(ec["extra_seeds"]), "labels": names,
                   "run_scores": run_scores.to_dict("records"), "summary": summary.to_dict("records"),
                   "per_class_f1": per_class.to_dict("records"), "groups": groups.to_dict("records"),
                   "agreement": agreement.to_dict("records"),
                   "pooled_confusion": {m: cms[m].tolist() for m in models}}, f, indent=2, default=float)

    plot_runs(run_scores, models, fig_dir / "10_compare_runs.png")
    plot_per_class(per_class, models, names, fig_dir / "11_compare_per_class_f1.png")
    plot_confusions(cms, {m: len(runs[m]) for m in models}, models, names, fig_dir / "12_compare_confusion.png")

    # Console report.
    print("\nEvery run (test):")
    for r in run_scores.itertuples():
        print(f"  {r.model:<9} seed {r.seed:>2}{' (official)' if r.official else '           '}  "
              f"accuracy {r.accuracy:.3f}  macro F1 {r.macro_f1:.3f}")
    print("\nMean ± standard deviation over runs:")
    for r in summary.itertuples():
        print(f"  {r.model:<9} accuracy {r.accuracy_mean:.3f} ± {r.accuracy_std:.3f}   "
              f"macro F1 {r.macro_f1_mean:.3f} ± {r.macro_f1_std:.3f}  (range {r.macro_f1_min:.3f}-{r.macro_f1_max:.3f})")
    print("\nF1 per emotion (mean over runs):")
    wide = per_class.pivot(index="emotion", columns="model", values="f1_mean").loc[names]
    print("  " + wide.round(3).to_string().replace("\n", "\n  "))
    print("\nMacro F1 per group (mean over runs):")
    gw = groups.pivot_table(index=["group", "value"], columns="model", values="macro_f1_mean")
    print("  " + gw.round(3).to_string().replace("\n", "\n  "))
    print(f"\n{a} vs {b}, same seed:")
    print("  " + agreement.round(4).to_string(index=False).replace("\n", "\n  "))
    print(f"\nSaved: {ec['results_dir']}/ (run_scores, model_comparison, per_class_f1, group_f1, agreement .csv; "
          f"comparison.json); figures 10, 11, 12")
    return 0


if __name__ == "__main__":
    sys.exit(main())
