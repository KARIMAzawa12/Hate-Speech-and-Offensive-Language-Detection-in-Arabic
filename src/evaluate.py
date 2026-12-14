"""
Full evaluation of the classical models + summary of every saved run (including the
transformer runs coming from notebooks/02_colab_pipeline.ipynb).

Run from the project root:   python src/evaluate.py

Outputs (all in results/):
  preds_<model>_<task>_s<seed>.csv   one file per run: id, y_true, y_pred (dev order)
  results_by_run.csv                 one line per run (read by the demo app)
  results_summary.csv                mean and std over seeds
  group_word_test.csv                false alarms on tweets containing «البنات»
  errors_<task>_<model>.csv          false positives / false negatives of the best model
  fine_grained_hate.csv              hate-type classification (HS1..HS6), OSACT 2022 subtask C
  figures/cm_<model>_<task>.png      confusion matrices
It also saves the app's models in models/ (joblib), so the app starts instantly.
"""
import glob
import os
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results"
FIG = OUT / "figures"
MODELS = ROOT / "models"
for d in (OUT, FIG, MODELS):
    d.mkdir(parents=True, exist_ok=True)

TASKS = ["off", "hs"]
NAMES = {"off": "offensive", "hs": "hate speech"}

train = pd.read_csv(DATA / "train_clean.csv")
dev = pd.read_csv(DATA / "dev_clean.csv")
for df in (train, dev):
    df["clean"] = df["clean"].fillna("").astype(str)


def tfidf():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)


CLASSICAL = {
    # name in file names must match [a-z0-9]+
    "svm": lambda: make_pipeline(tfidf(), LinearSVC(class_weight="balanced")),
    "logreg": lambda: make_pipeline(tfidf(), LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)),
}


def score(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(macro_f1=f1_score(y, pred, average="macro"), pos_precision=p[0], pos_recall=r[0],
                pos_f1=f[0], accuracy=(y == pred).mean(), TN=tn, FP=fp, FN=fn, TP=tp)


def pred_path(model, task, seed):
    return OUT / f"preds_{model}_{task}_s{seed}.csv"


# ---------------------------------------------------------------- 1. classical models
fitted = {}
for name, make in CLASSICAL.items():
    for task in TASKS:
        m = make().fit(train["clean"], train[task])
        fitted[(name, task)] = m
        pred = m.predict(dev["clean"])
        pd.DataFrame({"id": dev["id"], "y_true": dev[task], "y_pred": pred}).to_csv(pred_path(name, task, 0), index=False)
        s = score(dev[task], pred)
        print(f"{name:7s} | {task} | macro-F1 {s['macro_f1']:.4f} | F1(+) {s['pos_f1']:.4f}")

# The demo app uses logistic regression (it gives probabilities). Save it.
for task in TASKS:
    joblib.dump(fitted[("logreg", task)], MODELS / f"logreg_{task}.joblib")

# ---------------------------------------------------------------- 2. older AraBERT predictions
# results/dev_preds_arabert*.csv come from a first Colab run (seed not recorded -> s0).
legacy = {"off": ("dev_preds_arabert.csv", "pred_arabert_off"), "hs": ("dev_preds_arabert_hs.csv", "pred_arabert_hs")}
for task, (fname, col) in legacy.items():
    src = OUT / fname
    if src.exists() and not glob.glob(str(OUT / f"preds_arabert_{task}_s*.csv")):
        p = pd.read_csv(src)
        assert (p["id"].values == dev["id"].values).all()
        pd.DataFrame({"id": p["id"], "y_true": p[task], "y_pred": p[col]}).to_csv(pred_path("arabert", task, 0), index=False)

# ---------------------------------------------------------------- 3. summary of all runs
rows = []
for f in sorted(glob.glob(str(OUT / "preds_*.csv"))):
    m = re.match(r"preds_([a-z0-9]+)_(off|hs)_s(\d+)\.csv", os.path.basename(f))
    if not m:
        continue
    name, task, seed = m.group(1), m.group(2), int(m.group(3))
    p = pd.read_csv(f)
    assert len(p) == len(dev) and (p["y_true"].values == dev[task].values).all(), f"{f}: does not match dev"
    rows.append(dict(model=name, task=task, seed=seed, **score(p["y_true"], p["y_pred"])))
by_run = pd.DataFrame(rows)
by_run.to_csv(OUT / "results_by_run.csv", index=False)

metrics = ["macro_f1", "pos_precision", "pos_recall", "pos_f1"]
summ = by_run.groupby(["task", "model"])[metrics].agg(["mean", "std"]).round(4)
summ["runs"] = by_run.groupby(["task", "model"]).size()
summ.to_csv(OUT / "results_summary.csv")
print("\n", summ, "\n")

# ---------------------------------------------------------------- 4. confusion matrices
for (name, task), g in by_run.groupby(["model", "task"]):
    seed = g.sort_values("macro_f1", ascending=False)["seed"].iloc[0]
    p = pd.read_csv(pred_path(name, task, seed))
    cm = confusion_matrix(p["y_true"], p["y_pred"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["not", NAMES[task]])
    ax.set_yticks([0, 1], ["not", NAMES[task]])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (human label)")
    ax.set_title(f"{name} - {NAMES[task]}")
    fig.tight_layout()
    fig.savefig(FIG / f"cm_{name}_{task}.png", dpi=150)
    plt.close(fig)

# ---------------------------------------------------------------- 5. error analysis (best model)
for task in TASKS:
    best = by_run[by_run.task == task].sort_values("macro_f1", ascending=False).iloc[0]
    p = pd.read_csv(pred_path(best.model, task, best.seed))
    d = dev[["id", "clean", "offensive", "hate"]].copy()
    d["y_true"], d["y_pred"] = p["y_true"].values, p["y_pred"].values
    err = d[d.y_true != d.y_pred].copy()
    err["error"] = np.where(err.y_pred == 1, "false_positive", "false_negative")
    err.to_csv(OUT / f"errors_{task}_{best.model}.csv", index=False)
    print(f"errors {task} ({best.model}): {(err.error == 'false_positive').sum()} FP, "
          f"{(err.error == 'false_negative').sum()} FN")

# ---------------------------------------------------------------- 6. group-word bias test
WORD = "البنات"
has = dev["clean"].str.contains(WORD, regex=False).values
neg, pos = dev["hs"].values == 0, dev["hs"].values == 1
out = []
for f in sorted(glob.glob(str(OUT / "preds_*_hs_s*.csv"))):
    name = re.match(r"preds_([a-z0-9]+)_hs_s(\d+)\.csv", os.path.basename(f)).group(1)
    pr = pd.read_csv(f)["y_pred"].values
    out.append(dict(model=name,
                    FA_rate_with_word=(pr[has & neg] == 1).mean(),
                    FA_rate_without_word=(pr[~has & neg] == 1).mean(),
                    hate_found_with_word=(pr[has & pos] == 1).mean(),
                    hate_found_without_word=(pr[~has & pos] == 1).mean()))
gw = pd.DataFrame(out).groupby("model").mean().round(3)
gw["n_nonhate_with_word"] = int((has & neg).sum())
gw["n_hate_with_word"] = int((has & pos).sum())
gw.to_csv(OUT / "group_word_test.csv")
print("\ngroup-word test («البنات»)\n", gw, "\n")

# ---------------------------------------------------------------- 7. fine-grained hate type (subtask C)
# Labels: NOT_HS, HS1 race, HS2 religion, HS3 ideology, HS4 disability, HS5 social class, HS6 gender
fg = []
for name, make in CLASSICAL.items():
    m = make().fit(train["clean"], train["hate"])
    pred = m.predict(dev["clean"])
    rep = classification_report(dev["hate"], pred, output_dict=True, zero_division=0)
    for label, v in rep.items():
        if isinstance(v, dict):
            fg.append(dict(model=name, label=label, precision=v["precision"], recall=v["recall"],
                           f1=v["f1-score"], support=v["support"]))
    print(f"fine-grained {name}: macro-F1 {f1_score(dev['hate'], pred, average='macro'):.4f}")
pd.DataFrame(fg).round(3).to_csv(OUT / "fine_grained_hate.csv", index=False)

# ---------------------------------------------------------------- 8. model comparison chart
# One panel per task; bars = models, grouped by metric; mean over runs, error bar = std when > 1 run.
MODEL_ORDER = [("svm", "TF-IDF + SVM", "#257de0"), ("logreg", "TF-IDF + reg. logistique", "#f47230"),
               ("arabert", "AraBERT", "#00b894")]
METRICS = [("macro_f1", "macro-F1"), ("pos_precision", "Précision (+)"), ("pos_recall", "Rappel (+)"),
           ("pos_f1", "F1 (+)")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (task, title) in zip(axes, [("off", "Offensant"), ("hs", "Discours de haine")]):
    w = 0.26
    for k, (m, label, color) in enumerate(MODEL_ORDER):
        g = by_run[(by_run.task == task) & (by_run.model == m)]
        if g.empty:
            continue
        means = [g[c].mean() for c, _ in METRICS]
        stds = [g[c].std() if len(g) > 1 else 0 for c, _ in METRICS]
        xs = np.arange(len(METRICS)) + (k - 1) * w
        ax.bar(xs, means, w - 0.02, color=color, label=label + (f" ({len(g)} exécutions)" if len(g) > 1 else ""),
               yerr=[s if s else None for s in stds] if any(stds) else None, capsize=2, ecolor="#555")
        for x, v, sd in zip(xs, means, stds):
            ax.text(x, v + (sd or 0) + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="#222")
    ax.set_xticks(np.arange(len(METRICS)), [n for _, n in METRICS])
    ax.set_title(title, fontsize=11)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("score sur le jeu de validation")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(FIG / "comparison_models.png", dpi=150)
plt.close(fig)
print("saved", FIG / "comparison_models.png")
