"""Honest comparison on the latest days, which no model saw while training or choosing settings."""
import json
import math

import numpy as np
import torch

from . import paths
from .model import auroc, average_precision, caught_at, cluster_ci, rule_score
from .train import load_model, predict, prepare


def evaluate(source, log=print, figures=True):
    w, (tr, va, te), _ = prepare(source)
    y, groups = w["risk"][te], w["player"][te]
    scores = {"Rule of thumb (ACWR, monotony, wellness)": rule_score(w["x"][te]),
              "Base rate (no information)": np.full(te.sum(), w["risk"][tr].mean())}
    for kind, label in (("logistic", "Logistic regression"), ("transformer", "Time series transformer")):
        loaded = load_model(source, kind)
        if loaded:
            scores[label] = predict(loaded[0], kind, w["z"][te], torch.device("cpu"))
    report = {"source": source, "test_from": str(min(w["date"][te])), "test_to": str(max(w["date"][te])),
              "test_windows": int(te.sum()), "test_players": int(len(np.unique(groups))),
              "injury_weeks": int(y.sum()), "train_windows": int(tr.sum()), "models": []}
    for name, p in scores.items():
        row = {"model": name, "auroc": auroc(y, p), "auroc_ci": cluster_ci(y, p, groups),
               "average_precision": average_precision(y, p), "caught_top10": caught_at(y, p, 0.1),
               "brier": float(np.mean((np.clip(p, 0, 1) - y) ** 2)) if "Rule" not in name else math.nan}
        report["models"].append(row)
    report["base_rate"] = float(y.mean())
    out = paths.OUTPUTS / f"evaluation_{source}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v))
    log(f"Test block {report['test_from']} to {report['test_to']}: {report['test_windows']} player days, "
        f"{report['injury_weeks']} with an injury in the next 7 days (base rate {report['base_rate']:.1%})")
    log(f"{'model':44s} {'AUROC (95% CI)':22s} {'AP':>6s} {'caught in top 10%':>18s}")
    for r in report["models"]:
        ci = r["auroc_ci"]
        log(f"{r['model']:44s} {r['auroc']:.3f} ({ci[0]:.2f} to {ci[1]:.2f})   {r['average_precision']:.3f} "
            f"{r['caught_top10']:>17.0%}")
    if figures:
        save_figure(source, report)
    return report


def save_figure(source, report):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    rows = report["models"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    names = [r["model"] for r in rows]
    vals = [r["auroc"] for r in rows]
    lo = [r["auroc"] - r["auroc_ci"][0] for r in rows]
    hi = [r["auroc_ci"][1] - r["auroc"] for r in rows]
    ax.barh(names, vals, xerr=[lo, hi], color="#2f6f5e", height=0.55, capsize=3)
    ax.axvline(0.5, color="#888", lw=1, ls="--")
    ax.set_xlim(0.3, 1)
    ax.set_xlabel("AUROC on the latest days (0.5 = guessing)")
    ax.invert_yaxis()
    fig.tight_layout()
    path = paths.FIGURES / f"auroc_{source}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
