"""Slide figures for the physical proxy vs Random Forest comparison.

Every number is read from committed files; nothing is typed in by hand:
  results/rule_vs_rf_v1/comparison.csv            overall metrics
  results/rule_vs_rf_v1/family_metrics.json       per-family ROC-AUC
  results/rule_vs_rf_v1_disagreements/summary.json  the pre-registered example
  results/rule_proxy_v1/report.json               the fitted rule
  data/v1 (hash-checked by baseline.load_dataset)  validation outcomes for the rule curve

Run from the repository root (matplotlib is added for this command only; uv.lock is unchanged):
    uv run --locked --with matplotlib python -m models.rule_proxy.slide_figures --output figures/rule_proxy_slides

Figures carry no conclusions; only the example chart has a title, since nothing else identifies it.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from baseline import load_dataset  # noqa: E402
from .features import G_M_S2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "results" / "rule_vs_rf_v1"
MODELS = {"rule_proxy": ("Physical proxy", "#4a6fa5"), "random_forest": ("Random Forest", "#1f2f46")}
# (column, label, format, lower_is_better)
METRICS = [("log_loss", "Log loss", "{:.3f}", True), ("brier", "Brier score", "{:.3f}", True),
           ("roc_auc", "ROC-AUC", "{:.3f}", False), ("balanced_accuracy", "Balanced accuracy", "{:.1%}", False),
           ("failure_recall", "Failure recall", "{:.1%}", False)]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, output: Path, stem: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(output / f"{stem}.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def comparison_table(output: Path) -> None:
    with (EVAL / "comparison.csv").open(encoding="utf-8", newline="") as stream:
        rows = {r["model_id"]: r for r in csv.DictReader(stream)}
    ids = list(MODELS)
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ax.axis("off")
    cells, best = [], []
    for column, label, fmt, lower in METRICS:
        values = [float(rows[m][column]) for m in ids]
        cells.append([label] + [fmt.format(v) for v in values])
        best.append(1 + int(np.argmin(values) if lower else np.argmax(values)))
    table = ax.table(cellText=cells, colLabels=["Metric"] + [MODELS[m][0] for m in ids],
                     cellLoc="center", loc="center", colWidths=[0.40, 0.30, 0.30])
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1, 2.1)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#9aa7b8")
        if row == 0:
            cell.get_text().set_weight("bold")
        elif col == 0:
            cell.get_text().set_ha("left")
        elif col == best[row - 1]:
            cell.get_text().set_weight("bold")
    save(fig, output, "model_comparison_table")


def family_auc(output: Path) -> None:
    families = json.loads((EVAL / "family_metrics.json").read_text(encoding="utf-8"))
    names = sorted(families)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    height = 0.36
    for offset, model in zip((-height / 2, height / 2), MODELS):
        values = [families[n]["models"][model]["roc_auc"] for n in names]
        bars = ax.barh(y + offset, values, height=height, color=MODELS[model][1], label=MODELS[model][0])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
    ax.axvline(0.5, ls="--", lw=1, color="#888")
    ax.text(0.5, 1.01, "chance", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=9, color="#666")
    ax.set(yticks=y, yticklabels=[n.capitalize() for n in names], xlim=(0, 1.1), xlabel="Validation ROC-AUC")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False)
    save(fig, output, "roc_auc_by_family")


def pen_example(output: Path) -> None:
    example = json.loads((ROOT / "results" / "rule_vs_rf_v1_disagreements" / "summary.json")
                         .read_text(encoding="utf-8"))["example"]
    values = [100 * example["p_rule"], 100 * example["p_rf"]]
    fig, ax = plt.subplots(figsize=(8.5, 2.6))
    bars = ax.barh([MODELS[m][0] for m in MODELS], values, height=0.5, color=[c for _, c in MODELS.values()])
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=6, fontsize=13)
    ax.axvline(50, ls="--", lw=1, color="#888")
    ax.text(50, 1.01, "50% decision threshold", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=9, color="#666")
    ax.set(xlim=(0, 105), xlabel="Predicted probability of success (%)")
    outcome = "succeeded" if example["success"] else "failed"
    ax.set_title(f"Largest disagreement: {1000 * example['mass_kg']:.0f} g {example['target']} "
                 f"(actual grasp {outcome})", fontsize=13, pad=22)
    ax.invert_yaxis()
    save(fig, output, "pen_example")


def rule_curve(output: Path) -> None:
    report = json.loads((ROOT / "results" / "rule_proxy_v1" / "report.json").read_text(encoding="utf-8"))
    fitted = report["features"]["fitted"]
    w, b = fitted["raw_feature"]["coefficient"], fitted["raw_feature"]["intercept"]
    boundary = fitted["decision_boundary"]["grip_ratio"]
    rows = [r for r in load_dataset(ROOT / "data" / "v1")["rows"] if r["split"] == "validation"]
    ratio = np.array([float(r["sliding_friction"]) * float(r["closing_force_n"])
                      / (float(r["mass_kg"]) * G_M_S2) for r in rows])
    success = np.array([int(r["success"]) for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    edges = np.geomspace(ratio.min(), ratio.max() * 1.0001, 10)
    index = np.clip(np.searchsorted(edges, ratio, side="right") - 1, 0, 8)
    keep = [k for k in range(9) if (index == k).any()]  # every nonempty bin is shown
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.scatter([np.exp(np.log(ratio[index == k]).mean()) for k in keep],
               [success[index == k].mean() for k in keep],
               s=[12 + 0.5 * (index == k).sum() for k in keep], color="#4a6fa5", alpha=0.85, zorder=3,
               label="Observed success rate (dot size = trials;\nlabel = condition groups)")
    for k in keep:
        ax.annotate(f"{len(set(groups[index == k]))}", (np.exp(np.log(ratio[index == k]).mean()),
                    success[index == k].mean()), xytext=(7, 5), textcoords="offset points",
                    fontsize=9, color="#4a6fa5")
    xs = np.geomspace(ratio.min() * 0.8, ratio.max() * 1.2, 400)
    ax.plot(xs, 1 / (1 + np.exp(-(w * np.log(xs) + b))), color="#1f2f46", lw=2.2, label="Fitted rule")
    ax.plot([xs[0], boundary], [0.5, 0.5], ls=":", lw=1.2, color="#c0504d")
    ax.plot([boundary, boundary], [-0.05, 0.5], ls=":", lw=1.2, color="#c0504d")
    ax.scatter([boundary], [0.5], s=40, color="#c0504d", zorder=4)
    ax.annotate(f"Rule predicts success when\nratio \u2265 {boundary:.2f} (P \u2265 0.5)", (boundary, 0.5),
                xytext=(ratio.min(), 0.30), fontsize=10, color="#c0504d",
                arrowprops={"arrowstyle": "->", "color": "#c0504d"})
    ax.set(xscale="log", ylim=(-0.05, 1.05), xlabel="Grip-to-weight ratio  μF / (mg)",
           ylabel="Probability of success")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    save(fig, output, "rule_curve")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    for make in (comparison_table, family_auc, pen_example, rule_curve):
        make(output)
    print(f"Saved 4 figures (PNG and SVG) in {output}")


if __name__ == "__main__":
    main()