"""Generate tables and vector figures from the verified provisional scoring files."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "exports" / "Group4_Research_Report_20261217" / "latex"
FIGURES = OUTPUT / "figures"
SCORE_DIR = ROOT / "exports" / "Group4_Provisional_Evaluation_20261217"
METHODS = {
    "Frame baseline": "frame_baseline_provisional.json",
    "ByteTrack": "bytetrack_provisional.json",
}
SEQUENCES = (
    "MOT17-04", "MOT20-02", "MOT20-03", "MVI_40181", "MVI_40243",
    "MVI_40752", "MVI_40981", "MVI_63521", "MVI_63525",
)


def load_scores():
    reports = {}
    for method, filename in METHODS.items():
        report = json.loads((SCORE_DIR / filename).read_text(encoding="utf-8"))
        if report["evaluation_status"] != "provisional" or report["unreviewed_published_candidates"] != 998:
            raise ValueError(f"Wrong evaluation source for {method}")
        reports[method] = report
    if reports["Frame baseline"]["reference_file"] != reports["ByteTrack"]["reference_file"]:
        raise ValueError("Score reports use different references")
    return reports


def percent(value):
    return "--" if value is None else f"{100 * value:.1f}"


def score_row(*values):
    return " & ".join(str(value) for value in values) + r" \\"


def interval(values, percentage=False):
    if not values:
        return "--"
    if percentage:
        return f"[{percent(values[0])}, {percent(values[1])}]"
    return f"[{values[0]:,.1f}, {values[1]:,.1f}]"


def format_rows(rows):
    return "\n".join(rows)


def write_tables(reports):
    tables = {}
    primary = {key: report["results"]["0.5"] for key, report in reports.items()}
    pooled, uncertainty = [], []
    for category in ("person", "vehicle"):
        for method, scores in primary.items():
            s = scores["by_class"][category]
            pooled.append(score_row(category.title(), method, f'{s["tp"]:,}', f'{s["fp"]:,}',
                                    f'{s["fn"]:,}', percent(s["precision"]), percent(s["recall"]),
                                    percent(s["f1"])))
            uncertainty.append(score_row(
                category.title(), method, f'{s["exposure_minutes"]:.3f}',
                interval(s["precision_95_wilson"], percentage=True),
                interval(s["recall_95_wilson"], percentage=True),
                f'{s["false_alerts_per_hour"]:,.1f}', interval(s["false_alerts_per_hour_95_poisson"]),
                f'{s["alert_latency_s_median"]:.3f}', f'{s["alert_latency_s_p95"]:.3f}',
            ))
    tables["PooledRows"] = pooled
    tables["UncertaintyRows"] = uncertainty

    per_sequence = []
    for sid in SEQUENCES:
        a = primary["Frame baseline"]["by_sequence"][sid]
        b = primary["ByteTrack"]["by_sequence"][sid]
        sequence_label = sid.replace("_", r"\_")
        per_sequence.append(score_row(
            sequence_label, f'{a["exposure_minutes"]:.2f}',
            f'{a["tp"]}/{a["fp"]}/{a["fn"]}', percent(a["precision"]), percent(a["recall"]), percent(a["f1"]),
            f'{b["tp"]}/{b["fp"]}/{b["fn"]}', percent(b["precision"]), percent(b["recall"]), percent(b["f1"]),
        ))
    tables["SequenceRows"] = per_sequence

    sensitivity = []
    for tolerance in ("0.25", "0.5", "1.0"):
        values = [percent(report["results"][tolerance]["by_class"][category]["f1"])
                  for category in ("person", "vehicle") for report in reports.values()]
        sensitivity.append(score_row(tolerance, *values))
    tables["SensitivityRows"] = sensitivity

    header = "% Generated from verified provisional JSON score reports.\n"
    body = "\n\n".join(r"\newcommand{\%s}{%%" % name + "\n" + format_rows(rows) + "\n}"
                        for name, rows in tables.items())
    (OUTPUT / "generated_metrics.tex").write_text(header + body + "\n", encoding="ascii")


def plot_score_tradeoff(reports):
    blue = "#25658a"
    amber = "#b15e27"
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.26), sharey=True, layout="constrained")
    for ax, category in zip(axs, ("person", "vehicle")):
        x = np.arange(3)
        for index, (method, report) in enumerate(reports.items()):
            scores = report["results"]["0.5"]["by_class"][category]
            values = [100 * scores[metric] for metric in ("precision", "recall", "f1")]
            bars = ax.bar(x + (-0.19 if index == 0 else 0.19), values, width=0.35,
                          label=method, color=[blue, amber][index], zorder=3)
            ax.bar_label(bars, fmt="%.1f", fontsize=7.3, padding=2)
        ax.set_title(f"{category.title()} crossings", fontsize=10, weight="semibold", pad=6)
        ax.set_xticks(x, ["Precision", "Recall", "F1"])
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#dce3e8", linewidth=0.6, zorder=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=8)
    axs[0].set_ylabel("Provisional score (%)", fontsize=8)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=8)
    fig.savefig(FIGURES / "provisional_tradeoff.pdf", metadata={"Title": "Provisional scoring trade-off"})
    plt.close(fig)


def plot_deadband():
    fig, ax = plt.subplots(figsize=(3.43, 1.83))
    ax.set_xlim(428, 537)
    ax.set_ylim(0, 1.65)
    ax.axvspan(460, 500, color="#e5edf2", zorder=0)
    ax.axvline(480, color="#194d68", lw=1.25)
    for edge in (460, 500):
        ax.axvline(edge, color="#657787", lw=0.85, ls="--")
    ax.annotate("", xy=(529, .79), xytext=(435, .79),
                arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "#344b59"})
    for x in (447, 472, 488, 518):
        ax.scatter(x, .79, s=25, c="#b15e27" if x in (447, 518) else "#ffffff",
                   edgecolor="#88451a", zorder=3)
    ax.text(480, 1.47, "Virtual line", ha="center", fontsize=8, weight="semibold")
    ax.text(480, 1.13, "Deadband", ha="center", fontsize=8, color="#344b59")
    ax.text(443, .45, "Before", ha="center", fontsize=8)
    ax.text(480, .45, "Wait", ha="center", fontsize=8)
    ax.text(521, .45, "Confirm", ha="center", fontsize=8)
    ax.set_xticks([460, 480, 500])
    ax.tick_params(axis="x", labelsize=7, length=1)
    ax.set_yticks([])
    ax.set_xlabel("Example horizontal image coordinate (px)", fontsize=7.5, labelpad=4)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#8997a0")
    fig.subplots_adjust(left=.035, right=.975, bottom=.25, top=.94)
    fig.savefig(FIGURES / "crossing_deadband.pdf", metadata={"Title": "Illustration of the deadband"})
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    reports = load_scores()
    write_tables(reports)
    plot_score_tradeoff(reports)
    plot_deadband()
    print(f"Wrote generated_metrics.tex and two figures in {OUTPUT}")
