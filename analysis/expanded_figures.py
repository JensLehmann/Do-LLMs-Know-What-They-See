"""Render completed expanded-study estimates without recomputing statistics."""
import argparse
import json
from pathlib import Path

import numpy as np

from exposurelab.io import atomic_json, file_digest


RELATIONS = (
    ("birthplace", "Birthplace"), ("education", "Education"), ("award", "Award"),
    ("founder", "Founder"), ("headquarters", "Headquarters"), ("author", "Author"),
    ("director", "Director"), ("publisher", "Publisher"),
    ("located_in_country", "Located in country"), ("river_mouth", "River mouth"),
    ("manufacturer", "Manufacturer"), ("parent_organization", "Parent organization"),
    ("parent_taxon", "Parent taxon"), ("chemical_class", "Chemical class"),
    ("orbital_parent", "Orbital parent"), ("material", "Material"),
)
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#777777"


def interval(item):
    """An unavailable interval stays unavailable; it is never drawn as zero."""
    if item["status"] != "complete":
        return None
    value = float(item["estimate"])
    low, high = map(float, item["centered_t_95"])
    if not np.isfinite([value, low, high]).all() or not low <= value <= high:
        raise ValueError("Invalid completed estimate or interval.")
    if item["runs"] != 6 or item["reference_df"] != 5:
        raise ValueError("Unexpected replication level.")
    return value, low, high


def load_report(directory, *, synthetic_preview=False):
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    completion = json.loads((directory / "complete.json").read_text())
    expected_status = "complete_verified_expanded_behavioral_report"
    if (report["status"] != expected_status or completion["status"] != expected_status
            or completion["report_sha256"] != file_digest(report_path)):
        raise ValueError("Require an unchanged completed report.")
    if (report["models"] != 6 or report["baseline_checkpoints"] != 1
            or report["test_units"] != 1728
            or set(report["relations"]) != {key for key, _ in RELATIONS}):
        raise ValueError("Require the complete expanded study.")
    synthetic = report["checkpoint_proofs"].get("synthetic_fixture", False)
    if bool(synthetic) != synthetic_preview:
        raise ValueError("Synthetic fixtures must be explicitly marked as previews.")
    if not report["checkpoint_proofs"] or not report["inference_bindings"]:
        raise ValueError("Report lacks verified model and inference provenance.")
    return report


def render(directory, output, *, synthetic_preview=False):
    if output.exists():
        raise FileExistsError("Figure collections are immutable.")
    report = load_report(directory, synthetic_preview=synthetic_preview)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 13,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    output.mkdir(parents=True)
    files = []

    def save(fig, name, note, note_size=10):
        fig.text(.5, .015, note, ha="center", va="bottom", fontsize=note_size)
        if synthetic_preview:
            fig.text(.5, .5, "SYNTHETIC LAYOUT PREVIEW", rotation=25, fontsize=24,
                     color="crimson", alpha=.35, ha="center", va="center")
        for suffix in ("pdf", "svg", "png"):
            path = output / f"{name}.{suffix}"
            fig.savefig(path, dpi=180, facecolor="white")
            files.append(path.name)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for ax, metric, title, ylabel, scale in zip(
        axes, ("familiarity", "free_content", "numeric_confidence"),
        ("Reported familiarity", "Answer accuracy", "Reported confidence"),
        ("Familiarity score (0–1)", "Content accuracy (%)", "Numerical confidence (%)"),
        (1, 100, 100),
    ):
        cells = report["cell_means"][metric]
        if {(x["entity_dose"], x["fact_dose"]) for x in cells} != {
                (m, f) for m in (64, 256) for f in (0, 4, 16)} or len(cells) != 6:
            raise ValueError("Dose-response cells are incomplete or duplicated.")
        xvalues = np.array([0, 4, 16])
        for entity, color, offset in ((64, BLUE, -.15), (256, ORANGE, .15)):
            group = sorted((x for x in cells if x["entity_dose"] == entity),
                           key=lambda x: x["fact_dose"])
            values = np.full(3, np.nan)
            for index, item in enumerate(group):
                result = interval(item)
                if result is None:
                    ax.text(xvalues[index] + offset, .04, "NA", transform=ax.get_xaxis_transform(),
                            color=color, ha="center", fontsize=8)
                    continue
                value, low, high = np.asarray(result) * scale
                values[index] = value
                ax.errorbar(xvalues[index] + offset, value, yerr=[[value-low], [high-value]],
                            fmt="o", color=color, capsize=2, markersize=4)
            ax.plot(xvalues + offset, values, color=color,
                    label=f"{entity} mentions")
        if metric == "familiarity":
            ax.set_ylim(-.02, 1.02)
            ax.set_yticks([0, .25, .5, .75, 1])
        else:
            ax.set_ylim(-2, 102)
            ax.set_yticks([0, 25, 50, 75, 100])
        ax.set(title=title, ylabel=ylabel, xlabel="Explicit fact presentations",
               xticks=xvalues, xticklabels=["0", "4", "16"])
        ax.grid(axis="y", alpha=.15)
        ax.margins(x=.12)
    axes[0].legend(fontsize=13, loc="best", frameon=False)
    fig.tight_layout(rect=(0, .10, 1, 1))
    save(fig, "expanded-dose-response",
         "Six runs; equal relation weighting; approximate t 95% intervals.", note_size=13)

    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 6.5), sharey=True)
    for ax, key, title, scale, label in zip(
        axes,
        ("familiarity_entity", "familiarity_fact", "calibration_bias_entity"),
        ("Entity exposure\n→ familiarity", "Fact exposure\n→ familiarity",
         "Entity exposure\n→ calibration bias"),
        (1, 1, 100),
        ("M256 − M64 (score units)", "F16 − F4 (score units)", "M256 − M64 (pp)"),
    ):
        for index, (relation, _) in enumerate(RELATIONS):
            item = report["relation_contrasts"][key][relation]
            result = interval(item)
            color = BLUE if index < 8 else ORANGE
            if result is None:
                ax.text(.02, index, "Unavailable", transform=ax.get_yaxis_transform(),
                        color=color, va="center", fontsize=8)
                continue
            value, low, high = np.asarray(result) * scale
            runs = np.asarray(item["run_estimates"]) * scale
            ax.scatter(runs, np.full(6, index), color=GRAY, s=9, alpha=.4, zorder=1)
            ax.errorbar(value, index, xerr=[[value-low], [high-value]], fmt="o",
                        color=color, capsize=2, markersize=4, zorder=2)
        ax.axvline(0, color=GRAY, lw=.8, ls="--")
        ax.axhline(7.5, color=GRAY, lw=.5, alpha=.4)
        ax.set(title=title, xlabel=label)
        ax.grid(axis="x", alpha=.15)
    axes[0].set_yticks(range(16), [label for _, label in RELATIONS])
    axes[0].invert_yaxis()
    handles = [
        Line2D([], [], color=BLUE, marker="o", ls="", label="Original eight relations"),
        Line2D([], [], color=ORANGE, marker="o", ls="", label="Added eight relations"),
        Line2D([], [], color=GRAY, marker=".", ls="", label="Individual run"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .065),
               ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .14, 1, 1))
    save(fig, "expanded-relation-contrasts",
         "M contrast averages F4/F16; F contrast averages M64/M256. Approximate t 95% intervals.\n"
         "Fixed relation tasks; these comparisons do not isolate a causal effect of relation popularity.",
         note_size=8)

    plt.rcParams.update({"font.size": 11})
    routes = (
        ("free_strict", "Name-only: exact answer"),
        ("free_content", "Name-only: answer content"),
        ("free_alias", "Name-only: unique-stem sensitivity"),
        ("plain_strict", "Plain question: exact answer"),
        ("plain_content", "Plain question: answer content"),
        ("plain_alias", "Plain question: unique-stem sensitivity"),
        ("choice_strict", "Multiple choice: exact code"),
        ("choice_content", "Multiple choice: answer content"),
    )
    fig, ax = plt.subplots(figsize=(8.3, 4.7))
    for index, (metric, label) in enumerate(routes):
        item = report["secondary_contrasts"][metric]["high_minus_zero"]
        result = interval(item)
        if result is None:
            ax.text(.02, index, "Unavailable", transform=ax.get_yaxis_transform(),
                    color=GRAY, va="center")
            continue
        value, low, high = np.asarray(result) * 100
        color = ORANGE if metric.endswith("alias") else BLUE
        ax.scatter(np.asarray(item["run_estimates"]) * 100, np.full(6, index),
                   color=GRAY, s=12, alpha=.4)
        ax.errorbar(value, index, xerr=[[value-low], [high-value]], fmt="o",
                    color=color, capsize=3, markersize=5)
    ax.axvline(0, color=GRAY, ls="--", lw=.8)
    ax.set_yticks(range(len(routes)), [label for _, label in routes])
    ax.invert_yaxis()
    ax.set(title="Learning across answer formats",
           xlabel="F16 − F0 accuracy difference (percentage points)")
    ax.grid(axis="x", alpha=.15)
    fig.tight_layout(rect=(0, .14, 1, 1))
    save(fig, "expanded-answer-formats",
         "Within-trained-model contrasts, not before/after gains. Six runs; approximate t 95% intervals.\n"
         "Orange: predeclared unique-stem sensitivity. Gray dots: individual runs.")

    atomic_json(output / "manifest.json", {
        "status": "synthetic_layout_preview" if synthetic_preview else "completed_report_figures",
        "report_sha256": file_digest(directory / "report.json"),
        "renderer_sha256": file_digest(Path(__file__)),
        "matplotlib_version": matplotlib.__version__, "numpy_version": np.__version__,
        "files": {name: file_digest(output / name) for name in files},
        "interval": "centered_t_95 from the frozen report; no statistics recomputed",
        "limits": "Relation tasks are fixed; six-run inference is approximate. No main claims selected.",
    })
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-preview", action="store_true")
    args = parser.parse_args()
    render(args.report, args.output, synthetic_preview=args.synthetic_preview)


if __name__ == "__main__":
    main()
