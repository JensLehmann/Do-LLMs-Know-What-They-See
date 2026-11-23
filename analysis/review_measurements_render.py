"""Compact tables and reproducible static figures for saved-output diagnostics."""
from pathlib import Path

import numpy as np

DISPLAY_METRICS = [
    ("Free answer, strict", "free_strict"),
    ("Free answer, content", "free_content"),
    ("Plain question, content", "plain_content"),
    ("Multiple choice, strict", "choice_strict"),
    ("Multiple choice, content", "choice_content"),
    ("Familiarity, option expectation", "familiarity"),
    ("Familiarity, generated category", "familiarity_generated"),
    ("Familiarity, valid code fraction", "familiarity_valid_fraction"),
    ("Truth, designated expectation", "truth_designated"),
    ("Truth, alternative expectation", "truth_alternative_mean"),
    ("Truth, designated−alternative", "truth_designated_minus_alternative_expected"),
    ("Truth, designated generated", "truth_designated_generated"),
    ("Truth, alternative generated", "truth_alternative_generated"),
    ("Truth, valid code fraction", "truth_valid_fraction"),
    ("Abstention fraction", "abstained"),
    ("Abstention-prompt answer content", "abstention_prompt_content_correct"),
    ("Coded confidence, expectation", "coded_confidence"),
    ("Coded confidence, generated", "coded_generated"),
    ("Coded confidence, valid code", "coded_valid"),
    ("Numerical confidence", "numeric_confidence"),
    ("Numerical confidence, valid format", "numeric_valid"),
    ("Numerical calibration bias", "calibration_bias"),
    ("Coded expected calibration bias", "coded_calibration_bias"),
    ("Coded generated calibration bias", "coded_generated_bias"),
    ("Numerical Brier error", "brier"),
    ("Coded expected Brier error", "coded_expected_brier"),
    ("Coded generated Brier error", "coded_generated_brier"),
]


def number(value):
    return "undefined" if value is None else f"{value:.4f}"


def interval(item, key="crossed_percentile_95"):
    bounds = item.get(key)
    return f"{number(item['estimate'])} [{number(bounds[0])}, {number(bounds[1])}]" if bounds else \
        f"{number(item['estimate'])} [incomplete]"


def outcome_table(report):
    lines = [
        "# Complete outcome inventory", "",
        "Post hoc; all 1,728 fixed test units and six continued checkpoints. Scores "
        "and rates use a 0–1 scale unless signed. The original column is one checkpoint. "
        "F0/F4/F16 average the two entity doses and the 16 relations equally.", "",
        "| Outcome | Original | Continued F0 | Continued F4 | Continued F16 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, key in DISPLAY_METRICS:
        metric = report["outcomes"][key]
        values = [metric["original32B"]["estimate"], *(r["estimate"] for r in metric["doses"])]
        lines.append(f"| {label} | " + " | ".join(number(v) for v in values) + " |")
    lines += [
        "", "Each continued dose has 3,456 unit/run observations (576 per run), "
        "including both entity doses. Each full entity×fact cell has 1,728 observations "
        "(288 per run). Repeated task counts are six familiarity judgments and four "
        "truth judgments per unit; these repetitions are not independent sample units.",
        "", "Generated scores use exact valid codes. Missing generated or numerical "
        "scores remain missing; per-cell valid denominators, full-cohort bounds and "
        "uncertainty appear in report.json. A unit's mean generated familiarity uses "
        "its available formulations, preserving the original scoring.",
        "", "| Control | Original | Run 0 | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind, control in report["controls"].items():
        values = [control["summary"][name] for name in ["original32B", *(f"run-{i:02d}" for i in range(6))]]
        lines.append(f"| {kind} | " + " | ".join(f"{r['correct']}/{r['n']}" for r in values) + " |")
    lines += [
        "", "Scope: pairwise judgments, hidden states and the full instruction benchmark "
        "were not measured in this expanded panel. The 96-item instruction control "
        "is reported above; older study endpoints retain their original analysis.",
    ]
    return "\n".join(lines) + "\n"


def make_figure(panels, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), constrained_layout=True)
    original = panels["original32B"]
    continued = [row for name, panel in panels.items() if name != "original32B" for row in panel]
    def values(rows, key):
        return np.asarray([r[key] for r in rows if r[key] is not None])
    for ax, (key, title) in zip(axes.flat[:3], [
            ("familiarity", "Familiarity: option expectation"),
            ("familiarity_generated", "Familiarity: generated category"),
            ("truth_designated_minus_alternative_expected", "Truth: designated − alternative")]):
        bounds = (-1, 1) if key.startswith("truth") else (0, 1)
        for rows, label, color in ((original, "Original (one checkpoint)", "#333333"),
                                   (continued, "Continued (six checkpoints)", "#1976a3")):
            sample = np.sort(values(rows, key))
            ax.step(sample, np.arange(1, len(sample)+1)/len(sample), where="post",
                    label=label, color=color, linewidth=1.4)
        ax.set(title=title, xlim=bounds, ylim=(0, 1.02), ylabel="Empirical cumulative fraction")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    ax = axes[1, 0]
    for rows, label, color in ((original, "Original", "#333333"), (continued, "Continued", "#1976a3")):
        sample = values(rows, "numeric_confidence") * 100
        ax.hist(sample, bins=[0, .01, .1, 1, 2, 5, 10, 25, 50, 75, 100],
                weights=np.ones(len(sample))/len(sample), histtype="step",
                label=label, color=color, linewidth=1.4)
    ax.set(title="Raw valid numerical responses", xlabel="Requested number (0–100)",
           ylabel="Fraction of valid responses", xscale="symlog", xlim=(0, 100))
    ax.set_xticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    ax = axes[1, 1]
    keys = ["numeric_confidence", "coded_generated", "coded_confidence"]
    labels = ["Numeric\n÷100", "Coded\ngenerated", "Coded\nexpectation"]
    for i, rows in enumerate((original, continued)):
        data = [values(rows, key) for key in keys]
        ax.boxplot(data, positions=np.arange(3)+i*.3-.15, widths=.24, showfliers=False,
                   patch_artist=True, boxprops={"facecolor": ["#aaaaaa", "#83bad2"][i]})
    ax.set(title="Confidence functionals", xticks=np.arange(3), xticklabels=labels,
           ylim=(-.02, 1.02), ylabel="Score")
    ax = axes[1, 2]
    for i, (rows, label, color) in enumerate(((original, "Original", "#333333"),
                                             (continued, "Continued", "#1976a3"))):
        for correct in (0, 1):
            subset = [r["abstained"] for r in rows if r["free_content"] == correct]
            if subset:
                ax.bar(correct+i*.3-.15, np.mean(subset), width=.27, color=color,
                       label=label if correct == 0 else None)
            else:
                ax.text(correct+i*.3-.15, .025, "n=0", ha="center", va="bottom",
                        fontsize=8, rotation=90, color=color)
    ax.set(title="Abstention in a separate context", xticks=[0, 1],
           xticklabels=["Free answer\nincorrect", "Free answer\ncorrect"],
           ylim=(0, 1), ylabel="Descriptive abstention fraction")
    ax.legend(fontsize=7)
    fig.savefig(output / "distributions.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / "distributions.png", dpi=180)
    plt.close(fig)


def render(report, panels, output):
    output = Path(output)
    (output / "OUTCOMES.md").write_text(outcome_table(report))
    lines = [
        "# Complete saved-measurement analysis", "",
        "All seven checkpoint evaluations reproduce the archived original unit scoring "
        "exactly: 12,096 unit/checkpoint observations and 199,920 task/checkpoint records. "
        "The added comparisons are post hoc and use all 1,728 fixed test units.", "",
        "## Encounter detection and repetition sensitivity", "",
        "| Familiarity contrast | Expected score, estimate [crossed 95%] | Generated category, estimate [crossed 95%] |",
        "|---|---|---|",
    ]
    for contrast in ("F4_minus_F0", "F16_minus_F0", "F16_minus_F4"):
        a = report["outcomes"]["familiarity"]["contrasts"][contrast]
        b = report["outcomes"]["familiarity_generated"]["contrasts"][contrast]
        lines.append(f"| {contrast} | {interval(a)} | {interval(b)} |")
    lines += ["", "| Fixed-direction AUC | Expected score [crossed 95%] | Generated category [crossed 95%] |",
              "|---|---|---|"]
    for key in ("F0_vs_nonzero", "F0_vs_F4", "F0_vs_F16"):
        a = report["familiarity_auc"]["familiarity"][key]["available_case"]
        b = report["familiarity_auc"]["familiarity_generated"][key]["available_case"]
        lines.append(f"| {key} | {interval(a)} | {interval(b)} |")
    lines += [
        "", "AUC fixes higher scores as evidence of nonzero assertion exposure and averages "
        "within relation×entity-dose strata. No threshold, sign or prompt was selected on "
        "test outcomes. Names and candidate pairs remain exposed at F0.", "",
        "## Instrument diagnostics", "",
        "| Prompt stem / assertion wording | Expected F16−F0 [crossed 95%] |",
        "|---|---|",
    ]
    for stem in range(3):
        for wording in range(2):
            item = report["familiarity_profiles"][f"stem{stem}_wording{wording}_expected"]["contrasts"]["F16_minus_F0"]
            lines.append(f"| {stem} / {wording} | {interval(item)} |")
    lines += [
        "", "| Checkpoint | Valid numeric / total | Raw numbers in [0,1] / valid | Median requested number |",
        "|---|---:|---:|---:|",
    ]
    for name in ["original32B", *(f"run-{i:02d}" for i in range(6))]:
        numeric = report["numeric_responses"][name]
        median = numeric["parsed_probability_distribution"]["quantiles"]["median"]*100
        lines.append(f"| {name} | {numeric['valid']}/{numeric['total']} | "
                     f"{numeric['valid_raw_number_0_through_1_count']}/{numeric['valid']} | {median:.4g} |")
    lines += [
        "", "Raw numerical responses retain the requested 0–100 scale. The report divides "
        "valid numbers by 100, and preserves invalid strings; no alternative interpretation "
        "is substituted. Coded expectations and generated confidence categories appear "
        "alongside numeric confidence in the complete outcome inventory.", "",
        "| Generated familiarity category | Original fraction | Continued fraction |",
        "|---|---:|---:|",
    ]
    for category in report["semantic_categories"].values():
        original = report["response_profiles"]["original32B"]["exposure"]["generated_semantic_counts"].get(category, 0)/10368
        continued = sum(report["response_profiles"][f"run-{i:02d}"]["exposure"]["generated_semantic_counts"].get(category, 0)
                        for i in range(6))/(6*10368)
        lines.append(f"| {category} | {original:.4f} | {continued:.4f} |")
    lines += ["", "| Generated letter | Original fraction | Continued fraction |",
              "|---|---:|---:|"]
    for code in "ABCDE":
        original = report["response_profiles"]["original32B"]["exposure"]["generated_code_counts"].get(code, 0)/10368
        continued = sum(report["response_profiles"][f"run-{i:02d}"]["exposure"]["generated_code_counts"].get(code, 0)
                        for i in range(6))/(6*10368)
        lines.append(f"| {code} | {original:.4f} | {continued:.4f} |")
    expected = report["outcomes"]["familiarity"]["continued_minus_original"]
    normalized_entropy = report["outcomes"]["familiarity_entropy"]
    lines += [
        "", f"Absolute expected familiarity changes by {interval(expected)} after continuation. "
        f"Normalized option entropy is {number(normalized_entropy['original32B']['estimate'])} "
        f"at the original checkpoint and {interval(normalized_entropy['trained'])} after continuation. "
        "Category-to-letter assignments vary across tasks. The response-letter distributions "
        "are an instrument diagnostic, not evidence of an internal exposure belief.", "",
        "## Truth, confidence and abstention", "",
        "| Outcome | Continued estimate [crossed 95%] |",
        "|---|---|",
    ]
    for label, key in (
            ("Designated−alternative truth expectation", "truth_designated_minus_alternative_expected"),
            ("Designated−alternative generated truth", "truth_designated_minus_alternative_generated"),
            ("Numeric−coded expected confidence", "numeric_minus_coded_expected"),
            ("Numeric−coded generated confidence", "numeric_minus_coded_generated")):
        lines.append(f"| {label} | {interval(report['outcomes'][key]['trained'])} |")
    lines += [
        "", "| Exposure | Independent free answer | Abstention [crossed 95%] | Conditional denominator |",
        "|---:|---|---|---:|",
    ]
    for item in report["abstention_conditioned_on_independent_answer"]:
        correct = "correct" if item["independently_elicited_free_correct"] else "incorrect"
        lines.append(f"| F{item['fact_dose']} | {correct} | {interval(item)} | "
                     f"{sum(item['denominator_by_run'])} |")
    lines += [
        "", "Conditional abstention averages the six run-specific rates; the denominator "
        "column sums their eligible units. The original checkpoint has no correct "
        "name-only answers, so its abstention rate conditional on correctness is undefined.", "",
        "## Dependence and scope", "",
        "The 5,000 shared bootstrap draws resample units within fixed relation/base "
        "assignment strata and resample six continued runs. All formulations and paired "
        "original predictions stay attached to their unit. Original-only intervals resample "
        "units and condition on the single original checkpoint. Approximate six-run t "
        "intervals, run-only sensitivity, valid denominators and missing-score bounds are "
        "available in report.json. No confirmatory significance claim is made for this family.", "",
        "Abstention conditioned on independently elicited answer correctness describes "
        "separate contexts. It is not the coverage or selective risk of a deployed "
        "answer-or-abstain policy. Truth alternatives are repeated assertions of the same "
        "unit. Pairwise and hidden-state outcomes were not measured in the expanded panel.", "",
        "## Evidence", "",
        "* [Complete outcome inventory](OUTCOMES.md)",
        "* [Distribution figure](distributions.pdf)",
        "* [Machine-readable report](report.json)",
        "* [Frozen analysis specification](ANALYSIS_SPEC.md)",
        "* [Table-to-evidence map](evidence-map.json)",
        "* Raw numerical strings: raw-numeric-responses.jsonl",
        "* Unit and task measurements: unit-measurements.jsonl and task-measurements.jsonl",
        "", "Reproduction entry point: `python -m analysis.review_measurements --archive "
        "CAPTURED_EVIDENCE --output RESULT_DIRECTORY --private-receipt EXECUTION_RECEIPT`. "
        "Copy ANALYSIS_SPEC.md into the fresh result directory first. The captured evidence "
        "must contain the frozen tasks, design, completed report, archived predictions "
        "and provenance hashes; model weights and inference are unnecessary.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    make_figure(panels, output)
