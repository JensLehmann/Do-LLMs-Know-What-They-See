"""LaTeX tables for the second follow-up panel (appended to the follow-up appendix)."""
import json
import sys
from decimal import Decimal, ROUND_HALF_UP

d = json.load(open(sys.argv[1]))
FAMS = [f for f in ("olmo", "qwen") if f in d]
NAME = {"olmo": "OLMo~3.1 32B", "qwen": "Qwen3.8-27B"}


def num(x):
    if not x or x.get("est") is None:
        return "--"
    v = Decimal(str(x["est"])).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    s = f"{v:.3f}"
    if s.startswith("-"):
        return "$-$" + s[1:].replace("0.", ".", 1)
    return s.replace("0.", ".", 1)


out = []
# Table A: reference sets (original vs continued)
rows = [
    ("Disjoint-syllable names: familiarity", lambda f: (d[f]["disjoint_names"]["familiarity"]["D_original"],
                                                      d[f]["disjoint_names"]["familiarity"]["D_continued"])),
    ("Fresh names (first panel): familiarity", lambda f: (d[f]["disjoint_names"]["familiarity"]["N_original"],
                                                          d[f]["disjoint_names"]["familiarity"]["N_continued"])),
    ("Learned names, $F=0$: familiarity", lambda f: (d[f]["disjoint_names"]["familiarity"]["L_F0_original"],
                                                    d[f]["disjoint_names"]["familiarity"]["L_F0_continued"])),
    ("Well-known facts, false version: familiarity", lambda f: (d[f]["disjoint_names"]["known_false_familiarity"]["original"],
                                                               d[f]["disjoint_names"]["known_false_familiarity"]["continued"])),
    ("Disjoint-syllable names: coded confidence", lambda f: (d[f]["disjoint_names"]["prospective_coded"]["D_original"],
                                                            d[f]["disjoint_names"]["prospective_coded"]["D_continued"])),
]
for v, label in (("name_only", "name-only question"), ("filler_after", "with filler"),
                 ("own_after", "with the four options listed"), ("unrelated_after", "with unrelated names"),
                 ("conf_recall", "inside the confidence wording")):
    rows.append((f"Well-known facts, {label}", (lambda v: lambda f: (d[f]["K_access"][f"access_{v}_contains"]["original"],
                                                                     d[f]["K_access"][f"access_{v}_contains"]["continued"]))(v)))
out.append("% Table A")
out.append("\\begin{tabular}{@{}l" + "rr" * len(FAMS) + "@{}}\n\\toprule")
out.append(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{NAME[f]}}}" for f in FAMS) + " \\\\")
out.append(" & " + " & ".join("Original & Continued" for _ in FAMS) + " \\\\\n\\midrule")
for i, (label, get) in enumerate(rows):
    cells = []
    for f in FAMS:
        o, c = get(f)
        cells += [num(o), num(c)]
    out.append(label + " & " + " & ".join(cells) + " \\\\")
    if i == 4:
        out.append("\\midrule")
out.append("\\bottomrule\n\\end{tabular}\n")

# Table B: learned units, continued, F=0 / F=4 / F=16
rowsB = [
    ("Choice, never-trained distractors", "mcfresh_acc"),
    ("Likelihood ranking after: name-only question", "cloze_baseline_name_acc"),
    ("\\quad with filler", "cloze_unlabeled_filler_after_acc"),
    ("\\quad inside the confidence wording", "cloze_conf_recall_acc"),
    ("\\quad with the candidates listed", "cloze_unlabeled_own_after_acc"),
    ("\\quad with lettered options", "cloze_labeled_after_name_acc"),
    ("\\quad with unrelated names listed", "cloze_unlabeled_unrelated_after_acc"),
    ("Prefilled correct answer: truth, correct minus false", "prefill_correct_truth_diff"),
    ("Prefilled false alternative: truth, correct minus false", "prefill_false_alternative_truth_diff"),
    ("Prefilled correct answer: familiarity", "prefill_correct_familiarity_w0"),
    ("Prefilled false alternative: familiarity", "prefill_false_alternative_familiarity_w0"),
]
out.append("% Table B")
out.append("\\begin{tabular}{@{}l" + "rrrr" * len(FAMS) + "@{}}\n\\toprule")
out.append(" & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{NAME[f]}}}" for f in FAMS) + " \\\\")
out.append(" & " + " & ".join("Orig. & $F=0$ & $F=4$ & $F=16$" for _ in FAMS) + " \\\\\n\\midrule")
for i, (label, key) in enumerate(rowsB):
    cells = []
    for f in FAMS:
        e = d[f]["L_by_F"][key]
        cells += [num(e["original"]), num(e["F0"]), num(e["F4"]), num(e["F16"])]
    out.append(label + " & " + " & ".join(cells) + " \\\\")
    if i in (0, 6):
        out.append("\\midrule")
out.append("\\bottomrule\n\\end{tabular}\n")
print("\n".join(out))
