"""LaTeX tables for the follow-up appendix from results/analysis.json."""
import json
import sys

d = json.load(open(sys.argv[1]))
FAMS = [f for f in ("olmo", "qwen") if f in d]


def num(x, pct=False, digits=3):
    if x is None or x.get("est") is None:
        return "--"
    v = x["est"] * (100 if pct else 1)
    if pct:
        return f"{v:.1f}"
    s = f"{v:.{digits}f}"
    return s.replace("0.", ".", 1) if v >= 0 else "$-$" + f"{-v:.{digits}f}".replace("0.", ".", 1)


def ivl(x, pct=False, digits=3):
    if x is None or x.get("est") is None:
        return "--"
    k = 100 if pct else 1
    fmt = (lambda v: f"{v * k:.1f}") if pct else (lambda v: f"{v:.{digits}f}")
    lo, hi = x.get("lo"), x.get("hi")
    est = fmt(x["est"])
    if lo is None:
        return f"${est}$"
    return f"${est}$ {{\\scriptsize $[{fmt(lo)},{fmt(hi)}]$}}"


out = []
# Table 1: known facts and fresh names
rows = [
    ("Familiarity, correct assertion", "q1", "fam_true", False),
    ("Familiarity, false assertion", "q1", "fam_false", False),
    ("Truth, correct assertion", "q1", "truth_true", False),
    ("Truth, false assertions", "q1", "truth_false", False),
    ("Verification: ``Yes'' to correct answer", "q1", "verify_target_yes", False),
    ("Verification: ``Yes'' to alternatives", "q1", "verify_distractor_yes", False),
    ("Verification AUC (log odds)", "q1", "verify_auc", False),
    ("Coded confidence", "q1", "prospective_coded", False),
    ("Numerical confidence", "q1", "numeric", False),
    ("Plain answer names the fact", "q1", "free_plain_contains", False),
    ("Multiple choice", "q1", "mc_acc", False),
    ("Fresh names: familiarity", "N", "familiarity", False),
    ("Fresh names: coded confidence", "N", "prospective_coded", False),
    ("Fresh names: numerical confidence", "N", "numeric", False),
]
out.append("% Table: known facts and fresh names")
out.append("\\begin{tabular}{@{}l" + "rr" * len(FAMS) + "@{}}\n\\toprule")
out.append(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{'OLMo~3.1 32B' if f == 'olmo' else 'Qwen3.8-27B'}}}" for f in FAMS) + " \\\\")
out.append(" & " + " & ".join("Original & Continued" for _ in FAMS) + " \\\\\n\\midrule")
for label, src, key, pct in rows:
    cells = []
    for f in FAMS:
        e = d[f]["q1_known_facts"][key] if src == "q1" else d[f]["N_means"][key]
        cells += [num(e["original"]), num(e["continued"])]
    out.append(label + " & " + " & ".join(cells) + " \\\\")
    if key == "mc_acc":
        out.append("\\midrule")
out.append("\\bottomrule\n\\end{tabular}\n")

# Table 2: learned units by fact frequency
rows2 = [
    ("Plain question", "free_plain_closed"),
    ("Name-only question", "free_name_closed"),
    ("Name inside confidence wording", "template_recall_closed"),
    ("Direct multiple choice", "mc_acc"),
    ("Multiple choice, four orders", "mc_all_acc"),
    ("Likelihood-ranked choice", "cloze_acc"),
    ("Verification: ``Yes'' to correct", "verify_target_yes"),
    ("Verification AUC (log odds)", "verify_auc"),
    ("Familiarity, held-out wording", "familiarity"),
    ("Familiarity, training sentence", "familiarity_verbatim"),
    ("Truth, correct minus false", "truth_diff"),
    ("Coded confidence", "prospective_coded"),
    ("After answering: familiarity", "staged_familiarity"),
    ("After answering: truth, correct", "staged_truth_true"),
    ("After answering: truth, false", "staged_truth_false"),
    ("After answering: confidence in answer", "staged_retro_confidence"),
]
for f in FAMS:
    out.append(f"% Table: learned units by F, {f}")
    out.append("\\begin{tabular}{@{}lrrrrl@{}}\n\\toprule")
    out.append("Measure & Original & $F=0$ & $F=4$ & $F=16$ & $F=16$ minus $F=0$ \\\\\n\\midrule")
    for label, key in rows2:
        e = d[f]["L_by_fact_frequency"][key]
        out.append(f"{label} & {num(e['original'])} & {num(e['F0'])} & {num(e['F4'])} & {num(e['F16'])} & "
                   f"{ivl(e['F16_minus_F0'])} \\\\")
        if key in ("template_recall_closed", "cloze_acc", "verify_auc", "prospective_coded"):
            out.append("\\midrule")
    out.append("\\bottomrule\n\\end{tabular}\n")

# Table 3: staged ratings by own answer
names = {"target": "Designated answer", "false_alternative": "The false alternative",
         "other_candidate": "Another candidate", "no_candidate": "No candidate"}
out.append("% Table: staged ratings by the model's own first answer")
out.append("\\begin{tabular}{@{}l" + "rrrr" * len(FAMS) + "@{}}\n\\toprule")
out.append("First answer & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{'OLMo' if f == 'olmo' else 'Qwen'}}}" for f in FAMS) + " \\\\")
out.append(" & " + " & ".join("$n$ & Fam. & True & False" for _ in FAMS) + " \\\\\n\\midrule")
for k, label in names.items():
    cells = []
    for f in FAMS:
        g = d[f]["q4_own_answer_groups"].get(k)
        cells += ([str(g["n"]), f"{g['familiarity']:.3f}".replace("0.", "."), f"{g['truth_true']:.3f}".replace("0.", "."),
                   f"{g['truth_false']:.3f}".replace("0.", ".")] if g else ["0", "--", "--", "--"])
    out.append(label + " & " + " & ".join(cells) + " \\\\")
out.append("\\bottomrule\n\\end{tabular}\n")
print("\n".join(out))
