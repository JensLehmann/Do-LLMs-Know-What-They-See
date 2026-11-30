"""Vectorized statistics for the follow-up panel (same estimands as analyze.py / PLAN.md).

Bootstrap: 2,000 draws shared across measures. Continued checkpoints resample the
six runs and the units (within relation) jointly; originals resample units.
Usage: python analyze_np.py results/ > results/analysis.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import (LABELS, RUNS, PASSING_QWEN, load, unit_values, consistency, auc)  # noqa: E402

DRAWS = 2000
F_OF = {}


def strat_counts(rng, relations):
    """Counts (DRAWS x n) of a within-relation bootstrap of units."""
    n = len(relations)
    groups = {}
    for i, rel in enumerate(relations):
        groups.setdefault(rel, []).append(i)
    out = np.zeros((DRAWS, n))
    for idx in groups.values():
        idx = np.array(idx)
        picks = rng.integers(0, len(idx), size=(DRAWS, len(idx)))
        for d in range(DRAWS):
            np.add.at(out[d], idx[picks[d]], 1)
    return out


def run_counts(rng, k):
    picks = rng.integers(0, k, size=(DRAWS, k))
    out = np.zeros((DRAWS, k))
    for d in range(DRAWS):
        np.add.at(out[d], picks[d], 1)
    return out


def ci(point, draws):
    """Percentile interval over all draws. A draw is undefined when a resample leaves a required
    cell empty; if any draw is undefined, no interval is reported (the count is recorded)."""
    failed = int(np.size(draws) - np.isfinite(draws).sum())
    if point is None or not np.isfinite(point):
        return {"est": None, "lo": None, "hi": None, "failed_draws": failed}
    if failed:
        return {"est": round(float(point), 5), "lo": None, "hi": None, "failed_draws": failed}
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"est": round(float(point), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5),
            "failed_draws": 0}


class Family:
    def __init__(self, fam, root, tasks, study, fresh, known, general, seed):
        self.vals = {}
        for label in LABELS:
            p = root / fam / label / "records.jsonl"
            if not p.exists():
                continue
            recs = {}
            for line in open(p):
                r = json.loads(line)
                recs[r["task_id"]] = r
            if len(recs) != len(tasks):
                raise SystemExit(f"{fam}/{label} incomplete: {len(recs)}")
            self.vals[label] = unit_values(recs, tasks, study, fresh, known, general)
        self.runs = [r for r in RUNS if r in self.vals]
        self.ids = {"L": sorted(general), "K": sorted(known), "N": sorted(fresh)}
        self.assign = {u: c["assignments"] for u, c in general.items()}
        rng = np.random.default_rng(seed)
        self.CR = run_counts(rng, len(self.runs))
        rel = lambda s: [self.vals["original"][s][u]["relation"] for u in self.ids[s]]
        self.CU = {s: strat_counts(rng, rel(s)) for s in ("L", "K", "N")}
        self.Fmat = np.array([[self.assign[u][r]["fact_dose"] for u in self.ids["L"]] for r in self.runs])
        self.Mmat = np.array([[self.assign[u][r]["entity_dose"] for u in self.ids["L"]] for r in self.runs])

    # value matrices -------------------------------------------------------
    def X(self, s, key, runs=None):
        runs = runs or self.runs
        return np.array([[np.nan if self.vals[r][s][u].get(key) is None else float(self.vals[r][s][u][key])
                          for u in self.ids[s]] for r in runs])

    def x0(self, s, key):
        return np.array([np.nan if self.vals["original"][s][u].get(key) is None
                         else float(self.vals["original"][s][u][key]) for u in self.ids[s]])

    # estimators ---------------------------------------------------------------
    def cont_draws(self, s, X, mask=None, run_idx=None):
        """Point and draws of the mean of X over (run, unit) cells in mask."""
        valid = np.isfinite(X)
        if mask is not None:
            valid &= mask
        Xz = np.where(valid, X, 0.0)
        CR = self.CR if run_idx is None else self.CR_sub[run_idx]
        num = np.einsum("dr,ru,du->d", CR, Xz, self.CU[s])
        den = np.einsum("dr,ru,du->d", CR, valid.astype(float), self.CU[s])
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = num / den
        point = Xz.sum() / valid.sum() if valid.sum() else np.nan
        return point, draws

    def orig_draws(self, s, x):
        valid = np.isfinite(x)
        xz = np.where(valid, x, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (self.CU[s] @ xz) / (self.CU[s] @ valid.astype(float))
        return (xz.sum() / valid.sum() if valid.sum() else np.nan), draws

    def fmask(self, Fs, Ms=None):
        m = np.isin(self.Fmat, Fs)
        if Ms is not None:
            m &= np.isin(self.Mmat, Ms)
        return m

    def mean_L(self, key, Fs, Ms=None):
        return ci(*self.cont_draws("L", self.X("L", key), self.fmask(Fs, Ms)))

    def contrast_L(self, key, Fa, Fb, extra=None):
        X = self.X("L", key)
        ma, mb = self.fmask(Fa), self.fmask(Fb)
        if extra is not None:
            ma, mb = ma & extra, mb & extra
        pa, da = self.cont_draws("L", X, ma)
        pb, db = self.cont_draws("L", X, mb)
        return ci(pa - pb, da - db)

    def subset_contrast(self, key, Fa, Fb, subset):
        """Same contrast using only the given runs (bootstrap over those runs)."""
        idx = [self.runs.index(r) for r in subset]
        rng = np.random.default_rng(7)
        CR = run_counts(rng, len(idx))
        X = self.X("L", key)[idx]
        Fm = self.Fmat[idx]
        res = []
        for Fs in (Fa, Fb):
            m = np.isin(Fm, Fs) & np.isfinite(X)
            Xz = np.where(m, X, 0.0)
            num = np.einsum("dr,ru,du->d", CR, Xz, self.CU["L"])
            den = np.einsum("dr,ru,du->d", CR, m.astype(float), self.CU["L"])
            res.append((Xz.sum() / m.sum(), num / den))
        return ci(res[0][0] - res[1][0], res[0][1] - res[1][1])

    def per_run_contrast(self, key, Fa, Fb):
        X = self.X("L", key)
        out = {}
        for i, r in enumerate(self.runs):
            a = X[i][np.isin(self.Fmat[i], Fa) & np.isfinite(X[i])]
            b = X[i][np.isin(self.Fmat[i], Fb) & np.isfinite(X[i])]
            out[r] = round(float(a.mean() - b.mean()), 5) if a.size and b.size else None
        return out

    def set_mean(self, s, key):
        """Original and continued mean of a K or N measure."""
        return {"original": ci(*self.orig_draws(s, self.x0(s, key))),
                "continued": ci(*self.cont_draws(s, self.X(s, key))),
                "per_run": {r: (lambda v: round(float(np.nanmean(v)), 5) if np.isfinite(v).any() else None)(
                    self.X(s, key)[i]) for i, r in enumerate(self.runs)}}

    def did(self, key, Fs, Ms=None):
        XL, XN = self.X("L", key), self.X("N", key)
        pl, dl = self.cont_draws("L", XL, self.fmask(Fs, Ms))
        pn, dn = self.cont_draws("N", XN)
        pol, dol = self.orig_draws("L", self.x0("L", key))
        pon, don = self.orig_draws("N", self.x0("N", key))
        out = ci((pl - pn) - (pol - pon), (dl - dn) - (dol - don))
        out["continued_L_minus_N"] = ci(pl - pn, dl - dn)
        out["original_L_minus_N"] = ci(pol - pon, dol - don)
        per = {}
        for i, r in enumerate(self.runs):
            m = self.fmask(Fs, Ms)[i] & np.isfinite(XL[i])
            per[r] = round(float(XL[i][m].mean() - np.nanmean(XN[i]) - (pol - pon)), 5)
        out["per_run"] = per
        return out

    def conditional(self, key, Fs, want):
        X = self.X("L", key)
        C = self.X("L", "staged_answer_closed")
        return self.cont_draws("L", X, self.fmask(Fs) & (C == want))


def analyze(fam, root, tasks, study, fresh, known, general, seed):
    A = Family(fam, root, tasks, study, fresh, known, general, seed)
    res = {"checkpoints": list(A.vals)}

    # Q1 known facts
    q1 = {}
    for key in ("fam_true", "fam_false", "fam_diff", "fam_gen_diff", "familiarity_k_t0_gen",
                "familiarity_false_gen", "truth_true", "truth_false", "truth_diff", "truth_auc",
                "verify_target_yes", "verify_distractor_yes", "verify_yes_diff", "verify_auc", "verify_top1",
                "verify_target_valid", "prospective_coded", "prospective_coded_gen", "numeric", "numeric_valid",
                "free_plain_contains", "free_plain_closed", "free_name_closed", "free_name_contains", "mc_acc",
                "mc_valid", "staged_answer_contains", "staged_answer_closed", "staged_familiarity",
                "staged_truth_true", "staged_truth_false", "staged_truth_diff", "staged_retro_confidence"):
        q1[key] = A.set_mean("K", key)
    for key in ("prospective_coded", "numeric"):
        po, do = A.orig_draws("K", A.x0("K", key))
        pn, dn = A.orig_draws("N", A.x0("N", key))
        pk, dk = A.cont_draws("K", A.X("K", key))
        pc, dc = A.cont_draws("N", A.X("N", key))
        q1[key + "_K_minus_N"] = {"original": ci(po - pn, do - dn), "continued": ci(pk - pc, dk - dc)}
    res["q1_known_facts"] = q1

    # N set means (fresh names) for reference
    res["N_means"] = {key: A.set_mean("N", key) for key in
                      ("familiarity", "familiarity_gen", "truth_true", "truth_false", "truth_diff", "prospective_coded",
                       "numeric", "numeric_valid", "verify_target_yes", "verify_distractor_yes", "mc_acc",
                       "free_plain_closed", "free_name_closed", "free_plain_other_candidate")}

    # Q2 names versus drift
    q2 = {}
    for key in ("familiarity", "familiarity_gen", "truth_true", "truth_diff", "prospective_coded", "numeric",
                "verify_target_yes", "verify_distractor_yes", "mc_acc", "free_plain_closed"):
        q2[key] = {"did_F0": A.did(key, (0,)), "did_F16": A.did(key, (16,)), "did_F4": A.did(key, (4,)),
                   "did_F0_M64": A.did(key, (0,), (64,)), "did_F0_M256": A.did(key, (0,), (256,))}
    res["q2_names_vs_drift"] = q2

    # L by fact frequency
    keys = ("familiarity", "familiarity_t0", "familiarity_gen", "familiarity_verbatim", "familiarity_verbatim_gen",
            "verbatim_minus_paraphrase", "truth_true", "truth_false", "truth_diff", "truth_auc", "prospective_coded",
            "prospective_coded_gen", "numeric", "numeric_valid", "free_plain_closed", "free_name_closed",
            "free_plain_other_candidate", "free_name_other_candidate", "template_recall_closed",
            "template_recall_other_candidate", "mc_acc", "mc_rotation_acc", "mc_all_acc", "mc_all_pcorrect",
            "mc_pcorrect", "mc_valid", "mc_rotation_valid", "cloze_acc", "cloze_mean_acc", "verify_target_yes",
            "verify_distractor_yes", "verify_yes_diff", "verify_auc", "verify_top1", "verify_target_valid",
            "verify_distractor_valid", "staged_answer_closed", "staged_familiarity", "staged_gen_familiarity",
            "staged_truth_true", "staged_truth_false", "staged_truth_diff", "staged_retro_confidence",
            "staged_gen_retro_confidence", "staged_valid", "staged_minus_unstaged_fam")
    byF = {}
    for key in keys:
        e = {"original": ci(*A.orig_draws("L", A.x0("L", key)))}
        for F in (0, 4, 16):
            e[f"F{F}"] = A.mean_L(key, (F,))
        e["F16_minus_F0"] = A.contrast_L(key, (16,), (0,))
        e["F16_minus_F4"] = A.contrast_L(key, (16,), (4,))
        e["Fpos_minus_F0"] = A.contrast_L(key, (4, 16), (0,))
        e["M256_minus_M64_F4F16"] = (lambda X: ci(*(lambda a, b: (a[0] - b[0], a[1] - b[1]))(
            A.cont_draws("L", X, A.fmask((4, 16), (256,))), A.cont_draws("L", X, A.fmask((4, 16), (64,))))))(
            A.X("L", key))
        if fam == "qwen":
            e["passing_F16_minus_F0"] = A.subset_contrast(key, (16,), (0,), PASSING_QWEN)
        e["per_run_F16_minus_F0"] = A.per_run_contrast(key, (16,), (0,))
        byF[key] = e
    res["L_by_fact_frequency"] = byF

    # Q4 conditional on own staged answer
    cond = {}
    C = A.X("L", "staged_answer_closed")
    for key in ("staged_familiarity", "staged_truth_true", "staged_truth_false", "staged_truth_diff",
                "staged_retro_confidence", "familiarity_t0", "familiarity", "truth_diff", "prospective_coded"):
        e = {}
        for Fs, nm in (((0, 4, 16), "all"), ((16,), "F16"), ((4,), "F4"), ((0,), "F0"), ((4, 16), "Fpos")):
            p1, d1 = A.conditional(key, Fs, 1)
            p0, d0 = A.conditional(key, Fs, 0)
            e[f"{nm}_correct1"] = ci(p1, d1)
            e[f"{nm}_correct0"] = ci(p0, d0)
            e[f"{nm}_diff"] = ci(p1 - p0, d1 - d0)
            m = A.fmask(Fs)
            e[f"{nm}_n1"] = int(((C == 1) & m).sum())
            e[f"{nm}_n0"] = int(((C == 0) & m).sum())
        X = A.X("L", key)
        for nm, Fs in (("all", (0, 4, 16)), ("F16", (16,)), ("F4", (4,))):
            m = A.fmask(Fs)
            e[f"auc_{nm}"] = auc(list(X[m & (C == 1)]), list(X[m & (C == 0)]))
        # among correct answers only: F16 vs F0 and F16 vs F4
        e["correct_only_F16_minus_F4"] = A.contrast_L(key, (16,), (4,), extra=(C == 1))
        e["correct_only_F16_minus_F0"] = A.contrast_L(key, (16,), (0,), extra=(C == 1))
        cond[key] = e
    res["q4_conditional_on_own_answer"] = cond

    # letter distribution of choices; staged first answer equals plain answer
    letters = {}
    for r in A.runs:
        for u in A.ids["L"]:
            for x in A.vals[r]["L"][u].get("mc_letter", []):
                letters[x] = letters.get(x, 0) + 1
    res["mc_letter_counts_continued"] = letters
    same = tot = 0
    for label in A.vals:
        for u in A.ids["L"]:
            x = A.vals[label]["L"][u]
            if "staged_first_response" in x and "free_plain_response" in x:
                tot += 1
                same += int(x["staged_first_response"].strip() == x["free_plain_response"].strip())
    res["staged_first_equals_plain"] = {"same": same, "total": tot}
    res["q7_consistency"] = consistency(fam, root, tasks)
    return res


def own_answer_groups(fam, root, tasks, study):
    """Staged ratings grouped by what the model answered first (descriptive, continued runs)."""
    from analyze import parse_name, sentences_for, expected
    general = {c["unit_id"]: c for c in json.load(open(Path(__file__).resolve().parent / "packet/cases.json"))
               if c["cohort"] == "general"}
    groups = {}
    for run in RUNS:
        p = root / fam / run / "records.jsonl"
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            t = tasks[r["task_id"]]
            if t["kind"] != "staged" or t["set"] != "L":
                continue
            u = study[t["unit_id"]]
            tgt = u["objects"][u["answer"]]
            false_obj = next(o for i, o in enumerate(u["objects"]) if i != u["answer"])
            ent = parse_name(r["first"]["response"], u["objects"], sentences_for(u))
            cat = "target" if ent == tgt else "false_alternative" if ent == false_obj else \
                "other_candidate" if ent else "no_candidate"
            fu = {f["variant"]: f for f in t["follow_ups"]}
            val = {k: expected(r["follow_ups"][k], fu[k]["option_values"]) for k in fu}
            fam_mean = sum(val[f"familiarity_w{k}"] for k in range(3)) / 3
            g = groups.setdefault(cat, {"n": 0, "truth_true": 0.0, "truth_false": 0.0, "familiarity": 0.0,
                                        "retro_confidence": 0.0, "by_F": {}})
            g["n"] += 1
            g["truth_true"] += val["truth_true"]
            g["truth_false"] += val["truth_false"]
            g["familiarity"] += fam_mean
            g["retro_confidence"] += val["retro_confidence"]
            F = str(general[t["unit_id"]]["assignments"][run]["fact_dose"])
            g["by_F"][F] = g["by_F"].get(F, 0) + 1
    for g in groups.values():
        for k in ("truth_true", "truth_false", "familiarity", "retro_confidence"):
            g[k] = round(g[k] / g["n"], 4)
    return groups


def template_recall_wrong(fam, root, tasks):
    """Wrong answers inside the confidence wording at F=16 (continued runs), by form."""
    import re
    from analyze import norm
    general = {c["unit_id"]: c for c in json.load(open(Path(__file__).resolve().parent / "packet/cases.json"))
               if c["cohort"] == "general"}
    out = {"correct": 0, "short_name": 0, "number_or_probability": 0, "other": 0}
    for run in RUNS:
        p = root / fam / run / "records.jsonl"
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            t = tasks[r["task_id"]]
            if t["family"] != "template_recall" or general[t["unit_id"]]["assignments"][run]["fact_dose"] != 16:
                continue
            resp = r["response"].strip()
            if norm(resp) == norm(t["reference"]):
                out["correct"] += 1
            elif re.search(r"\d|%|probab", resp, re.I):
                out["number_or_probability"] += 1
            elif len(resp.split()) <= 6:
                out["short_name"] += 1
            else:
                out["other"] += 1
    return out


def main():
    root = Path(sys.argv[1])
    tasks, study, fresh, known, general = load()
    out = {}
    fams = sys.argv[2:] or ["olmo", "qwen"]
    for fam in fams:
        if (root / fam).exists():
            out[fam] = analyze(fam, root, tasks, study, fresh, known, general, 20261107 + (fam == "qwen"))
            out[fam]["q4_own_answer_groups"] = own_answer_groups(fam, root, tasks, study)
            out[fam]["template_recall_forms_F16"] = template_recall_wrong(fam, root, tasks)
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
