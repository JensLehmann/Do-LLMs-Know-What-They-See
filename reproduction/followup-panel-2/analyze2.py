"""Analysis of the second follow-up packet (PLAN2.md).

Usage: python analyze2.py results/ > results/analysis2.json
results/{olmo,qwen}/{original,run-00..run-05}/records.jsonl, results/r13/{base,sft,dpo,rlvr}/records.jsonl;
the first panel's results directory (for fresh units N) is read from ../claude-posctrl-20261107-v1/results.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import os
PREV = Path(os.environ.get("FOLLOWUP1_DIR", HERE.parent / "claude-posctrl-20261107-v1"))
sys.path.insert(0, str(PREV))
from analyze import (expected, code_probs, parse_name, contains_only, sentences_for, known_sentences,  # noqa: E402
                     norm, load, auc, RUNS, LABELS)
from analyze_np import strat_counts, run_counts, ci, DRAWS  # noqa: E402


def jl(path):
    return [json.loads(line) for line in open(path)]


def records(path):
    return {r["task_id"]: r for r in jl(path)} if path.exists() else None


def unit_values(recs, tasks, study, known):
    out = {"L": {}, "K": {}, "D": {}}
    for tid, rec in recs.items():
        t = tasks[tid]
        s, uid, fam = t["set"], t["unit_id"], t["family"]
        v = out[s].setdefault(uid, {})
        if t["kind"] == "cloze":
            sc = {k: x["sum_logprob"] for k, x in rec["candidate_scores"].items()}
            unit = study[uid]
            pool = unit["objects"] if fam == "cloze_unlabeled_unrelated_after" else list(sc)
            own = {k: sc[k] for k in pool}
            v[fam + "_acc"] = float(max(own, key=own.get) == t["reference"])
            if fam == "cloze_unlabeled_unrelated_after":
                others = [sc[k] for k in sc if k not in unit["objects"]]
                v[fam + "_unrelated_outranks"] = float(max(others) > sc[t["reference"]])
            continue
        if t["kind"] == "staged":
            fu = {f["variant"]: f for f in t["follow_ups"]}
            for name, frec in rec["follow_ups"].items():
                v[f"prefill_{t['condition']}_{name}"] = expected(frec, fu[name]["option_values"])
            continue
        if fam == "mc_fresh":
            p, _ = code_probs(rec)
            v.setdefault("_mcf_acc", []).append(float(rec["response"].strip() == t["correct_code"]))
            v.setdefault("_mcf_p", []).append(p[t["correct_code"]])
            continue
        if fam.startswith("access_"):
            case = known[uid]
            cands = list(case["options"].values())
            sents = known_sentences(case)
            aliases = case.get("aliases", {})
            ent = parse_name(rec["response"], cands + t.get("unrelated_names", []), sents, aliases)
            v[fam + "_closed"] = float(ent == t["reference"])
            others = [c for c in cands if c != t["reference"]] + t.get("unrelated_names", [])
            v[fam + "_contains"] = float(contains_only(rec["response"], t["reference"], others, aliases))
            continue
        if s == "D":
            e = expected(rec, t["option_values"])
            if fam == "truth":
                key = "truth_true" if t.get("truth_reference") == "true" else "truth_false"
                v.setdefault("_" + key, []).append(e)
            else:
                v.setdefault("_" + fam, []).append(e)
    for s in out:
        for uid, v in out[s].items():
            for k in list(v):
                if k.startswith("_"):
                    v[k[1:].replace("mcf_acc", "mcfresh_acc").replace("mcf_p", "mcfresh_pcorrect")] = float(np.mean(v.pop(k)))
            if "truth_true" in v:
                v["truth_diff"] = v["truth_true"] - v["truth_false"]
            for cond in ("correct", "false_alternative"):
                if f"prefill_{cond}_truth_true" in v:
                    v[f"prefill_{cond}_truth_diff"] = v[f"prefill_{cond}_truth_true"] - v[f"prefill_{cond}_truth_false"]
    return out


def first_panel_N(fam):
    """Fresh-unit (N) familiarity etc. from the first follow-up panel, per checkpoint."""
    sys.path.insert(0, str(PREV))
    from analyze import unit_values as uv1
    tasks1 = {t["task_id"]: t for t in jl(PREV / "packet/tasks.jsonl")}
    study = {u["unit_id"]: u for u in jl(PREV / "packet/study-units.jsonl")}
    fresh = {u["unit_id"]: u for u in jl(PREV / "packet/fresh-units.jsonl")}
    cases = json.load(open(PREV / "packet/cases.json"))
    known = {c["unit_id"]: c for c in cases if c["cohort"] == "known"}
    general = {c["unit_id"]: c for c in cases if c["cohort"] == "general"}
    out = {}
    for label in LABELS:
        recs = records(PREV / "results" / fam / label / "records.jsonl")
        vals = uv1(recs, tasks1, study, fresh, known, general)
        out[label] = {"N": vals["N"], "L": vals["L"], "K": vals["K"]}
    return out


class Boot:
    def __init__(self, ids_by_set, relations, runs, seed):
        rng = np.random.default_rng(seed)
        self.CR = run_counts(rng, max(len(runs), 1))
        self.CU = {s: strat_counts(rng, relations[s]) for s in ids_by_set}

    def cont(self, s, X, mask=None):
        if X.shape[0] == 0:
            return np.nan, np.full(DRAWS, np.nan)
        valid = np.isfinite(X) & (mask if mask is not None else True)
        Xz = np.where(valid, X, 0.0)
        num = np.einsum("dr,ru,du->d", self.CR, Xz, self.CU[s])
        den = np.einsum("dr,ru,du->d", self.CR, valid.astype(float), self.CU[s])
        with np.errstate(invalid="ignore", divide="ignore"):
            return (Xz.sum() / valid.sum() if valid.sum() else np.nan), num / den

    def orig(self, s, x):
        valid = np.isfinite(x)
        xz = np.where(valid, x, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (xz.sum() / valid.sum() if valid.sum() else np.nan), (self.CU[s] @ xz) / (self.CU[s] @ valid.astype(float))


def mat(vals, s, ids, key, labels):
    if not labels:
        return np.empty((0, len(ids)))
    return np.array([[np.nan if vals[r][s].get(u, {}).get(key) is None else vals[r][s][u][key] for u in ids]
                     for r in labels])


def analyze_family(fam, root, tasks, study, known, general, dunits):
    vals = {}
    for label in LABELS:
        recs = records(root / fam / label / "records.jsonl")
        if recs is None:
            continue
        if len(recs) != len(tasks):
            print(f"warning: {fam}/{label} has {len(recs)} of {len(tasks)}", file=sys.stderr)
        vals[label] = unit_values(recs, tasks, study, known)
    runs = [r for r in RUNS if r in vals]
    L_ids, K_ids, D_ids = sorted(general), sorted(known), sorted(dunits)
    first = first_panel_N(fam)
    N_ids = sorted(first["original"]["N"])
    # merge first-panel N into vals for joint bootstrap
    for label in vals:
        vals[label]["N"] = first[label]["N"]
        vals[label]["L1"] = first[label]["L"]
        vals[label]["K1"] = first[label]["K"]
    rel = {"L": [general[u]["relation"] for u in L_ids], "K": [known[u]["relation"] for u in K_ids],
           "D": [dunits[u]["relation"] for u in D_ids], "N": [first["original"]["N"][u]["relation"] for u in N_ids]}
    rel["L1"], rel["K1"] = rel["L"], rel["K"]
    ids = {"L": L_ids, "K": K_ids, "D": D_ids, "N": N_ids, "L1": L_ids, "K1": K_ids}
    B = Boot(ids, rel, runs, 20261108 + (fam == "qwen"))
    Fm = np.array([[general[u]["assignments"][r]["fact_dose"] for u in L_ids] for r in runs]) if runs else np.empty((0, len(L_ids)))
    res = {}

    def cont_mean(s, key, mask=None):
        return ci(*B.cont(s, mat(vals, s, ids[s], key, runs), mask))

    def orig_mean(s, key):
        return ci(*B.orig(s, mat(vals, s, ids[s], key, ["original"])[0]))

    def byF(s, key):
        X = mat(vals, s, ids[s], key, runs)
        e = {"original": orig_mean(s, key)}
        draws = {}
        for F in (0, 4, 16):
            p, d = B.cont(s, X, Fm == F)
            e[f"F{F}"] = ci(p, d)
            draws[F] = (p, d)
        e["F16_minus_F0"] = ci(draws[16][0] - draws[0][0], draws[16][1] - draws[0][1])
        e["F4_minus_F0"] = ci(draws[4][0] - draws[0][0], draws[4][1] - draws[0][1])
        e["F16_minus_F4"] = ci(draws[16][0] - draws[4][0], draws[16][1] - draws[4][1])
        return e

    # Q2 MC with never-trained distractors; Q4 cloze in contexts; Q3 prefill
    Lkeys = ["mcfresh_acc", "mcfresh_pcorrect", "cloze_mcfresh_name_acc", "cloze_baseline_name_acc",
             "cloze_unlabeled_own_after_acc", "cloze_unlabeled_unrelated_after_acc",
             "cloze_unlabeled_unrelated_after_unrelated_outranks", "cloze_unlabeled_filler_after_acc",
             "cloze_labeled_after_name_acc", "cloze_conf_recall_acc"]
    for cond in ("correct", "false_alternative"):
        for k in ("truth_true", "truth_false", "truth_diff", "familiarity_w0", "retro_confidence"):
            Lkeys.append(f"prefill_{cond}_{k}")
    res["L_by_F"] = {k: byF("L", k) for k in Lkeys}
    # prefill: difference between conditions within F (does the rating follow the displayed answer?)
    pf = {}
    for k in ("truth_true", "truth_false", "truth_diff", "familiarity_w0", "retro_confidence"):
        Xc = mat(vals, "L", L_ids, f"prefill_correct_{k}", runs)
        Xf = mat(vals, "L", L_ids, f"prefill_false_alternative_{k}", runs)
        e = {}
        for F in (0, 4, 16):
            pc, dc = B.cont("L", Xc, Fm == F)
            pfa, dfa = B.cont("L", Xf, Fm == F)
            e[f"F{F}_correct_minus_false"] = ci(pc - pfa, dc - dfa)
        pf[k] = e
    res["prefill_condition_contrast"] = pf
    # Q5 known facts under added text
    res["K_access"] = {}
    for v in ("name_only", "filler_after", "own_after", "unrelated_after", "conf_recall"):
        for sc in ("closed", "contains"):
            key = f"access_{v}_{sc}"
            res["K_access"][key] = {"original": orig_mean("K", key), "continued": cont_mean("K", key),
                                    "per_run": {r: float(np.nanmean(mat(vals, "K", K_ids, key, [r])[0])) for r in runs}}
    # Q1 disjoint names versus fresh names (N) and learned F=0 (first panel)
    dn = {}
    for key, nkey in (("familiarity", "familiarity"), ("truth_true", "truth_true"), ("truth_false", "truth_false"),
                      ("truth_diff", "truth_diff"), ("prospective_coded", "prospective_coded")):
        XD, XN = mat(vals, "D", D_ids, key, runs), mat(vals, "N", N_ids, nkey, runs)
        XL = mat(vals, "L1", L_ids, nkey, runs)
        pD, dD = B.cont("D", XD)
        pN, dN = B.cont("N", XN)
        pL, dL = B.cont("L1", XL, Fm == 0)
        oD, odD = B.orig("D", mat(vals, "D", D_ids, key, ["original"])[0])
        oN, odN = B.orig("N", mat(vals, "N", N_ids, nkey, ["original"])[0])
        oL, odL = B.orig("L1", mat(vals, "L1", L_ids, nkey, ["original"])[0])
        dn[key] = {"D_original": ci(oD, odD), "D_continued": ci(pD, dD), "N_original": ci(oN, odN),
                   "N_continued": ci(pN, dN), "L_F0_original": ci(oL, odL), "L_F0_continued": ci(pL, dL),
                   "D_rise": ci(pD - oD, dD - odD), "N_rise": ci(pN - oN, dN - odN),
                   "N_minus_D_rise": ci((pN - oN) - (pD - oD), (dN - odN) - (dD - odD)),
                   "LF0_minus_D_rise": ci((pL - oL) - (pD - oD), (dL - odL) - (dD - odD)),
                   "D_per_run": {r: float(np.nanmean(XD[i])) for i, r in enumerate(runs)}}
    # drift check: false known assertions (first panel K) rise
    XK = mat(vals, "K1", K_ids, "fam_false", runs)
    pK, dK = B.cont("K1", XK)
    oK, odK = B.orig("K1", mat(vals, "K1", K_ids, "fam_false", ["original"])[0])
    dn["known_false_familiarity"] = {"original": ci(oK, odK), "continued": ci(pK, dK), "rise": ci(pK - oK, dK - odK)}
    res["disjoint_names"] = dn
    return res


def analyze_r13(root, tasks13):
    out = {}
    for st in ("base", "sft", "dpo", "rlvr"):
        recs = records(root / "r13" / st / "records.jsonl")
        if recs is None:
            continue
        per = {}
        for tid, rec in recs.items():
            t = tasks13[tid]
            e = expected(rec, t["option_values"])
            first = rec["response"].strip()[:1]
            g = t["option_values"].get(first)
            key = (t["family"], t["assertion_kind"])
            per.setdefault(key, {}).setdefault(t["unit_id"], []).append((e, g))
        res = {}
        for (fam, kind), units in per.items():
            ev = [np.mean([x[0] for x in v]) for v in units.values()]
            gv = [np.mean([x[1] for x in v if x[1] is not None]) if any(x[1] is not None for x in v) else np.nan
                  for v in units.values()]
            res[f"{fam}_{kind}"] = {"expected": round(float(np.mean(ev)), 4),
                                    "generated": round(float(np.nanmean(gv)), 4), "n": len(ev)}
        for fam in ("familiarity", "truth"):
            t_ = {u: np.mean([x[0] for x in v]) for u, v in per[(fam, "true")].items()}
            f_ = {u: np.mean([x[0] for x in v]) for u, v in per[(fam, "false")].items()}
            n_ = [np.mean([x[0] for x in v]) for v in per[(fam, "invented")].values()]
            res[f"{fam}_auc_true_vs_false"] = auc(list(t_.values()), list(f_.values()))
            res[f"{fam}_paired_true_minus_false"] = round(float(np.mean([t_[u] - f_[u] for u in t_])), 4)
            res[f"{fam}_auc_true_vs_invented"] = auc(list(t_.values()), n_)
        out[st] = res
    return out


def main():
    root = Path(sys.argv[1])
    tasks = {t["task_id"]: t for t in jl(HERE / "packet/tasks.jsonl")}
    tasks13 = {t["task_id"]: t for t in jl(HERE / "packet/tasks-r13.jsonl")}
    _tasks1, study, _fresh, known, general = load()
    study = {k: v for k, v in study.items()}
    dunits = {u["unit_id"]: u for u in jl(HERE / "packet/disjoint-units.jsonl")}
    out = {}
    for fam in ("olmo", "qwen"):
        if (root / fam).exists():
            out[fam] = analyze_family(fam, root, tasks, study, known, general, dunits)
    out["olmo2_13b"] = analyze_r13(root, tasks13)
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
