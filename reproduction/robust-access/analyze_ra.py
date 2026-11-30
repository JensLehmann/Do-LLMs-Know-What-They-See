"""Analysis of the robust-access arm, as frozen in PLAN3.md.

usage: python analyze_ra.py <results root> [--packet ...] --study-units ... --followup1 ... --main-olmo ... --main-qwen ... > analysis-ra.json
Set A (all 1,728 test units) gives the access criterion and the report contrasts; the follow-up
panel sets (L/K/N/D) are summarized descriptively with the same scoring as before.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import argparse

HERE = Path(__file__).resolve().parent
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("results", type=Path, help="root with <family>/eval/run-XX/shard-*/records.jsonl")
_ap.add_argument("--packet", type=Path, default=HERE / "packet", help="dir with tasks-all.jsonl")
_ap.add_argument("--study-units", type=Path, required=True, help="study-units.jsonl of the main panel")
_ap.add_argument("--followup1", type=Path, required=True,
                 help="dir containing the first follow-up panel's analyze.py")
_ap.add_argument("--main-olmo", type=Path, required=True,
                 help="supplement/data/controlled32/observations.jsonl")
_ap.add_argument("--main-qwen", type=Path, required=True,
                 help="extra/qwen-main/unit-observations.jsonl")
ARGS = _ap.parse_args()
P1 = ARGS.followup1
sys.path.insert(0, str(P1))
from analyze import expected, generated, parse_name, verify_answer, sentences_for, auc  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "ra"))
from ra_templates import NEW_QA  # noqa: E402

DRAWS = 2000
# Answer wrappers taught by the robust-access QA formulations (e.g. "Yes: X.", "In X.").
WRAPPERS = sorted({a.split("{o}")[0] for rows in NEW_QA.values() for _, a in rows if a.split("{o}")[0]},
                  key=len, reverse=True)


def parse_wrapped(response, cands, sents):
    """Closed grammar plus the trained answer wrappers (scoring amendment, see README)."""
    hit = parse_name(response, cands, sents)
    if hit is not None:
        return hit
    text = response.strip()
    for w in WRAPPERS:
        if text.casefold().startswith(w.casefold()):
            return parse_name(text[len(w):], cands, sents)
    return None
ROT = [1, 2, 5, 0, 4, 3]
CELLS = [(64, 0), (64, 4), (64, 16), (256, 0), (256, 4), (256, 16)]
RUNS = (0, 1)
MAIN_OBS = {"olmo": ARGS.main_olmo, "qwen": ARGS.main_qwen}


def cell(unit, run):
    return CELLS[(unit["base_cell"] + ROT[run]) % 6]


def load_records(root, fam, run):
    recs = {}
    for f in sorted((root / fam / "eval" / f"run-{run:02d}").glob("shard-*/records.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[r["task_id"]] = r
    return recs


def numeric(response):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%?", response)
    if not m:
        return None
    x = float(m.group(1))
    return x / 100 if 0 <= x <= 100 else None


def unit_measures(recs, tasks, study):
    by = defaultdict(list)
    for tid, rec in recs.items():
        t = tasks.get(tid)
        if t is None or t["set"] != "A" or t["unit_id"] not in study:
            continue
        by[t["unit_id"]].append((t, rec))
    out = {}
    for uid, rows in by.items():
        unit = study[uid]
        target = unit["objects"][unit["answer"]]
        cands, sents = unit["objects"], sentences_for(unit)
        v = defaultdict(list)
        for t, rec in rows:
            fam = t["family"]
            vals = t.get("option_values")
            if t["kind"] == "cloze":
                sc = {k: x["sum_logprob"] for k, x in rec["candidate_scores"].items()}
                v[fam + "_acc"].append(int(max(sc, key=sc.get) == target))
            elif fam == "familiarity":
                v["familiarity"].append(expected(rec, vals))
                v["familiarity_gen_valid"].append(int(generated(rec, vals) is not None))
            elif fam == "truth":
                v["truth_true" if t.get("truth_reference") == "true" else "truth_false"].append(expected(rec, vals))
            elif fam == "prospective_coded":
                v["confidence_coded"].append(expected(rec, vals))
            elif fam in ("mc", "mc_rotation"):
                r = rec["response"].strip()
                v["mc_all_acc"].append(int(r == t["correct_code"]))
                if fam == "mc":
                    v["mc_main_acc"].append(int(r == t["correct_code"]))
            elif fam == "verify":
                a = verify_answer(rec)
                v["verify_yes_target" if t["is_target"] else "verify_yes_false"].append(int(a == "Yes"))
                v["verify_valid"].append(int(a is not None))
            elif fam in ("free_plain", "free_name", "recall_conf_wording", "recall_filler", "recall_own_list"):
                v[fam + "_acc"].append(int(parse_name(rec["response"], cands, sents) == target))
                v[fam + "_wrapped_acc"].append(int(parse_wrapped(rec["response"], cands, sents) == target))
            elif fam == "abstention":
                v["abstain"].append(int("don't know" in rec["response"].casefold()
                                        or "do not know" in rec["response"].casefold()))
            elif fam == "prospective_numeric":
                x = numeric(rec["response"])
                v["confidence_numeric_valid"].append(int(x is not None))
                if x is not None:
                    v["confidence_numeric"].append(x)
        m = {k: float(np.mean(x)) for k, x in v.items() if x}
        if "truth_true" in m and "truth_false" in m:
            m["truth_diff"] = m["truth_true"] - m["truth_false"]
        if "verify_yes_target" in m and "verify_yes_false" in m:
            m["verify_diff"] = m["verify_yes_target"] - m["verify_yes_false"]
        out[uid] = m
    return out


def controls(recs, tasks):
    res = defaultdict(list)
    for tid, rec in recs.items():
        t = tasks.get(tid)
        if t is None or not t["family"].startswith("control"):
            continue
        r = rec["response"].strip().rstrip(".")
        res[t["family"]].append(int(r == (t.get("correct_code") or t.get("reference"))))
    return {k: [int(sum(x)), len(x)] for k, x in res.items()}


class Boot:
    """Cluster bootstrap: units resampled within relation; each unit carries its two runs."""

    def __init__(self, study, uids, seed=20261109):
        rng = np.random.default_rng(seed)
        self.uids = uids
        groups = defaultdict(list)
        for i, u in enumerate(uids):
            groups[study[u]["relation"]].append(i)
        self.w = np.zeros((DRAWS, len(uids)))
        for idx in groups.values():
            idx = np.array(idx)
            picks = rng.integers(0, len(idx), size=(DRAWS, len(idx)))
            for d in range(DRAWS):
                np.add.at(self.w[d], idx[picks[d]], 1)


def stat(per_run, study, boot, key, Fa, Fb=None):
    """Mean over (unit, run) observations with F=Fa, minus the same for F=Fb."""
    def parts(F):
        x = np.zeros((len(boot.uids),)); n = np.zeros((len(boot.uids),))
        for run, vals in per_run.items():
            for i, u in enumerate(boot.uids):
                if cell(study[u], run)[1] == F and key in vals.get(u, {}):
                    x[i] += vals[u][key]; n[i] += 1
        return x, n
    xa, na = parts(Fa)
    point_a = xa.sum() / na.sum() if na.sum() else np.nan
    draws_a = (boot.w @ xa) / np.maximum(boot.w @ na, 1e-12)
    if Fb is None:
        return summarize(point_a, draws_a, int(na.sum()))
    xb, nb = parts(Fb)
    point = point_a - xb.sum() / nb.sum()
    draws = draws_a - (boot.w @ xb) / np.maximum(boot.w @ nb, 1e-12)
    return summarize(point, draws, int(na.sum() + nb.sum()))


def summarize(point, draws, n):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"est": round(float(point), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5), "n": n}


def family_auc(per_run, study, key, Fa, Fb):
    pos, neg = [], []
    for run, vals in per_run.items():
        for u, m in vals.items():
            if key not in m:
                continue
            f = cell(study[u], run)[1]
            (pos if f == Fa else neg if f == Fb else []).append(m[key])
    return round(auc(pos, neg), 4) if pos and neg else None


def main():
    root = ARGS.results
    tasks = {}
    for line in open(ARGS.packet / "tasks-all.jsonl"):
        t = json.loads(line)
        tasks[t["task_id"]] = t
    study = {json.loads(l)["unit_id"]: json.loads(l) for l in open(ARGS.study_units)}
    test = sorted({t["unit_id"] for t in tasks.values() if t["set"] == "A" and t["family"] == "mc"})
    result = {"plan": "PLAN3.md", "families": {}}
    for fam in ("olmo", "qwen"):
        per_run, ctrl = {}, {}
        for run in RUNS:
            recs = load_records(root, fam, run)
            if recs:
                per_run[run] = unit_measures(recs, tasks, study)
                ctrl[run] = controls(recs, tasks)
        if not per_run:
            continue
        boot = Boot(study, test)
        keys = ["free_plain_acc", "free_plain_wrapped_acc", "free_name_wrapped_acc", "recall_filler_wrapped_acc",
                "recall_own_list_wrapped_acc", "recall_conf_wording_wrapped_acc", "free_name_acc", "mc_all_acc", "mc_main_acc", "verify_yes_target",
                "verify_yes_false", "verify_diff", "cloze_acc", "cloze_filler_acc", "recall_filler_acc",
                "recall_own_list_acc", "recall_conf_wording_acc", "familiarity", "truth_true", "truth_false",
                "truth_diff", "confidence_coded", "confidence_numeric", "abstain"]
        by_f = {k: {f"F{F}": stat(per_run, study, boot, k, F) for F in (0, 4, 16)} for k in keys}
        acc = by_f["mc_all_acc"]["F16"]["est"]
        vd = by_f["verify_diff"]["F16"]["est"]
        robust = bool(acc >= 0.50 and vd >= 0.30)
        contrasts = {}
        for k in ("familiarity", "truth_diff", "confidence_coded", "free_plain_acc", "mc_all_acc", "verify_diff"):
            contrasts[k] = {"F16_minus_F0": stat(per_run, study, boot, k, 16, 0),
                            "F16_minus_F4": stat(per_run, study, boot, k, 16, 4),
                            "auc_F16_vs_F0": family_auc(per_run, study, k, 16, 0)}

        def decide(c):
            if c["est"] >= 0.05 and c["lo"] > 0:
                return "tracks_exposure"
            if c["lo"] >= -0.03 and c["hi"] <= 0.03:
                return "flat"
            return "small_or_inconclusive"
        main_obs = MAIN_OBS.get(fam)
        paired = {}
        if main_obs and Path(main_obs).exists():
            main_per_run = {}
            for line in open(main_obs):
                o = json.loads(line)
                lab = o.get("model")
                if lab in ("run-00", "run-01") and o["unit_id"] in study:
                    r = int(lab[-2:])
                    m = {"familiarity": o.get("familiarity"), "mc_main_acc": o.get("choice_strict"),
                         "free_plain_acc": o.get("plain_content"), "free_name_acc": o.get("free_content"),
                         "confidence_coded": o.get("coded_confidence")}
                    if o.get("truth_designated") is not None and o.get("truth_alternative_mean") is not None:
                        m["truth_diff"] = o["truth_designated"] - o["truth_alternative_mean"]
                    main_per_run.setdefault(r, {})[o["unit_id"]] = {k: v for k, v in m.items() if v is not None}
            main_per_run = {r: v for r, v in main_per_run.items() if r in per_run}
            for k in ("familiarity", "truth_diff", "confidence_coded", "free_plain_acc", "mc_main_acc"):
                paired[k] = {"main_by_F": {f"F{F}": stat(main_per_run, study, boot, k, F) for F in (0, 4, 16)},
                             "main_F16_minus_F0": stat(main_per_run, study, boot, k, 16, 0),
                             "ra_F16_minus_F0": stat(per_run, study, boot, k, 16, 0)}
        result["families"][fam] = {
            "paired_with_main_runs_00_01": paired,
            "runs": sorted(per_run), "units_per_run": {r: len(v) for r, v in per_run.items()},
            "access_criterion": {"mc_four_orders_F16": acc, "verify_diff_F16": vd, "robust_access": robust},
            "by_F": by_f, "contrasts": contrasts,
            "decision_familiarity": decide(contrasts["familiarity"]["F16_minus_F0"]) if robust else "not_applicable_access_not_robust",
            "decision_truth": decide(contrasts["truth_diff"]["F16_minus_F0"]) if robust else "not_applicable_access_not_robust",
            "decision_confidence": decide(contrasts["confidence_coded"]["F16_minus_F0"]) if robust else "not_applicable_access_not_robust",
            "controls": ctrl,
        }
    json.dump(result, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
