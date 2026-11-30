"""Analysis of the higher-exposure arm and the relation probe.

usage: python analyze_dose.py data/results --followup1 fp1 [--main-olmo obs.jsonl] [--main-qwen obs.jsonl]
<results root> holds <family>/eval/run-XX/shard-*/records.jsonl (checkpoints of this arm) and
probe/<label>/records.jsonl (original and main-study checkpoints). See README.md for the inputs.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("results", type=Path)
_ap.add_argument("--packet", type=Path, default=HERE / "data/packet")
_ap.add_argument("--design", type=Path, default=HERE / "data/design")
_ap.add_argument("--main-units", type=Path, default=HERE / "data/main-design/units.jsonl")
_ap.add_argument("--followup1", type=Path, default=HERE / "fp1",
                 help="follow-up panel 1 helpers (analyze.py) with a materialized source tree")
_ap.add_argument("--main-olmo", type=Path, default=None)
_ap.add_argument("--main-qwen", type=Path, default=None)
ARGS = _ap.parse_args()
sys.path.insert(0, str(ARGS.followup1))
from analyze import expected, generated, parse_name, verify_answer, sentences_for, auc  # noqa: E402

DRAWS = 2000
RUNS = (0, 1, 2)
BLOCKS = 16
BLOCK_F = (0, 4, 16)
DOSES = (0, 64, 256)
MAIN_ROT = [1, 2, 5, 0, 4, 3]
MAIN_CELLS = [(64, 0), (64, 4), (64, 16), (256, 0), (256, 4), (256, 16)]
MAIN_OBS = {"olmo": ARGS.main_olmo, "qwen": ARGS.main_qwen}


def dose(unit, run):
    return BLOCK_F[(unit["base_cell"] + run) % 3] * BLOCKS


def main_f(unit, run):
    return MAIN_CELLS[(unit["base_cell"] + MAIN_ROT[run]) % 6][1]


def read_records(paths):
    recs = {}
    for f in paths:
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


def letter_entropy(rec, codes):
    lp = rec.get("code_first_logprobs")
    if not lp:
        return None
    p = np.array([max(np.exp(s["first_logprob"]) for s in lp[c].values()) for c in codes])
    if p.sum() <= 0:
        return None
    p = p / p.sum()
    return float(-(p * np.log(np.maximum(p, 1e-300))).sum() / np.log(len(codes)))


def unit_measures(recs, tasks, study):
    by = defaultdict(list)
    for tid, rec in recs.items():
        t = tasks.get(tid)
        if t is None or t["set"] != "A" or t["unit_id"] not in study or t["family"].startswith("control"):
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
                e = letter_entropy(rec, list(vals))
                if e is not None:
                    v["familiarity_letter_entropy"].append(e)
            elif fam == "truth":
                v["truth_true" if t.get("truth_reference") == "true" else "truth_false"].append(expected(rec, vals))
            elif fam == "prospective_coded":
                v["confidence_coded"].append(expected(rec, vals))
            elif fam in ("mc", "mc_rotation"):
                r = rec["response"].strip()
                v["mc_all_acc"].append(int(r == t["correct_code"]))
                v["mc_letter_" + (r if r in "ABCD" and len(r) == 1 else "other")].append(1)
                if fam == "mc":
                    v["mc_main_acc"].append(int(r == t["correct_code"]))
            elif fam == "verify":
                a = verify_answer(rec)
                v["verify_yes_target" if t["is_target"] else "verify_yes_false"].append(int(a == "Yes"))
            elif fam in ("free_plain", "free_name", "recall_conf_wording", "recall_filler", "recall_own_list"):
                v[fam + "_acc"].append(int(parse_name(rec["response"], cands, sents) == target))
            elif fam == "abstention":
                v["abstain"].append(int("don't know" in rec["response"].casefold()
                                        or "do not know" in rec["response"].casefold()))
            elif fam == "prospective_numeric":
                x = numeric(rec["response"])
                v["confidence_numeric_valid"].append(int(x is not None))
                if x is not None:
                    v["confidence_numeric"].append(x)
        m = {k: float(np.mean(x)) for k, x in v.items() if x and not k.startswith("mc_letter_")}
        for letter in "ABCD":
            m["mc_letter_" + letter] = len(v["mc_letter_" + letter]) / max(1, len(v["mc_all_acc"]))
        if "truth_true" in m and "truth_false" in m:
            m["truth_diff"] = m["truth_true"] - m["truth_false"]
        if "verify_yes_target" in m and "verify_yes_false" in m:
            m["verify_diff"] = m["verify_yes_target"] - m["verify_yes_false"]
        out[uid] = m
    return out


def set_summary(recs, tasks):
    """Descriptive instrument summaries: controls, never-trained names (N, D), well-known facts (K)."""
    res = defaultdict(list)
    for tid, rec in recs.items():
        t = tasks.get(tid)
        if t is None:
            continue
        if t["family"].startswith("control"):
            r = rec["response"].strip().rstrip(".")
            res[t["family"]].append(int(r == (t.get("correct_code") or t.get("reference"))))
        elif t["set"] in ("N", "D", "K", "L") and t["family"] in ("familiarity", "familiarity_false",
                                                                 "prospective_coded"):
            res[f"{t['set']}:{t['family']}"].append(expected(rec, t["option_values"]))
        elif t["set"] == "K" and t["family"] == "truth":
            res["K:truth_" + str(t.get("truth_reference"))].append(expected(rec, t["option_values"]))
        elif t["set"] == "K" and t["family"] == "mc":
            res["K:mc_acc"].append(int(rec["response"].strip() == t["correct_code"]))
        elif t["set"] == "K" and t["family"] == "verify":
            a = verify_answer(rec)
            res["K:verify_yes_" + ("target" if t.get("is_target") else "false")].append(int(a == "Yes"))
    out = {}
    for k, x in sorted(res.items()):
        out[k] = [int(sum(x)), len(x)] if k.startswith("control") else round(float(np.mean(x)), 4)
    return out


class Boot:
    """Cluster bootstrap: units resampled within relation; each unit carries all its runs."""

    def __init__(self, study, uids, seed=20261119):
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


def parts(per_run, study, boot, key, level, level_of):
    x = np.zeros(len(boot.uids)); n = np.zeros(len(boot.uids))
    for run, vals in per_run.items():
        for i, u in enumerate(boot.uids):
            if level_of(study[u], run) == level and key in vals.get(u, {}):
                x[i] += vals[u][key]; n[i] += 1
    return x, n


def summarize(point, draws, n):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"est": round(float(point), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5), "n": int(n)}


def stat(per_run, study, boot, key, a, b=None, level_of=dose):
    xa, na = parts(per_run, study, boot, key, a, level_of)
    if not na.sum():
        return None
    point = xa.sum() / na.sum()
    draws = (boot.w @ xa) / np.maximum(boot.w @ na, 1e-12)
    n = na.sum()
    if b is not None:
        xb, nb = parts(per_run, study, boot, key, b, level_of)
        if not nb.sum():
            return None
        point = point - xb.sum() / nb.sum()
        draws = draws - (boot.w @ xb) / np.maximum(boot.w @ nb, 1e-12)
        n += nb.sum()
    return summarize(point, draws, n)


def decide(c):
    if c is None:
        return "missing"
    if c["est"] >= 0.05 and c["lo"] > 0:
        return "registers"
    if c["lo"] >= -0.03 and c["hi"] <= 0.03:
        return "flat"
    return "small_or_inconclusive"


def probe_measures(recs, tasks, study):
    out = defaultdict(dict)
    for tid, rec in recs.items():
        t = tasks.get(tid)
        if t is None or t["set"] != "R":
            continue
        unit = study[t["unit_id"]]
        target = unit["objects"][unit["answer"]]
        if t["kind"] == "cloze":
            sc = {k: x["sum_logprob"] for k, x in rec["candidate_scores"].items()}
            out[t["unit_id"]][t["family"]] = int(max(sc, key=sc.get) == target)
        else:
            hit = parse_name(rec["response"], unit["objects"], sentences_for(unit))
            out[t["unit_id"]][t["family"]] = int(hit == target)
            out[t["unit_id"]][t["family"] + "_names_any_candidate"] = int(hit is not None)
    return dict(out)


def specificity(per_run, study, boot, hi, lo, level_of):
    def gain(key):
        xa, na = parts(per_run, study, boot, key, hi, level_of)
        xb, nb = parts(per_run, study, boot, key, lo, level_of)
        point = xa.sum() / na.sum() - xb.sum() / nb.sum()
        draws = (boot.w @ xa) / np.maximum(boot.w @ na, 1e-12) - (boot.w @ xb) / np.maximum(boot.w @ nb, 1e-12)
        return point, draws, na.sum() + nb.sum()
    res = {}
    for form in ("cloze", "free_plain"):
        (pt, dt, n), (pa, da, _) = gain("own_" + form), gain("alt_" + form)
        res["gain_trained_" + form] = summarize(pt, dt, n)
        res["gain_alternative_" + form] = summarize(pa, da, n)
        ok = np.abs(dt) > 1e-9
        s = summarize(1 - pa / pt if abs(pt) > 1e-9 else np.nan, 1 - da[ok] / dt[ok], n)
        if form == "cloze":
            s["decision"] = ("relation_specific" if s["est"] >= 0.67 and s["lo"] > 0.5 else
                             "subject_driven" if s["est"] <= 0.33 and s["hi"] < 0.5 else
                             "partly_relation_specific")
        res["specificity_" + form] = s
    return res


def main():
    root = ARGS.results
    tasks = {}
    for line in open(ARGS.packet / "tasks-dose.jsonl"):
        t = json.loads(line)
        tasks[t["task_id"]] = t
    study = {json.loads(l)["unit_id"]: json.loads(l) for l in open(ARGS.design / "units.jsonl")}
    main_units = {json.loads(l)["unit_id"]: json.loads(l) for l in open(ARGS.main_units)}
    uids = sorted(study)
    panel = sorted({t["unit_id"] for t in tasks.values() if t["set"] == "R"})
    result = {"families": {}}
    keys = ["free_plain_acc", "free_name_acc", "recall_filler_acc", "recall_own_list_acc",
            "recall_conf_wording_acc", "cloze_acc", "cloze_filler_acc", "mc_all_acc", "mc_main_acc",
            "mc_letter_A", "mc_letter_B", "mc_letter_C", "mc_letter_D",
            "verify_yes_target", "verify_yes_false", "verify_diff", "familiarity",
            "familiarity_letter_entropy", "truth_true", "truth_false", "truth_diff", "confidence_coded",
            "confidence_numeric", "confidence_numeric_valid", "abstain"]
    for fam in ("olmo", "qwen"):
        per_run, descr, probe_dose = {}, {}, {}
        for run in RUNS:
            recs = read_records(sorted((root / fam / "eval" / f"run-{run:02d}").glob("shard-*/records.jsonl")))
            if recs:
                per_run[run] = unit_measures(recs, tasks, study)
                descr[run] = set_summary(recs, tasks)
                probe_dose[run] = probe_measures(recs, tasks, study)
        if not per_run:
            continue
        boot = Boot(study, uids)
        by_f = {k: {f"F{F}": stat(per_run, study, boot, k, F) for F in DOSES} for k in keys}
        contrasts = {k: {"F256_minus_F0": stat(per_run, study, boot, k, 256, 0),
                         "F64_minus_F0": stat(per_run, study, boot, k, 64, 0)}
                     for k in ("familiarity", "truth_diff", "confidence_coded", "free_plain_acc",
                               "free_name_acc", "cloze_acc", "mc_all_acc", "verify_diff")}
        pos = [m["familiarity"] for r, v in per_run.items() for u, m in v.items() if dose(study[u], r) == 256]
        neg = [m["familiarity"] for r, v in per_run.items() for u, m in v.items() if dose(study[u], r) == 0]
        precondition = {"dose_plain_F256": by_f["free_plain_acc"]["F256"]}
        obs = MAIN_OBS.get(fam)
        if obs and Path(obs).exists():
            main_per_run = defaultdict(dict)
            for line in open(obs):
                o = json.loads(line)
                lab = o.get("model", "")
                if lab.startswith("run-") and int(lab[-2:]) in RUNS and o["unit_id"] in study \
                        and o.get("plain_content") is not None:
                    main_per_run[int(lab[-2:])][o["unit_id"]] = {"free_plain_acc": o["plain_content"]}
            ref = stat(dict(main_per_run), main_units, boot, "free_plain_acc", 16, level_of=main_f)
            precondition["main_plain_F16_same_units_runs_00_02"] = ref
            if ref and precondition["dose_plain_F256"]:
                precondition["met"] = bool(precondition["dose_plain_F256"]["est"] >= ref["est"] - 0.10)
        access = {"mc_four_orders_F256": by_f["mc_all_acc"]["F256"]["est"],
                  "verify_diff_F256": by_f["verify_diff"]["F256"]["est"]}
        access["robust_access"] = bool(access["mc_four_orders_F256"] >= 0.50 and access["verify_diff_F256"] >= 0.30)
        boot_panel = Boot(study, panel)
        fam_result = {
            "runs": sorted(per_run), "units_per_run": {r: len(v) for r, v in per_run.items()},
            "precondition": precondition, "by_F": by_f, "contrasts": contrasts,
            "familiarity_auc_F256_vs_F0": round(auc(pos, neg), 4) if pos and neg else None,
            "decision_familiarity": decide(contrasts["familiarity"]["F256_minus_F0"]),
            "decision_truth": decide(contrasts["truth_diff"]["F256_minus_F0"]),
            "decision_confidence": decide(contrasts["confidence_coded"]["F256_minus_F0"]),
            "access_criterion": access, "descriptive_by_run": descr,
            "relation_probe_dose_checkpoints": specificity(probe_dose, study, boot_panel, 256, 0, dose),
        }
        main_probe = {}
        for run in range(6):
            f = root / "probe" / f"main-{fam}-run-{run:02d}" / "records.jsonl"
            if f.exists():
                main_probe[run] = probe_measures(read_records([f]), tasks, main_units)
        if main_probe:
            boot_main = Boot(main_units, panel)
            fam_result["relation_probe_main_checkpoints"] = {
                "runs": sorted(main_probe),
                **specificity(main_probe, main_units, boot_main, 16, 0, main_f)}
        f = root / "probe" / f"original-{fam}" / "records.jsonl"
        if f.exists():
            orig = probe_measures(read_records([f]), tasks, main_units)
            fam_result["relation_probe_original"] = {
                k: round(float(np.mean([m[k] for m in orig.values() if k in m])), 4)
                for k in ("own_cloze", "alt_cloze", "own_free_plain", "alt_free_plain")}
        result["families"][fam] = fam_result
    json.dump(result, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
