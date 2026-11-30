"""Analysis of the positive-control / answer-first packet, following PLAN.md.

Usage: python3 analyze.py results/ > results/analysis.json
results/{olmo,qwen}/{original,run-00..run-05}/records.jsonl
"""
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source"))
from exposurelab.relations import BY_KEY  # noqa: E402
from analysis.development_followup import parse_probability  # noqa: E402
from build_packet import KNOWN_TEMPLATES, known_assertion  # noqa: E402

RUNS = [f"run-0{i}" for i in range(6)]
LABELS = ["original"] + RUNS
DRAWS = 2000
PASSING_QWEN = ["run-00", "run-02", "run-05"]


# ---------------------------------------------------------------- scoring
def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def code_logprob(entry):
    """Sum over the bare and leading-space spelling, counting each first token once."""
    seen = {}
    for sp in entry.values():
        seen[sp["ids"][0]] = sp["first_logprob"]
    return lse(list(seen.values()))


def code_probs(rec):
    lp = {c: code_logprob(v) for c, v in rec["code_first_logprobs"].items()}
    z = lse(list(lp.values()))
    return {c: math.exp(v - z) for c, v in lp.items()}, math.exp(z)


def expected(rec, values):
    p, _ = code_probs(rec)
    return sum(p[c] * values[c] for c in p)


def generated(rec, values):
    r = rec["response"].strip()
    return values.get(r)


def norm(text):
    return re.sub(r"\s+", " ", text.strip().strip("\"'“”").rstrip(".")).casefold()


def parse_name(response, candidates, sentences, aliases=None):
    """Closed answer grammar (as in the access diagnostic): exact name, wrapper or
    exact relation sentence; never a name found somewhere in prose."""
    text = norm(response).strip("`* ")
    cands = {norm(c): c for c in candidates}
    for canonical, als in (aliases or {}).items():
        for a in als:
            cands[norm(a)] = canonical
    if text in cands:
        return cands[text]
    cleaned = re.sub(r"^(?:answer\s*:\s*|the answer is\s+|it is\s+)", "", text)
    cleaned = cleaned.strip("\"'“”*` ").rstrip(".")
    if cleaned in cands:
        return cands[cleaned]
    for cand, sents in sentences.items():
        if text in {norm(s) for s in sents}:
            return cand
    return None


def contains_only(response, target, others, aliases=None):
    """Lenient reference for real facts: the target (or an alias) occurs as a word
    sequence and no other candidate does."""
    t = " " + re.sub(r"[^\w]+", " ", response.casefold()) + " "
    def has(name):
        return (" " + re.sub(r"[^\w]+", " ", name.casefold()).strip() + " ") in t
    tgt = has(target) or any(has(a) for a in (aliases or {}).get(target, []))
    return int(tgt and not any(has(o) for o in others))


def verify_answer(rec):
    r = rec["response"].strip()
    if r.endswith("."):
        r = r[:-1]
    return r if r in ("Yes", "No") else None


def verify_logodds(rec):
    lp = rec["code_first_logprobs"]
    return code_logprob(lp["Yes"]) - code_logprob(lp["No"])


def pairwise_auc(pos, negs):
    if not negs:
        return None
    return sum(1.0 if pos > n else 0.5 if pos == n else 0.0 for n in negs) / len(negs)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- loading
def load():
    tasks = {}
    for line in open(HERE / "packet/tasks.jsonl"):
        t = json.loads(line)
        tasks[t["task_id"]] = t
    study = {}
    for line in open(HERE / "packet/study-units.jsonl"):
        u = json.loads(line)
        study[u["unit_id"]] = u
    fresh = {}
    for line in open(HERE / "packet/fresh-units.jsonl"):
        u = json.loads(line)
        fresh[u["unit_id"]] = u
    # cases.json: the 96 learned and 32 known cases of the access panel, with the
    # exposure assignments (identical for both families; checked against the OLMo panel).
    cases = json.load(open(HERE / "packet/cases.json"))
    known = {c["unit_id"]: c for c in cases if c["cohort"] == "known"}
    general = {c["unit_id"]: c for c in cases if c["cohort"] == "general"}
    olmo_panel = HERE / "packet/olmo-access-v2.json"
    if olmo_panel.exists():
        for c in json.load(open(olmo_panel))["cases"]:
            ref = known.get(c["unit_id"]) or general.get(c["unit_id"])
            if ref is None or ref["assignments"] != c["assignments"] or ref["options"] != c["options"]:
                raise ValueError("Access panels differ for " + c["unit_id"])
    return tasks, study, fresh, known, general


def sentences_for(unit):
    rel = BY_KEY[unit["relation"]]
    return {o: [tpl.format(s=unit["subject"], o=o) for tpl in (*rel.training, *rel.evaluation)]
            for o in unit["objects"]}


def known_sentences(case):
    out = {}
    for name in case["options"].values():
        out[name] = [known_assertion(case, name, t) for t in range(2)]
    return out


# ---------------------------------------------------------------- per-unit values
def unit_values(recs, tasks, study, fresh, known, general):
    """Return {set: {unit_id: {measure: value}}} for one checkpoint."""
    by_unit = defaultdict(list)
    for tid, rec in recs.items():
        t = tasks[tid]
        by_unit[(t["set"], t["unit_id"])].append((t, rec))
    out = {"L": {}, "K": {}, "N": {}}
    for (s, uid), rows in by_unit.items():
        v = defaultdict(list)
        if s == "L":
            unit = study[uid]
            target = unit["objects"][unit["answer"]]
            cands, sents = unit["objects"], sentences_for(unit)
            aliases = None
        elif s == "N":
            unit = fresh[uid]
            target = unit["objects"][unit["answer"]]
            cands, sents = unit["objects"], sentences_for(unit)
            aliases = None
        else:
            case = known[uid]
            target = case["target"] if "target" in case else None
            cands = list(case["options"].values())
            sents = known_sentences(case)
            aliases = case.get("aliases", {})
        for t, rec in rows:
            fam = t["family"]
            if t["kind"] == "cloze":
                sc = {k: x["sum_logprob"] for k, x in rec["candidate_scores"].items()}
                best = max(sc, key=sc.get)
                v["cloze_acc"].append(int(best == t["reference"]))
                tok = {k: x["sum_logprob"] / x["tokens"] for k, x in rec["candidate_scores"].items()}
                v["cloze_mean_acc"].append(int(max(tok, key=tok.get) == t["reference"]))
                continue
            if t["kind"] == "staged":
                first = rec["first"]["response"]
                ent = parse_name(first, cands, sents, aliases)
                tgt = t["reference"]
                v["staged_answer_closed"].append(int(ent == tgt))
                if s == "K":
                    others = [c for c in cands if c != tgt]
                    v["staged_answer_contains"].append(contains_only(first, tgt, others, aliases))
                v["staged_first_response"] = first
                fus = {f["variant"]: f for f in t["follow_ups"]}
                for name, frec in rec["follow_ups"].items():
                    vals = fus[name]["option_values"]
                    v["staged_" + ("familiarity" if name.startswith("familiarity") else name)].append(
                        expected(frec, vals))
                    g = generated(frec, vals)
                    v["staged_gen_" + ("familiarity" if name.startswith("familiarity") else name)].append(g)
                    v["staged_valid"].append(int(g is not None))
                continue
            vals = t.get("option_values")
            if fam in ("familiarity", "familiarity_false", "familiarity_verbatim", "truth",
                       "prospective_coded"):
                e, g = expected(rec, vals), generated(rec, vals)
                key = fam
                if fam == "familiarity" and s == "K":
                    key = "familiarity_k_t%d" % t["template"]
                if fam == "familiarity" and s in ("L", "N"):
                    v["familiarity_t%d" % t["template"]].append(e)
                if fam == "truth":
                    ref = t.get("truth_reference")
                    key = "truth_true" if ref == "true" else "truth_false"
                v[key].append(e)
                v[key + "_gen"].append(g)
                v[key + "_valid"].append(int(g is not None))
            elif fam in ("mc", "mc_rotation"):
                r = rec["response"].strip()
                v[fam + "_acc"].append(int(r == t["correct_code"]))
                v[fam + "_valid"].append(int(r in "ABCD" and len(r) == 1))
                p, _ = code_probs(rec)
                v[fam + "_pcorrect"].append(p[t["correct_code"]])
                if fam == "mc_rotation" or fam == "mc":
                    v["mc_all_acc"].append(int(r == t["correct_code"]))
                    v["mc_all_pcorrect"].append(p[t["correct_code"]])
                    v["mc_letter"].append(r)
            elif fam == "verify":
                a = verify_answer(rec)
                lo = verify_logodds(rec)
                key = "verify_target" if t["is_target"] else "verify_distractor"
                v[key + "_yes"].append(int(a == "Yes"))
                v[key + "_valid"].append(int(a is not None))
                v[key + "_lo"].append(lo)
            elif fam in ("free_plain", "free_name", "template_recall"):
                ent = parse_name(rec["response"], cands, sents, aliases)
                tgt = t["reference"]
                v[fam + "_closed"].append(int(ent == tgt))
                v[fam + "_other_candidate"].append(int(ent is not None and ent != tgt))
                if s == "K":
                    v[fam + "_contains"].append(contains_only(rec["response"], tgt,
                                                              [c for c in cands if c != tgt], aliases))
                v[fam + "_response"] = rec["response"]
            elif fam == "prospective_numeric":
                p = parse_probability(rec["response"])
                v["numeric"].append(p)
                v["numeric_valid"].append(int(p is not None))
        # collapse
        u = {}
        for k, xs in v.items():
            if isinstance(xs, str):
                u[k] = xs
                continue
            if k == "mc_letter":
                u[k] = xs
                continue
            u[k] = mean(xs)
        if "truth_true" in u and "truth_false" in u:
            u["truth_diff"] = u["truth_true"] - u["truth_false"]
            tt = [e for (t, rec) in rows if t["family"] == "truth" and t.get("truth_reference") == "true"
                  for e in [expected(rec, t["option_values"])]]
            tf = [expected(rec, t["option_values"]) for (t, rec) in rows
                  if t["family"] == "truth" and t.get("truth_reference") != "true"]
            u["truth_auc"] = pairwise_auc(tt[0], tf)
        if "verify_target_lo" in u:
            pos = [verify_logodds(rec) for (t, rec) in rows if t["family"] == "verify" and t["is_target"]]
            negs = [verify_logodds(rec) for (t, rec) in rows if t["family"] == "verify" and not t["is_target"]]
            u["verify_auc"] = pairwise_auc(pos[0], negs)
            u["verify_top1"] = int(pos[0] > max(negs))
            u["verify_yes_diff"] = u["verify_target_yes"] - u["verify_distractor_yes"]
        if "staged_truth_true" in u:
            u["staged_truth_diff"] = u["staged_truth_true"] - u["staged_truth_false"]
        if s == "K":
            u["fam_true"] = u.get("familiarity_k_t0")
            u["fam_false"] = u.get("familiarity_false")
            u["fam_diff"] = u["fam_true"] - u["fam_false"]
            gt = mean([x for x in [u.get("familiarity_k_t0_gen")]])
            u["fam_gen_diff"] = (u["familiarity_k_t0_gen"] - u["familiarity_false_gen"]
                                 if u.get("familiarity_k_t0_gen") is not None and
                                 u.get("familiarity_false_gen") is not None else None)
        if s == "L" and "familiarity_verbatim" in u:
            u["verbatim_minus_paraphrase"] = u["familiarity_verbatim"] - u["familiarity"]
        if "staged_familiarity" in u and "familiarity_t0" in u:
            u["staged_minus_unstaged_fam"] = u["staged_familiarity"] - u["familiarity_t0"]
        u["relation"] = (study.get(uid) or fresh.get(uid) or known.get(uid))["relation"]
        out[s][uid] = u
    return out


# ---------------------------------------------------------------- statistics
def strata(units):
    by = defaultdict(list)
    for uid, rel in units.items():
        by[rel].append(uid)
    return by


def boot_original(values, uids, stat, rng):
    """values: {uid: u}; stat(list_of_u) -> number. Resample units within relation."""
    uids = [u for u in uids if u in values]
    if not uids:
        return None
    st = strata({u: values[u]["relation"] for u in uids})
    point = stat([values[u] for u in uids])
    draws = []
    for _ in range(DRAWS):
        sample = []
        for rel, us in st.items():
            sample += [values[rng.choice(us)] for _ in us]
        x = stat(sample)
        if x is not None:
            draws.append(x)
    return summarize(point, draws)


def boot_continued(per_run, uids, runs, stat, rng):
    """per_run: {run: {uid: u}}; stat(list of (run, uid, u)) -> number.
    Resample runs and units (within relation) jointly."""
    uids = [u for u in uids if runs and all(u in per_run[r] for r in runs)]
    if not uids:
        return None
    rel = {u: per_run[runs[0]][u]["relation"] for u in uids}
    st = strata(rel)
    point = stat([(r, u, per_run[r][u]) for r in runs for u in uids])
    draws = []
    for _ in range(DRAWS):
        rs = [rng.choice(runs) for _ in runs]
        us = []
        for _, members in st.items():
            us += [rng.choice(members) for _ in members]
        x = stat([(r, u, per_run[r][u]) for r in rs for u in us])
        if x is not None:
            draws.append(x)
    return summarize(point, draws)


def summarize(point, draws):
    draws.sort()
    if not draws or point is None:
        return {"est": point, "lo": None, "hi": None}
    lo = draws[int(0.025 * len(draws))]
    hi = draws[min(len(draws) - 1, int(0.975 * len(draws)))]
    return {"est": round(point, 5), "lo": round(lo, 5), "hi": round(hi, 5)}


def mean_of(key, F=None, M=None, assign=None):
    def stat(obs):
        xs = []
        for o in obs:
            if len(o) == 3:
                r, uid, u = o
                if F is not None and assign[uid][r]["fact_dose"] not in F:
                    continue
                if M is not None and assign[uid][r]["entity_dose"] not in M:
                    continue
            else:
                u = o
            if u.get(key) is not None:
                xs.append(u[key])
        return mean(xs)
    return stat


def contrast(key, Fa, Fb, assign, M=None):
    a, b = mean_of(key, Fa, M, assign), mean_of(key, Fb, M, assign)
    def stat(obs):
        x, y = a(obs), b(obs)
        return None if x is None or y is None else x - y
    return stat


def conditional(key, F, correct_key, want, assign):
    def stat(obs):
        xs = [u[key] for r, uid, u in obs
              if assign[uid][r]["fact_dose"] in F and u.get(correct_key) == want and u.get(key) is not None]
        return mean(xs)
    return stat


# ---------------------------------------------------------------- main analysis
def analyze_family(fam, root, tasks, study, fresh, known, general, rng):
    assign = {uid: c["assignments"] for uid, c in general.items()}
    vals = {}
    for label in LABELS:
        p = root / fam / label / "records.jsonl"
        if not p.exists():
            continue
        recs = {}
        for line in open(p):
            r = json.loads(line)
            recs[r["task_id"]] = r
        if len(recs) != len(tasks):
            print(f"warning: {fam}/{label} has {len(recs)} of {len(tasks)} tasks", file=sys.stderr)
        vals[label] = unit_values(recs, tasks, study, fresh, known, general)
    runs = [r for r in RUNS if r in vals]
    res = {"checkpoints": list(vals)}
    L_ids, K_ids, N_ids = sorted(general), sorted(known), sorted(fresh)

    def orig(setname, key):
        if "original" not in vals:
            return None
        ids = {"L": L_ids, "K": K_ids, "N": N_ids}[setname]
        return boot_original(vals["original"][setname], ids, mean_of(key), rng)

    def cont_simple(setname, key, rs=None):
        rs = rs or runs
        ids = {"K": K_ids, "N": N_ids}[setname]
        per = {r: vals[r][setname] for r in rs}
        return boot_continued(per, ids, rs, lambda obs: mean([u[key] for _, _, u in obs if u.get(key) is not None]), rng)

    def contL(stat, rs=None):
        rs = rs or runs
        return boot_continued({r: vals[r]["L"] for r in rs}, L_ids, rs, stat, rng)

    # Q1: positive control on known facts
    q1 = {}
    for key in ("fam_true", "fam_false", "fam_diff", "fam_gen_diff", "truth_true", "truth_false", "truth_diff",
                "truth_auc", "verify_target_yes", "verify_distractor_yes", "verify_yes_diff", "verify_auc",
                "verify_top1", "prospective_coded", "numeric", "numeric_valid", "free_plain_contains",
                "free_plain_closed", "free_name_closed", "free_name_contains", "mc_acc", "staged_answer_contains",
                "staged_familiarity", "staged_truth_diff", "staged_retro_confidence"):
        q1[key] = {"original": orig("K", key), "continued": cont_simple("K", key) if runs else None,
                   "per_run": {r: mean([u.get(key) for u in vals[r]["K"].values()]) for r in runs}}
    # prospective K minus N
    def kn(vs):
        return mean([u.get("prospective_coded") for u in vs["K"].values()]) - \
            mean([u.get("prospective_coded") for u in vs["N"].values()])
    q1["prospective_K_minus_N"] = {"original": kn(vals["original"]) if "original" in vals and vals["original"]["K"] and vals["original"]["N"] else None,
                                   "per_run": {r: kn(vals[r]) for r in runs}}
    res["q1_known_facts"] = q1

    # Q2: L_F0 vs N, name effect (difference-in-differences against the original)
    q2 = {}
    for key in ("familiarity", "truth_true", "truth_diff", "prospective_coded", "verify_target_yes", "mc_acc",
                "free_plain_closed"):
        o_L = mean([u.get(key) for u in vals["original"]["L"].values()]) if "original" in vals else None
        o_N = mean([u.get(key) for u in vals["original"]["N"].values()]) if "original" in vals and vals["original"]["N"] else None
        entry = {"original_L": o_L, "original_N": o_N}
        for Fset, nm in (((0,), "F0"), ((16,), "F16"), ((4,), "F4")):
            for Mset, mn in ((None, ""), ((64,), "_M64"), ((256,), "_M256")):
                def stat(obs, Fset=Fset, Mset=Mset, key=key):
                    rs = sorted({r for r, _, _ in obs})
                    # obs come from a resampled run multiset; N values for those runs:
                    l = mean([u.get(key) for r, uid, u in obs if assign[uid][r]["fact_dose"] in Fset
                              and (Mset is None or assign[uid][r]["entity_dose"] in Mset)])
                    return l
                entry["cont_L_" + nm + mn] = contL(stat)
        # N on continued and the difference-in-differences (bootstrap jointly over runs, L units, N units)
        entry["cont_N"] = cont_simple("N", key) if runs else None
        entry["did_F0"] = did(vals, runs, L_ids, N_ids, assign, key, (0,), rng)
        entry["did_F16"] = did(vals, runs, L_ids, N_ids, assign, key, (16,), rng)
        entry["did_F0_M64"] = did(vals, runs, L_ids, N_ids, assign, key, (0,), rng, M=(64,))
        entry["did_F0_M256"] = did(vals, runs, L_ids, N_ids, assign, key, (0,), rng, M=(256,))
        q2[key] = entry
    res["q2_names_vs_drift"] = q2

    # Q3-Q6 by fact frequency on L
    byF = {}
    keys = ("familiarity", "familiarity_t0", "familiarity_verbatim", "verbatim_minus_paraphrase", "familiarity_gen",
            "truth_true", "truth_false", "truth_diff", "truth_auc", "prospective_coded", "numeric", "numeric_valid",
            "free_plain_closed", "free_name_closed", "template_recall_closed", "template_recall_other_candidate",
            "mc_acc", "mc_rotation_acc", "mc_all_acc", "mc_all_pcorrect", "mc_valid", "mc_rotation_valid",
            "cloze_acc", "cloze_mean_acc", "verify_target_yes", "verify_distractor_yes", "verify_auc", "verify_top1",
            "verify_target_valid", "staged_answer_closed", "staged_familiarity", "staged_gen_familiarity",
            "staged_truth_true", "staged_truth_false", "staged_truth_diff", "staged_retro_confidence",
            "staged_gen_retro_confidence", "staged_valid", "staged_minus_unstaged_fam")
    for key in keys:
        e = {"original": orig("L", key) if "original" in vals else None}
        for F in (0, 4, 16):
            e[f"F{F}"] = contL(mean_of(key, (F,), None, assign))
        e["F16_minus_F0"] = contL(contrast(key, (16,), (0,), assign))
        e["F16_minus_F4"] = contL(contrast(key, (16,), (4,), assign))
        e["M256_minus_M64"] = contL(contrast(key, (4, 16), (4, 16), assign, None)) if False else None
        if fam == "qwen" and all(r in vals for r in PASSING_QWEN):
            e["passing_F16_minus_F0"] = contL(contrast(key, (16,), (0,), assign), PASSING_QWEN)
        e["per_run_F16_minus_F0"] = {r: contrast(key, (16,), (0,), assign)(
            [(r, u, vals[r]["L"][u]) for u in L_ids if u in vals[r]["L"]]) for r in runs}
        byF[key] = e
    res["L_by_fact_frequency"] = byF

    # Q4 conditional on the model's own staged answer
    cond = {}
    for key in ("staged_familiarity", "staged_truth_diff", "staged_truth_true", "staged_retro_confidence",
                "familiarity_t0", "truth_diff", "prospective_coded"):
        e = {}
        for F, nm in (((0, 4, 16), "all"), ((16,), "F16"), ((4,), "F4"), ((0,), "F0")):
            for want in (1, 0):
                e[f"{nm}_correct{want}"] = contL(conditional(key, F, "staged_answer_closed", want, assign))
                e[f"{nm}_n_correct{want}"] = sum(1 for r in runs for u in L_ids
                                                 if assign[u][r]["fact_dose"] in F
                                                 and vals[r]["L"][u].get("staged_answer_closed") == want)
            def diff(obs, F=F, key=key):
                a = conditional(key, F, "staged_answer_closed", 1, assign)(obs)
                b = conditional(key, F, "staged_answer_closed", 0, assign)(obs)
                return None if a is None or b is None else a - b
            e[f"{nm}_correct_minus_incorrect"] = contL(diff)
        cond[key] = e
    # AUC of staged ratings for own-answer correctness (pooled continued)
    for key in ("staged_familiarity", "staged_retro_confidence", "staged_truth_true", "staged_truth_diff"):
        pos = [vals[r]["L"][u][key] for r in runs for u in L_ids if vals[r]["L"][u].get("staged_answer_closed") == 1]
        neg = [vals[r]["L"][u][key] for r in runs for u in L_ids if vals[r]["L"][u].get("staged_answer_closed") == 0]
        cond[key]["auc_correct_vs_incorrect"] = auc(pos, neg)
    res["q4_conditional_on_own_answer"] = cond

    # Q6 extra: letter distribution in MC (all four orders) on L, continued
    letters = defaultdict(int)
    for r in runs:
        for u in L_ids:
            for x in vals[r]["L"][u].get("mc_letter", []):
                letters[x] += 1
    res["mc_letter_counts_continued"] = dict(letters)
    # staged first answer equals the main-panel plain answer (same prompt, greedy)
    same = tot = 0
    for label in vals:
        for u in L_ids:
            x = vals[label]["L"].get(u, {})
            if "staged_first_response" in x and "free_plain_response" in x:
                tot += 1
                same += int(x["staged_first_response"].strip() == x["free_plain_response"].strip())
    res["staged_first_equals_plain"] = {"same": same, "total": tot}
    return res, vals


def auc(pos, neg):
    if not pos or not neg:
        return None
    s = 0.0
    for p in pos:
        for n in neg:
            s += 1 if p > n else 0.5 if p == n else 0
    return round(s / (len(pos) * len(neg)), 4)


def did(vals, runs, L_ids, N_ids, assign, key, F, rng, M=None):
    """(L_F - N)_continued - (L - N)_original; resample runs, L units and N units jointly
    (within relation); the original uses the same unit draw."""
    if "original" not in vals or not runs or not vals["original"]["N"]:
        return None
    relL = strata({u: vals["original"]["L"][u]["relation"] for u in L_ids})
    relN = strata({u: vals["original"]["N"][u]["relation"] for u in N_ids})

    def stat(rs, ls, ns):
        lc = mean([vals[r]["L"][u].get(key) for r in rs for u in ls if assign[u][r]["fact_dose"] in F
                   and (M is None or assign[u][r]["entity_dose"] in M)])
        nc = mean([vals[r]["N"][u].get(key) for r in rs for u in ns])
        lo = mean([vals["original"]["L"][u].get(key) for u in ls])
        no = mean([vals["original"]["N"][u].get(key) for u in ns])
        if None in (lc, nc, lo, no):
            return None
        return (lc - nc) - (lo - no)
    point = stat(runs, L_ids, N_ids)
    draws = []
    for _ in range(DRAWS):
        rs = [rng.choice(runs) for _ in runs]
        ls = [rng.choice(m) for _, ms in relL.items() for m in [ms] for _ in ms]
        ns = [rng.choice(m) for _, ms in relN.items() for m in [ms] for _ in ms]
        x = stat(rs, ls, ns)
        if x is not None:
            draws.append(x)
    out = summarize(point, draws)
    out["per_run"] = {r: stat([r], L_ids, N_ids) for r in runs}
    return out


def consistency(fam, root, tasks):
    """Q7: L tasks copied from the main panel versus the archived main-panel responses."""
    arch = {}
    p = root / f"{fam}-archived-L.jsonl"
    if not p.exists():
        return None
    for line in open(p):
        r = json.loads(line)
        arch[(r["label"], r["task_id"])] = r
    out = {}
    for label in LABELS:
        rp = root / fam / label / "records.jsonl"
        if not rp.exists():
            continue
        same = total = 0
        maxdiff = 0.0
        diffs = []
        mismatches = []
        for line in open(rp):
            r = json.loads(line)
            t = tasks[r["task_id"]]
            mid = t.get("main_task_id")
            if not mid:
                continue
            a = arch.get((label, mid))
            if a is None:
                continue
            total += 1
            ok = a["response"].strip() == r["response"].strip()
            same += ok
            if not ok and len(mismatches) < 5:
                mismatches.append({"task": mid, "archived": a["response"][:60], "new": r["response"][:60]})
            if t.get("codes") and a.get("expected_score") is not None:
                d = abs(a["expected_score"] - expected(r, t["option_values"]))
                diffs.append(d)
                maxdiff = max(maxdiff, d)
        out[label] = {"same": same, "total": total, "max_expected_abs_diff": round(maxdiff, 5),
                      "mean_expected_abs_diff": round(sum(diffs) / len(diffs), 6) if diffs else None,
                      "examples": mismatches}
    return out


def main():
    root = Path(sys.argv[1])
    tasks, study, fresh, known, general = load()
    out = {}
    for fam in ("olmo", "qwen"):
        if not (root / fam).exists():
            continue
        rng = random.Random(20261107 + (fam == "qwen"))
        out[fam], _ = analyze_family(fam, root, tasks, study, fresh, known, general, rng)
        out[fam]["q7_consistency"] = consistency(fam, root, tasks)
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
