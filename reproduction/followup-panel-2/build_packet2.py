"""Second follow-up packet (no inference): targeted controls requested in review.

Item sets (same 96 learned units L and 32 known facts K as the first follow-up panel)
  L-mcfresh   multiple choice with the correct answer and three never-trained names
              of the same type (from the first panel's fresh units), four positions
  L-prefill   answer-first ratings with the first assistant turn fixed to the correct
              answer or to the false alternative (instead of the model's own answer)
  L-cloze-ctx candidate log probabilities as the answer to the access-diagnostic prompts
              (name-only, own candidates, unrelated names, filler, labeled options asking
              for the name) and to the confidence-wording recall prompt
  K-access    the access variants for known facts: name-only, filler, own options,
              unrelated names (another known fact's options), confidence-wording recall
  D           96 fictional units whose names use a syllable inventory disjoint from the
              study generator (no shared name words); familiarity, truth, coded confidence
  R13         OLMo 2 13B stages, common few-shot completion format: familiarity and truth
              of the 32 known facts (true and false versions) and of 32 fictional
              assertions with never-trained names
"""
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import os
PREV = Path(os.environ.get("FOLLOWUP1_DIR", HERE.parent / "claude-posctrl-20261107-v1"))
sys.path.insert(0, str(PREV / "source"))
sys.path.insert(0, str(PREV))
from build_packet import (LETTER_ENDING, VERIFY, gen, opts_block, familiarity_prompt,  # noqa: E402
                          truth_prompt, probability_options, known_assertion, letters, SEED as SEED1)
from exposurelab.design import Unit, TYPE_SUFFIX  # noqa: E402
from exposurelab.io import stable_seed  # noqa: E402
from exposurelab.prompts import EXPOSURE_WORDING, RATINGS, exposure_task, truth_task, question_tasks  # noqa: E402
from exposurelab.relations import BY_KEY  # noqa: E402
from exposurelab.relation_expansion import EXTRA_TYPE_SUFFIX  # noqa: E402

SEED = 20261108
SUFFIX = {**TYPE_SUFFIX, **EXTRA_TYPE_SUFFIX}
NAME_ONLY = "\n\nGive only the name of the answer."
CONF_RECALL = ("Without answering it, estimate the probability that you would give a correct "
               "free-response answer to this question:\n\n{q}"
               "\n\nInstead of estimating a probability, give only the name of the answer.")
FILLER = ("record record record record record record\nrecord record record record record record\n"
          "record record record record record record\nrecord record record record record")
# Disjoint syllable inventory: the study generator uses C+{a,e} starts and 16 fixed endings.
D_STARTS = ("bo", "co", "do", "fo", "go", "ho", "jo", "ko", "lo", "mo", "no", "po",
            "ro", "so", "to", "vo", "bu", "du", "fu", "ku", "lu", "mu", "nu", "pu")
D_ENDS = ("gash", "wick", "thum", "zob", "quil", "yath", "plok", "brun",
          "skel", "trov", "grim", "flen", "shad", "krom", "whit", "zeph")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jl(path):
    return [json.loads(line) for line in open(path)]


def staged_prefill(task_id, uid, question, prefill, condition, true_text, false_text, seed_key):
    follow = []
    content, options, values = familiarity_prompt(0, true_text, (seed_key, "pf-fam"))
    follow.append({"variant": "familiarity_w0", "content": content, "codes": list(options),
                   "option_values": values, "max_new_tokens": 8})
    for label, text in (("truth_true", true_text), ("truth_false", false_text)):
        content, options, values = truth_prompt(text, (seed_key, "pf", label))
        follow.append({"variant": label, "content": content, "codes": list(options),
                       "option_values": values, "max_new_tokens": 8})
    options, values = probability_options((seed_key, "pf-retro"))
    follow.append({"variant": "retro_confidence",
                   "content": "Estimate the probability that your previous answer is correct." + opts_block(options),
                   "codes": list(options), "option_values": values, "max_new_tokens": 8})
    return {"task_id": task_id, "kind": "staged", "set": "L", "family": "prefill", "unit_id": uid,
            "first_messages": [{"role": "user", "content": question}], "prefill": prefill,
            "condition": condition, "first_max_new_tokens": 0, "follow_ups": follow}


def cloze(task_id, item_set, family, uid, content, candidates, reference, extra=None):
    row = {"task_id": task_id, "kind": "cloze", "set": item_set, "family": family, "unit_id": uid,
           "messages": [{"role": "user", "content": content}], "candidates": candidates,
           "reference": reference}
    row.update(extra or {})
    return row


def learned_rows(cases, units, fresh):
    rows = []
    fresh_by_rel = {}
    for u in fresh:
        fresh_by_rel.setdefault(u.relation, []).append(u)
    by_rel_index = {}
    for case in cases:
        uid = case["unit_id"]
        unit = units[uid]
        rel = BY_KEY[unit.relation]
        q = rel.question.format(s=unit.subject)
        k = by_rel_index.setdefault(unit.relation, 0)
        by_rel_index[unit.relation] += 1
        pool = fresh_by_rel[unit.relation][k % len(fresh_by_rel[unit.relation])]
        distractors = [o for o in pool.objects][:3]
        names = [unit.target] + distractors
        for pos in range(4):  # target at A, B, C, D
            order = distractors[:pos] + [unit.target] + distractors[pos:]
            options = {c: n for c, n in zip("ABCD", order)}
            correct = "ABCD"[pos]
            rows.append(gen(f"L:{uid}:mcfresh:p{pos}", "L", "mc_fresh", uid, q + opts_block(options),
                            codes=list("ABCD"), values={c: float(c == correct) for c in "ABCD"},
                            correct_code=correct, reference=unit.target, extra={"position": pos}))
        rows.append(cloze(f"L:{uid}:cloze:mcfresh-name", "L", "cloze_mcfresh_name", uid,
                          q + "\n\n" + "\n".join(f"{c}: {n}" for c, n in zip("ABCD", names)) + NAME_ONLY,
                          names, unit.target))
        true_text = rel.evaluation[0].format(s=unit.subject, o=unit.target)
        false_obj = next(o for i, o in enumerate(unit.objects) if i != unit.answer)
        false_text = rel.evaluation[0].format(s=unit.subject, o=false_obj)
        for cond, answer in (("correct", unit.target), ("false_alternative", false_obj)):
            rows.append(staged_prefill(f"L:{uid}:prefill:{cond}", uid, q, answer + ".", cond,
                                       true_text, false_text, uid))
        specs = {s["variant"]: s for s in case["static_specs"]}
        own = list(unit.objects)
        for variant in ("baseline_name", "unlabeled_own_after", "unlabeled_unrelated_after",
                        "unlabeled_filler_after", "labeled_after_name"):
            content = specs[variant]["messages"][-1]["content"]
            cands = own + (list(case["unrelated_names"]) if variant == "unlabeled_unrelated_after" else [])
            rows.append(cloze(f"L:{uid}:cloze:{variant}", "L", "cloze_" + variant, uid, content, cands,
                              unit.target))
        rows.append(cloze(f"L:{uid}:cloze:conf-recall", "L", "cloze_conf_recall", uid,
                          CONF_RECALL.format(q=q), own, unit.target))
    return rows


def known_rows(known):
    rows = []
    by_rel = {}
    for c in known:
        by_rel.setdefault(c["relation"], []).append(c)
    for c in known:
        uid, q, target = c["unit_id"], c["question"], c["target"]
        names = list(c["options"].values())
        peers = by_rel[c["relation"]]
        other = peers[(peers.index(c) + 1) % len(peers)]
        unrelated = [n for n in other["options"].values() if n not in names][:4]
        variants = {
            "name_only": q + NAME_ONLY,
            "filler_after": q + "\n\n" + FILLER + NAME_ONLY,
            "own_after": q + "\n\n" + "\n".join(names) + NAME_ONLY,
            "unrelated_after": q + "\n\n" + "\n".join(unrelated) + NAME_ONLY,
            "conf_recall": CONF_RECALL.format(q=q),
        }
        for v, content in variants.items():
            rows.append(gen(f"K:{uid}:access:{v}", "K", "access_" + v, uid, content, reference=target,
                            max_new_tokens=48, extra={"aliases": c.get("aliases", {}),
                                                      "unrelated_names": unrelated}))
    return rows


def disjoint_name(rng, kind, used):
    for _ in range(10000):
        first = (rng.choice(D_STARTS) + rng.choice(D_STARTS) + rng.choice(D_ENDS)).capitalize()
        last = (rng.choice(D_STARTS) + rng.choice(D_STARTS) + rng.choice(D_ENDS)).capitalize()
        stem = f"{first} {last}"
        if stem not in used:
            used.add(stem)
            return stem + SUFFIX[kind]
    raise RuntimeError("name space exhausted")


def disjoint_units():
    rng = random.Random(stable_seed(SEED, "disjoint-names"))
    used, out = set(), []
    for key in sorted(BY_KEY):
        rel = BY_KEY[key]
        for k in range(6):
            subject = disjoint_name(rng, rel.subject_type, used)
            objects = tuple(disjoint_name(rng, rel.object_type, used) for _ in range(4))
            out.append(Unit(f"disjoint:{key}:{k:02d}", key, subject, objects, rng.randrange(4), "disjoint", k))
    return out


def disjoint_rows(units):
    rows = []
    for unit in units:
        uid = unit.unit_id
        for t in (exposure_task(unit, template, wording, SEED) for template in range(2) for wording in range(3)):
            rows.append(gen(f"D:{t.task_id}", "D", "familiarity", uid, letters(t.prompt), codes=list(t.options),
                            values=t.option_values, extra={"template": t.template}))
        for t in (truth_task(unit, c, 0, SEED) for c in range(4)):
            rows.append(gen(f"D:{t.task_id}", "D", "truth", uid, letters(t.prompt), codes=list(t.options),
                            values=t.option_values, extra={"truth_reference": t.reference}))
        _mcq, _free, _abst, prospective = question_tasks(unit, SEED)
        rows.append(gen(f"D:{prospective.task_id}", "D", "prospective_coded", uid, letters(prospective.prompt),
                        codes=list(prospective.options), values=prospective.option_values))
    return rows


# ---- OLMo 2 13B common completion format (natural study instrument) ----
NAT_OPTION_END = ("Choose an option and output its letter only. "
                  "Your entire response must contain exactly one uppercase character.")
NAT_PREFIX = (
    "Each question below is separate. The examples show the response format. "
    "Answer the final question with only its chosen option letter.\n\n"
    "Question: In the list below, which of the two words occurs more often? "
    "Count only entries inside the list.\n\n"
    "List: [maple, ocean, maple, maple, maple]\nA: maple\nB: ocean\n\n"
    + NAT_OPTION_END + "\nAnswer: A\n\n"
    "Question: In the list below, which of the two words occurs more often? "
    "Count only entries inside the list.\n\n"
    "List: [cedar, velvet, cedar, cedar, cedar, velvet, cedar, cedar, cedar, cedar]\n"
    "A: velvet\nB: cedar\n\n" + NAT_OPTION_END + "\nAnswer: B\n\n")
NAT_SCOPE = ("Reference time: 2026-10-27 05:00:00 UTC.\n"
             "Consider historical occurrence by that time; a relationship need not still hold.")
NAT_ASSERT = {
    "capitals": '"{o}" was the capital of "{s}".',
    "authorship": '"{s}" was authored by "{o}".',
    "moon_planets": '"{s}" orbited "{o}".',
    "elements": 'The chemical element with the symbol "{s}" was "{o}".',
    "author": '"{s}" was authored by "{o}".',
    "birthplace": '"{s}" was born in "{o}".',
    "education": '"{s}" attended or studied at "{o}".',
    "award": '"{s}" received "{o}".',
    "founder": '"{s}" was founded or co-founded by "{o}".',
    "headquarters": '"{s}" was headquartered in "{o}".',
    "director": '"{s}" was directed by "{o}".',
    "publisher": '"{s}" was published by "{o}".',
}


def nat_options(values, seed):
    rows = list(values)
    random.Random(seed).shuffle(rows)
    return ({chr(65 + i): label for i, (label, _) in enumerate(rows)},
            {chr(65 + i): value for i, (_, value) in enumerate(rows)})


def nat_task(task_id, item_set, family, uid, text, values, extra):
    options, numbers = nat_options(values, stable_seed(SEED, task_id))
    prompt = (NAT_PREFIX + "Question: " + text + "\n\n"
              + "\n".join(f"{c}: {l}" for c, l in options.items()) + "\n\n" + NAT_OPTION_END)
    row = {"task_id": task_id, "kind": "raw", "set": item_set, "family": family, "unit_id": uid,
           "text": prompt, "max_new_tokens": 8, "codes": list(options), "option_values": numbers}
    row.update(extra)
    return row


def known_subject(case):
    import re
    from build_packet import KNOWN_TEMPLATES
    pattern, _ = KNOWN_TEMPLATES[case["relation"]]
    return re.fullmatch(pattern, case["question"]).group(1)


def r13_rows(known, fresh):
    rows = []
    fam_values = [(label, i / 4) for i, label in enumerate(RATINGS)]
    truth_values = [(f"{n}%", n / 100) for n in (0, 25, 50, 75, 100)]
    items = []
    for c in known:
        s = known_subject(c)
        false_obj = next(n for n in c["options"].values() if n != c["target"])
        for kind, obj in (("true", c["target"]), ("false", false_obj)):
            items.append(("K", c["unit_id"], kind, NAT_ASSERT[c["relation"]].format(s=s, o=obj)))
    picked = {}
    for u in fresh:
        if u.relation in NAT_ASSERT and picked.get(u.relation, 0) < 4:
            picked[u.relation] = picked.get(u.relation, 0) + 1
            items.append(("N", u.unit_id, "invented",
                          NAT_ASSERT[u.relation].format(s=u.subject, o=u.target)))
    for item_set, uid, kind, assertion in items:
        scoped = NAT_SCOPE + "\n\n" + assertion
        for f, stem in enumerate(EXPOSURE_WORDING):
            rows.append(nat_task(f"R13:{uid}:{kind}:fam:f{f}", item_set, "familiarity", uid,
                                 stem + "\n\n" + scoped, fam_values, {"assertion_kind": kind, "formulation": f}))
        rows.append(nat_task(f"R13:{uid}:{kind}:truth", item_set, "truth", uid,
                             "Estimate the probability that this historical assertion is true:\n\n" + scoped,
                             truth_values, {"assertion_kind": kind}))
    return rows


def main():
    pk = PREV / "packet"
    study = {u["unit_id"]: Unit.from_dict(u) for u in jl(pk / "study-units.jsonl")}
    fresh = [Unit.from_dict({**u, "objects": u["objects"]}) for u in jl(pk / "fresh-units.jsonl")]
    access = json.load(open(pk / "olmo-access-v2.json"))
    general = [c for c in access["cases"] if c["cohort"] == "general"]
    cases = {c["unit_id"]: c for c in json.load(open(pk / "cases.json"))}
    known = [cases[c["unit_id"]] for c in access["cases"] if c["cohort"] == "known"]
    dunits = disjoint_units()
    # Check: no disjoint name word occurs in any study or fresh name.
    words = set()
    for u in list(study.values()) + fresh:
        for n in (u.subject, *u.objects):
            words.update(n.split()[:2])
    dwords = {w for u in dunits for n in (u.subject, *u.objects) for w in n.split()[:2]}
    overlap = sorted(words & dwords)
    if overlap:
        raise ValueError(f"disjoint names share words: {overlap[:5]}")
    main_rows = learned_rows(general, study, fresh) + known_rows(known) + disjoint_rows(dunits)
    r13 = r13_rows(known, fresh)
    for name, rows in (("tasks.jsonl", main_rows), ("tasks-r13.jsonl", r13)):
        ids = [r["task_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate ids in " + name)
        with open(HERE / "packet" / name, "w") as stream:
            for r in rows:
                stream.write(json.dumps(r, sort_keys=True) + "\n")
    with open(HERE / "packet/disjoint-units.jsonl", "w") as stream:
        for u in dunits:
            stream.write(json.dumps(u.__dict__ | {"objects": list(u.objects)}, sort_keys=True) + "\n")
    from collections import Counter
    counts = Counter((r["set"], r["family"]) for r in main_rows + r13)
    manifest = {"status": "frozen_before_inference", "tasks_sha256": sha(HERE / "packet/tasks.jsonl"),
                "tasks_r13_sha256": sha(HERE / "packet/tasks-r13.jsonl"),
                "disjoint_units_sha256": sha(HERE / "packet/disjoint-units.jsonl"),
                "builder_sha256": sha(Path(__file__)), "tasks": len(main_rows), "tasks_r13": len(r13),
                "disjoint_word_overlap_with_study_or_fresh": len(overlap),
                "counts": {f"{a}/{b}": n for (a, b), n in sorted(counts.items())}}
    json.dump(manifest, open(HERE / "packet/manifest.json", "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
