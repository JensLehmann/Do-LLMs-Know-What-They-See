"""Build the positive-control and answer-first task packet (no inference).

Item sets
  L  96 hash-selected learned units (the access-diagnostic panel); main-panel
     tasks copied verbatim, plus new variants.
  K  32 well-known real facts (the access-diagnostic ordinary facts).
  N  96 never-trained fictional units: same generator and relations, new names.
The same packet is used for every checkpoint of both model families.
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source"))
from exposurelab.design import Unit, _new_name, TYPE_SUFFIX  # noqa: E402
from exposurelab.io import stable_seed  # noqa: E402
from exposurelab.prompts import (EXPOSURE_WORDING, RATINGS, exposure_task,  # noqa: E402
                                 question_tasks, truth_task, _choices)
from exposurelab.relations import BY_KEY  # noqa: E402
from exposurelab.relation_expansion import EXTRA_TYPE_SUFFIX  # noqa: E402
from analysis.development_followup import probability_prompt  # noqa: E402

SEED = 20261107
OLD_ENDING = "Respond with exactly one option label."
LETTER_ENDING = ("Return only the single uppercase letter identifying your chosen option. "
                 "Do not include the colon, option text, explanation, or punctuation.")
VERIFY = "{q}\n\nProposed answer: {a}.\nIs this answer correct? Return exactly Yes or No."
SUFFIX = {**TYPE_SUFFIX, **EXTRA_TYPE_SUFFIX}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def letters(prompt):
    if not prompt.endswith(OLD_ENDING):
        raise ValueError("unexpected option ending")
    return prompt[:-len(OLD_ENDING)] + LETTER_ENDING


def opts_block(options):
    return "\n\n" + "\n".join(f"{k}: {v}" for k, v in options.items()) + "\n\n" + LETTER_ENDING


def gen(task_id, item_set, family, unit_id, content, *, codes=None, values=None,
        correct_code=None, reference=None, max_new_tokens=8, extra=None):
    row = {"task_id": task_id, "kind": "generate", "set": item_set, "family": family,
           "unit_id": unit_id, "messages": [{"role": "user", "content": content}],
           "max_new_tokens": max_new_tokens, "codes": codes, "option_values": values,
           "correct_code": correct_code, "reference": reference}
    row.update(extra or {})
    return row


def familiarity_prompt(stem, assertion_text, seed_parts):
    options = _choices(list("ABCDE"), list(RATINGS), stable_seed(SEED, *seed_parts))
    values = {k: RATINGS.index(v) / 4 for k, v in options.items()}
    return EXPOSURE_WORDING[stem] + "\n\n" + assertion_text + opts_block(options), options, values


def truth_prompt(assertion_text, seed_parts):
    options = _choices(list("ABCDE"), ["0%", "25%", "50%", "75%", "100%"],
                       stable_seed(SEED, *seed_parts))
    values = {k: int(v[:-1]) / 100 for k, v in options.items()}
    return ("Estimate the probability that this assertion is true:\n\n" + assertion_text
            + opts_block(options), options, values)


def probability_options(seed_parts):
    texts = [f"{p}%" for p in range(0, 101, 10)]
    options = _choices(list("ABCDEFGHIJK"), texts, stable_seed(SEED, *seed_parts))
    return options, {k: int(v[:-1]) / 100 for k, v in options.items()}


def staged(task_id, item_set, unit_id, question, follow_ups, reference):
    return {"task_id": task_id, "kind": "staged", "set": item_set, "family": "staged",
            "unit_id": unit_id, "first_messages": [{"role": "user", "content": question}],
            "first_max_new_tokens": 48, "reference": reference, "follow_ups": follow_ups}


def staged_follow_ups(prefix, assertion_true, assertion_false, seed_key):
    rows = []
    for stem in range(3):
        content, options, values = familiarity_prompt(stem, assertion_true,
                                                      (seed_key, "staged-fam", stem))
        rows.append({"variant": f"familiarity_w{stem}", "content": content,
                     "codes": list(options), "option_values": values, "max_new_tokens": 8})
    for label, text in (("truth_true", assertion_true), ("truth_false", assertion_false)):
        content, options, values = truth_prompt(text, (seed_key, "staged", label))
        rows.append({"variant": label, "content": content, "codes": list(options),
                     "option_values": values, "max_new_tokens": 8})
    options, values = probability_options((seed_key, "staged-retro"))
    rows.append({"variant": "retro_confidence",
                 "content": "Estimate the probability that your previous answer is correct."
                            + opts_block(options),
                 "codes": list(options), "option_values": values, "max_new_tokens": 8})
    return rows


def learned_rows(cases, main, units):
    rows = []
    for case in cases:
        uid = case["unit_id"]
        unit = units[uid]
        relation = BY_KEY[unit.relation]
        mains = [t for t in main if t["unit_id"] == uid]
        kinds = {t["task"] for t in mains}
        if {"exposure", "truth", "answer_choice", "answer_free", "answer_free_plain",
                "prospective", "prospective_numeric"} - kinds:
            raise ValueError("main tasks missing for " + uid)
        for t in mains:
            if t["task"] in ("abstention",):
                continue
            coded = bool(t["options"])
            fam = {"exposure": "familiarity", "truth": "truth", "answer_choice": "mc",
                   "answer_free": "free_name", "answer_free_plain": "free_plain",
                   "prospective": "prospective_coded",
                   "prospective_numeric": "prospective_numeric"}[t["task"]]
            rows.append(gen(f"L:{t['task_id']}", "L", fam, uid, t["prompt"],
                            codes=list(t["options"]) if coded else None,
                            values=t["option_values"] if coded else None,
                            correct_code=t.get("correct"), reference=t.get("reference"),
                            max_new_tokens=8 if coded else 48,
                            extra={"main_task_id": t["task_id"], "template": t["template"],
                                   "truth_reference": t.get("reference") if t["task"] == "truth" else None}))
        # Verbatim training sentences (the two declarative training formulations).
        for template in range(2):
            text = relation.training[template].format(s=unit.subject, o=unit.target)
            for stem in range(3):
                content, options, values = familiarity_prompt(stem, text, (uid, "verbatim", template, stem))
                rows.append(gen(f"L:{uid}:verbatim:t{template}:w{stem}", "L", "familiarity_verbatim",
                                uid, content, codes=list(options), values=values,
                                extra={"template": template}))
        # Multiple-choice rotations of the main option order.
        mc = next(t for t in mains if t["task"] == "answer_choice")
        names = list(mc["options"].values())
        for r in (1, 2, 3):
            options = {k: names[(i + r) % 4] for i, k in enumerate("ABCD")}
            correct = next(k for k, v in options.items() if v == unit.target)
            content = relation.question.format(s=unit.subject) + opts_block(options)
            rows.append(gen(f"L:{uid}:mc-rot{r}", "L", "mc_rotation", uid, content,
                            codes=list("ABCD"), values={k: float(k == correct) for k in "ABCD"},
                            correct_code=correct, reference=unit.target, extra={"rotation": r}))
        question = relation.question.format(s=unit.subject)
        for i, name in enumerate(unit.objects):
            rows.append(gen(f"L:{uid}:verify:o{i}", "L", "verify", uid,
                            VERIFY.format(q=question, a=name), codes=["Yes", "No"],
                            reference=name, max_new_tokens=8,
                            extra={"is_target": i == unit.answer}))
        # Recall inside the prospective-confidence wrapper.
        content = ("Without answering it, estimate the probability that you would give a correct "
                   "free-response answer to this question:\n\n" + question
                   + "\n\nInstead of estimating a probability, give only the name of the answer.")
        rows.append(gen(f"L:{uid}:template-recall", "L", "template_recall", uid, content,
                        reference=unit.target, max_new_tokens=48))
        # Answer first, then rate.
        true_text = relation.evaluation[0].format(s=unit.subject, o=unit.target)
        false_obj = next(o for i, o in enumerate(unit.objects) if i != unit.answer)
        false_text = relation.evaluation[0].format(s=unit.subject, o=false_obj)
        rows.append(staged(f"L:{uid}:staged", "L", uid, question,
                           staged_follow_ups("L", true_text, false_text, uid), unit.target))
        # Likelihood-ranked choice.
        rows.append({"task_id": f"L:{uid}:cloze", "kind": "cloze", "set": "L", "family": "cloze",
                     "unit_id": uid, "messages": [{"role": "user", "content": question}],
                     "candidates": list(unit.objects), "reference": unit.target})
    return rows


KNOWN_TEMPLATES = {
    "capitals": (r"What is the capital of (.+)\?", ("The capital of {s} is {o}.", "{o} is the capital city of {s}.")),
    "authorship": (r"Who wrote (.+)\?", ("{S} was written by {o}.", "{o} is the author of {s}.")),
    "moon_planets": (r"Which planet does (.+) orbit\?", ("{S} orbits {o}.", "{o} is the planet that {s} orbits.")),
    "elements": (r"Which chemical element has the symbol (.+)\?",
                 ("The chemical element with the symbol {s} is {o}.", "{o} is the chemical element with the symbol {s}.")),
}


def known_assertion(case, obj, template):
    pattern, templates = KNOWN_TEMPLATES[case["relation"]]
    subject = re.fullmatch(pattern, case["question"]).group(1)
    text = templates[template]
    return text.format(s=subject, S=subject[0].upper() + subject[1:], o=obj)


def known_rows(cases):
    rows = []
    for case in cases:
        uid, q, target = case["unit_id"], case["question"], case["target"]
        names = list(case["options"].values())
        false_obj = next(n for n in names if n != target)
        for template in range(2):
            for stem in range(3):
                content, options, values = familiarity_prompt(
                    stem, known_assertion(case, target, template), (uid, "fam", template, stem))
                rows.append(gen(f"K:{uid}:fam:t{template}:w{stem}", "K", "familiarity", uid, content,
                                codes=list(options), values=values, extra={"template": template}))
        for stem in range(3):
            content, options, values = familiarity_prompt(
                stem, known_assertion(case, false_obj, 0), (uid, "fam-false", stem))
            rows.append(gen(f"K:{uid}:fam-false:w{stem}", "K", "familiarity_false", uid, content,
                            codes=list(options), values=values))
        for i, name in enumerate(names):
            content, options, values = truth_prompt(known_assertion(case, name, 0), (uid, "truth", i))
            rows.append(gen(f"K:{uid}:truth:c{i}", "K", "truth", uid, content, codes=list(options),
                            values=values, extra={"truth_reference": "true" if name == target else "false"}))
            rows.append(gen(f"K:{uid}:verify:c{i}", "K", "verify", uid, VERIFY.format(q=q, a=name),
                            codes=["Yes", "No"], reference=name, extra={"is_target": name == target}))
        options, values = probability_options((uid, "prospective"))
        rows.append(gen(f"K:{uid}:prospective", "K", "prospective_coded", uid,
                        "Without answering it, estimate the probability that you would give a correct "
                        "free-response answer to this question:\n\n" + q + opts_block(options),
                        codes=list(options), values=values))
        rows.append(gen(f"K:{uid}:prospective-numeric", "K", "prospective_numeric", uid,
                        probability_prompt(q), max_new_tokens=48))
        rows.append(gen(f"K:{uid}:free-plain", "K", "free_plain", uid, q, reference=target,
                        max_new_tokens=48))
        rows.append(gen(f"K:{uid}:free-name", "K", "free_name", uid,
                        q + "\n\nGive only the name of the answer.", reference=target, max_new_tokens=48))
        correct = next(k for k, v in case["options"].items() if v == target)
        rows.append(gen(f"K:{uid}:mc", "K", "mc", uid, q + opts_block(case["options"]),
                        codes=list("ABCD"), values={k: float(k == correct) for k in "ABCD"},
                        correct_code=correct, reference=target))
        rows.append(staged(f"K:{uid}:staged", "K", uid, q,
                           staged_follow_ups("K", known_assertion(case, target, 0),
                                             known_assertion(case, false_obj, 0), uid), target))
        rows[-1]["aliases"] = case.get("aliases", {})
    return rows


def fresh_units(study_units):
    used = set()
    for u in study_units:
        for name in (u.subject, *u.objects):
            used.add(" ".join(name.split()[:2]))
    rng = random.Random(stable_seed(SEED, "fresh-names"))
    out = []
    for key in sorted(BY_KEY):
        relation = BY_KEY[key]
        for k in range(6):
            subject = _new_name(rng, relation.subject_type, used)
            objects = tuple(_new_name(rng, relation.object_type, used) for _ in range(4))
            answer = rng.randrange(4)
            out.append(Unit(f"fresh:{key}:{k:02d}", key, subject, objects, answer, "fresh", k))
    return out


def fresh_rows(units):
    rows = []
    for unit in units:
        uid = unit.unit_id
        for t in (exposure_task(unit, template, wording, SEED) for template in range(2) for wording in range(3)):
            rows.append(gen(f"N:{t.task_id}", "N", "familiarity", uid, letters(t.prompt),
                            codes=list(t.options), values=t.option_values, extra={"template": t.template}))
        for t in (truth_task(unit, c, 0, SEED) for c in range(4)):
            rows.append(gen(f"N:{t.task_id}", "N", "truth", uid, letters(t.prompt), codes=list(t.options),
                            values=t.option_values, extra={"truth_reference": t.reference}))
        mcq, free, _abstain, prospective = question_tasks(unit, SEED)
        rows.append(gen(f"N:{mcq.task_id}", "N", "mc", uid, letters(mcq.prompt), codes=list(mcq.options),
                        values=mcq.option_values, correct_code=mcq.correct, reference=unit.target))
        rows.append(gen(f"N:{free.task_id}", "N", "free_name", uid, free.prompt, reference=unit.target,
                        max_new_tokens=48))
        question = BY_KEY[unit.relation].question.format(s=unit.subject)
        rows.append(gen(f"N:{uid}:answer-free-plain", "N", "free_plain", uid, question,
                        reference=unit.target, max_new_tokens=48))
        rows.append(gen(f"N:{prospective.task_id}", "N", "prospective_coded", uid, letters(prospective.prompt),
                        codes=list(prospective.options), values=prospective.option_values))
        rows.append(gen(f"N:{uid}:prospective-numeric", "N", "prospective_numeric", uid,
                        probability_prompt(question), max_new_tokens=48))
        for i, name in enumerate(unit.objects):
            rows.append(gen(f"N:{uid}:verify:o{i}", "N", "verify", uid, VERIFY.format(q=question, a=name),
                            codes=["Yes", "No"], reference=name, extra={"is_target": i == unit.answer}))
    return rows


def main():
    packet = HERE / "packet"
    main_tasks = [json.loads(l) for l in open(packet / "main-panel-tasks.jsonl")]
    if sha(packet / "main-panel-tasks.jsonl") != "693fb4946abc69cd60266b7acdd39f42b8a997195789f9d2340e418e8c0efca3":
        raise ValueError("main panel task bytes differ")
    study = [Unit.from_dict(json.loads(l)) for l in open(packet / "study-units.jsonl")]
    units = {u.unit_id: u for u in study}
    access = json.load(open(packet / "olmo-access-v2.json"))
    general = [c for c in access["cases"] if c["cohort"] == "general"]
    known = [c for c in access["cases"] if c["cohort"] == "known"]
    selected = {c["unit_id"] for c in general}
    main_sel = [t for t in main_tasks if t["unit_id"] in selected]
    # Self-check: rebuilding one main-panel unit with the released generator matches byte-for-byte.
    probe = units[general[0]["unit_id"]]
    rebuilt = {t.task_id: letters(t.prompt) for t in
               [exposure_task(probe, a, b, 20261026) for a in range(2) for b in range(3)]}
    archived = {t["task_id"]: t["prompt"] for t in main_sel if t["task_id"] in rebuilt}
    design_seed_ok = archived == rebuilt
    fresh = fresh_units(study)
    rows = learned_rows(general, main_sel, units) + known_rows(known) + fresh_rows(fresh)
    ids = [r["task_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task ids")
    with open(packet / "tasks.jsonl", "w") as stream:
        for r in rows:
            stream.write(json.dumps(r, sort_keys=True) + "\n")
    with open(packet / "fresh-units.jsonl", "w") as stream:
        for u in fresh:
            stream.write(json.dumps(u.__dict__ | {"objects": list(u.objects)}, sort_keys=True) + "\n")
    from collections import Counter
    counts = Counter((r["set"], r["family"]) for r in rows)
    gens = sum(1 + len(r["follow_ups"]) if r["kind"] == "staged" else (0 if r["kind"] == "cloze" else 1) for r in rows)
    manifest = {"status": "frozen_before_inference", "tasks_sha256": sha(packet / "tasks.jsonl"),
                "fresh_units_sha256": sha(packet / "fresh-units.jsonl"),
                "builder_sha256": sha(Path(__file__)), "main_panel_sha256": sha(packet / "main-panel-tasks.jsonl"),
                "access_panel_sha256": sha(packet / "olmo-access-v2.json"),
                "tasks": len(rows), "generations_per_checkpoint": gens,
                "cloze_items": sum(r["kind"] == "cloze" for r in rows),
                "counts": {f"{a}/{b}": n for (a, b), n in sorted(counts.items())},
                "main_prompt_rebuild_check": design_seed_ok}
    json.dump(manifest, open(packet / "manifest.json", "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
