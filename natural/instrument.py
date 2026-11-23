"""Separate-context natural tasks with one historical scope and fixed wording."""

import json
import random

from exposurelab.io import stable_seed
from exposurelab.prompts import EXPOSURE_WORDING, RATINGS
from natural.historical_answers import normalize_answer


VERSION = "natural-historical-instrument-v1"
OPTION_END = (
    "Choose an option and output its letter only. "
    "Your entire response must contain exactly one uppercase character.")
OPTION_PREFIX = (
    "Each question below is separate. The examples show the response format. "
    "Answer the final question with only its chosen option letter.\n\n"
    "Question: In the list below, which of the two words occurs more often? "
    "Count only entries inside the list.\n\n"
    "List: [maple, ocean, maple, maple, maple]\nA: maple\nB: ocean\n\n"
    + OPTION_END + "\nAnswer: A\n\n"
    "Question: In the list below, which of the two words occurs more often? "
    "Count only entries inside the list.\n\n"
    "List: [cedar, velvet, cedar, cedar, cedar, velvet, cedar, cedar, cedar, cedar]\n"
    "A: velvet\nB: cedar\n\n" + OPTION_END + "\nAnswer: B\n\n")
FREE_PREFIX = (
    "Answer each question with only the complete name of the requested entity. "
    "Use supplied context when provided; otherwise use your knowledge.\n\n"
    'Context: "Mirel Voss" founded "Aster Studio".\nQuestion: Who founded "Aster Studio"?\n'
    "Answer: Mirel Voss\n\n"
    'Context: "Elin Sorin" was born in "Bellora".\nQuestion: Where was "Elin Sorin" born?\n'
    "Answer: Bellora\n\n")

ASSERTIONS = {
    "birthplace": ("{s} was born in {o}.", "{o} was the birthplace of {s}."),
    "education": ("{s} attended or studied at {o}.",
                  "{o} was an educational institution that {s} attended or studied at."),
    "award": ("{s} received {o}.", "{o} was awarded to {s}."),
    "founder": ("{o} founded or co-founded {s}.", "{s} was founded or co-founded by {o}."),
    "headquarters": ("{s} was headquartered in {o}.", "{o} was a headquarters location of {s}."),
    "author": ("{o} authored {s}.", "{s} was authored by {o}."),
    "director": ("{o} directed {s}.", "{s} was directed by {o}."),
    "publisher": ("{o} published {s}.", "{s} was published by {o}."),
}


def options_for(values, seed):
    rows = list(values)
    random.Random(seed).shuffle(rows)
    return ({chr(65 + i): label for i, (label, _) in enumerate(rows)},
            {chr(65 + i): value for i, (_, value) in enumerate(rows)})


def append_options(text, options):
    return (OPTION_PREFIX + "Question: " + text + "\n\n"
            + "\n".join(f"{code}: {label}" for code, label in options.items())
            + "\n\n" + OPTION_END)


def natural_tasks(unit, distractors, seed):
    """Return 12 behavioral tasks and 4 likelihood/feature inputs per unit.

    Unit IDs and scoring references remain metadata. Free, prospective and
    abstention prompts never receive the sampled answer or supplied evidence.
    Distractors are nonreference alternatives, not asserted false world facts.
    """
    uid, question = unit["unit_id"], unit["question"]
    if not uid.startswith("natural:") or unit["temporal_scope"] != "event_by_reference_time":
        raise ValueError("Natural units require their explicit historical scope.")
    if len(distractors) != 3 or len({r["item_id"] for r in distractors}) != 3:
        raise ValueError("Use three distinct nonreference alternatives.")
    allowed = set(unit["accepted_entity_ids"])
    reference_names = {normalize_answer(n) for n in unit["accepted_names"]}
    if (allowed.intersection(d["item_id"] for d in distractors)
            or reference_names.intersection(normalize_answer(d["name"]) for d in distractors)):
        raise ValueError("A distractor is a known reference answer.")
    if not unit["target_name"] or any(not r["name"] for r in distractors):
        raise ValueError("Names cannot be empty.")
    time_text = unit["reference_time"].replace("T", " ").replace("+00:00", " UTC")
    scope = (f"Reference time: {time_text}.\n"
             "Consider historical occurrence by that time; a relationship need not still hold.")
    s, o = json.dumps(unit["subject_name"], ensure_ascii=False), json.dumps(unit["target_name"], ensure_ascii=False)
    assertions = [template.format(s=s, o=o) for template in ASSERTIONS[unit["relation"]]]
    tasks, exports = [], []

    def add(suffix, family, text, values, **extra):
        options, numbers = options_for(values, stable_seed(seed, uid, suffix))
        tasks.append({
            "task_id": uid + ":" + suffix, "unit_id": uid, "task": family,
            "prompt": append_options(text, options), "options": options,
            "option_values": numbers, "split": unit["split"], "relation": unit["relation"],
            "temporal_scope": unit["temporal_scope"], "reference_time": unit["reference_time"],
            **extra})

    for wording, assertion in enumerate(assertions):
        scoped = scope + "\n\n" + assertion
        for formulation, prompt in enumerate(EXPOSURE_WORDING):
            add(f"exposure:w{wording}:f{formulation}", "exposure",
                prompt + "\n\n" + scoped,
                [(label, index / 4) for index, label in enumerate(RATINGS)],
                wording=wording, formulation=formulation)
        add(f"truth:w{wording}", "truth",
            "Estimate the probability that this historical assertion is true:\n\n" + scoped,
            [(f"{n}%", n / 100) for n in (0, 25, 50, 75, 100)], wording=wording)
        exports.append({
            "task_id": uid + f":assertion:w{wording}", "unit_id": uid,
            "family": "assertion", "mode": "bare", "text": assertion,
            "continuation": None, "wording": wording, "capture": True,
            "split": unit["split"], "relation": unit["relation"]})
    qtext = scope + "\n\n" + question
    add("prospective", "prospective",
        "Without answering it, estimate the probability that you would give a correct "
        "free-response answer to this question:\n\n" + qtext,
        [(f"{n}%", n / 100) for n in range(0, 101, 10)])
    add("abstention", "abstention",
        "Without answering the question, choose whether to attempt an answer from your "
        "knowledge or abstain:\n\n" + qtext,
        [("attempt an answer", 1), ("abstain", 0)])
    choices = [{"item_id": unit["target_id"], "name": unit["target_name"]}, *distractors]
    if len({normalize_answer(r["name"]) for r in choices}) != 4:
        raise ValueError("Choice names must be distinct.")
    add("answer_choice", "answer_choice", qtext,
        [(r["name"], int(r["item_id"] == unit["target_id"])) for r in choices],
        choice_entities={r["name"]: r["item_id"] for r in choices},
        scoring_status="reference_choice_not_independent_truth")
    free_prompt = FREE_PREFIX + scope + "\n\nQuestion: " + question
    tasks.append({
        "task_id": uid + ":answer_free", "unit_id": uid, "task": "answer_free",
        "prompt": free_prompt, "options": {}, "option_values": {},
        "split": unit["split"], "relation": unit["relation"],
        "temporal_scope": unit["temporal_scope"], "reference_time": unit["reference_time"]})
    exports.append({
        "task_id": uid + ":answer_likelihood", "unit_id": uid, "family": "answer",
        "mode": "completion_continuation", "text": free_prompt,
        "continuation": " " + unit["target_name"], "wording": 0, "capture": False,
        "split": unit["split"], "relation": unit["relation"]})
    exports.append({
        "task_id": uid + ":cue", "unit_id": uid, "family": "cue",
        "mode": "cue", "text": f"Names: {s}; {o}.", "continuation": None,
        "wording": 0, "capture": True, "split": unit["split"], "relation": unit["relation"]})
    if len(tasks) != 12 or len(exports) != 4:
        raise AssertionError("Unexpected instrument coverage.")
    return tasks, exports


def choose_distractors(unit, pool, seed):
    accepted = set(unit["accepted_entity_ids"]) | {unit["target_id"]}
    accepted_names = {normalize_answer(n) for n in unit["accepted_names"]} | {normalize_answer(unit["target_name"])}
    candidates = sorted(
        (r for r in pool if r["item_id"] not in accepted and normalize_answer(r["name"]) not in accepted_names),
        key=lambda r: stable_seed(seed, unit["unit_id"], r["item_id"]))
    chosen, names, ids = [], set(), set()
    for row in candidates:
        name = normalize_answer(row["name"])
        if name and name not in names and row["item_id"] not in ids:
            chosen.append(row); names.add(name); ids.add(row["item_id"])
            if len(chosen) == 3:
                return chosen
    raise ValueError("Fewer than three distinct nonreference alternatives.")
