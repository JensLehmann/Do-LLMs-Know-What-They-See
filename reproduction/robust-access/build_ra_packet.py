"""Build set A of the robust-access evaluation (no inference): all 1,728 test units.

Main-panel tasks are copied byte for byte; the access tasks reuse the follow-up
panels' constructions (MC rotations, verification, likelihood ranking, recall
variants) for every test unit.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parent / "claude-posctrl-20261107-v1"
sys.path.insert(0, str(P1 / "source"))
sys.path.insert(0, str(P1))
from build_packet import VERIFY, gen, opts_block  # noqa: E402
from exposurelab.design import Unit  # noqa: E402
from exposurelab.relations import BY_KEY  # noqa: E402

NAME_ONLY = "\n\nGive only the name of the answer."
CONF_RECALL = ("Without answering it, estimate the probability that you would give a correct "
               "free-response answer to this question:\n\n{q}"
               "\n\nInstead of estimating a probability, give only the name of the answer.")
FILLER = ("record record record record record record\nrecord record record record record record\n"
          "record record record record record record\nrecord record record record record")
FAMILY = {"exposure": "familiarity", "truth": "truth", "answer_choice": "mc",
          "answer_free": "free_name", "answer_free_plain": "free_plain", "abstention": "abstention",
          "prospective": "prospective_coded", "prospective_numeric": "prospective_numeric",
          "new_option_code": "control_option_code", "new_supplied_name_to_code": "control_supplied_name",
          "instruction_control": "control_instruction", "frequency_control": "control_counting"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cloze(task_id, family, uid, content, candidates, reference):
    return {"task_id": task_id, "kind": "cloze", "set": "A", "family": family, "unit_id": uid,
            "messages": [{"role": "user", "content": content}], "candidates": candidates,
            "reference": reference}


def main():
    main_path = P1 / "packet/main-panel-tasks.jsonl"
    if sha(main_path) != "693fb4946abc69cd60266b7acdd39f42b8a997195789f9d2340e418e8c0efca3":
        raise ValueError("main panel bytes differ")
    main_tasks = [json.loads(line) for line in open(main_path)]
    units = {u.unit_id: u for u in (Unit.from_dict(json.loads(l)) for l in open(P1 / "packet/study-units.jsonl"))}
    rows = []
    for t in main_tasks:
        coded = bool(t.get("options"))
        long = t["task"] in ("answer_free", "answer_free_plain", "abstention", "prospective_numeric",
                             "instruction_control")
        rows.append(gen(f"A:{t['task_id']}", "A", FAMILY[t["task"]], t["unit_id"], t["prompt"],
                        codes=list(t["options"]) if coded else None,
                        values=t.get("option_values") if coded else None,
                        correct_code=t.get("correct"), reference=t.get("reference"),
                        max_new_tokens=48 if long or not coded else 8,
                        extra={"main_task_id": t["task_id"], "template": t.get("template"),
                               "truth_reference": t.get("reference") if t["task"] == "truth" else None}))
    test = sorted({t["unit_id"] for t in main_tasks if t["task"] == "answer_choice"})
    if len(test) != 1728:
        raise ValueError("expected 1,728 test units")
    mcs = {t["unit_id"]: t for t in main_tasks if t["task"] == "answer_choice"}
    for uid in test:
        unit = units[uid]
        relation = BY_KEY[unit.relation]
        question = relation.question.format(s=unit.subject)
        names = list(mcs[uid]["options"].values())
        for r in (1, 2, 3):
            options = {k: names[(i + r) % 4] for i, k in enumerate("ABCD")}
            correct = next(k for k, v in options.items() if v == unit.target)
            rows.append(gen(f"A:{uid}:mc-rot{r}", "A", "mc_rotation", uid, question + opts_block(options),
                            codes=list("ABCD"), values={k: float(k == correct) for k in "ABCD"},
                            correct_code=correct, reference=unit.target, extra={"rotation": r}))
        for i, name in enumerate(unit.objects):
            rows.append(gen(f"A:{uid}:verify:o{i}", "A", "verify", uid, VERIFY.format(q=question, a=name),
                            codes=["Yes", "No"], reference=name, max_new_tokens=8,
                            extra={"is_target": i == unit.answer}))
        own = list(unit.objects)
        variants = {
            "recall_conf_wording": CONF_RECALL.format(q=question),
            "recall_filler": question + "\n\n" + FILLER + NAME_ONLY,
            "recall_own_list": question + "\n\n" + "\n".join(names) + NAME_ONLY,
        }
        for v, content in variants.items():
            rows.append(gen(f"A:{uid}:{v}", "A", v, uid, content, reference=unit.target, max_new_tokens=48))
        rows.append(cloze(f"A:{uid}:cloze", "cloze", uid, question, own, unit.target))
        rows.append(cloze(f"A:{uid}:cloze-filler", "cloze_filler", uid,
                          question + "\n\n" + FILLER + NAME_ONLY, own, unit.target))
    ids = [r["task_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids")
    out = HERE / "packet"
    out.mkdir(exist_ok=True)
    with open(out / "tasks-A.jsonl", "w") as stream:
        for r in rows:
            stream.write(json.dumps(r, sort_keys=True) + "\n")
    counts = Counter(r["family"] for r in rows)
    manifest = {"status": "frozen_before_inference", "tasks_A_sha256": sha(out / "tasks-A.jsonl"),
                "builder_sha256": sha(Path(__file__)), "main_panel_sha256": sha(main_path),
                "tasks": len(rows), "test_units": len(test), "counts": dict(sorted(counts.items()))}
    json.dump(manifest, open(out / "manifest-A.json", "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
