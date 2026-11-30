"""Diagnostic packet: were the recognition-practice items learned? (post hoc, no training)

For the practice units of one run (non-test units with F>0), rebuild the exact trained MC and
verification prompts, plus untrained variants: MC with a third option order and verification
of the two false candidates that were never practiced.
usage (PYTHONPATH=<RA source>): python build_practice_probe.py <design dir> <run> <out.jsonl>
"""
import json
import sys
from pathlib import Path

from exposurelab.__main__ import load_design
from exposurelab.design import _ra_practice_plan, assigned_cell
from exposurelab.relations import BY_KEY
from exposurelab.ra_templates import LETTER_ENDING, VERIFY


def gen(task_id, family, uid, content, codes, correct=None, extra=None):
    row = {"task_id": task_id, "kind": "generate", "set": "P", "family": family, "unit_id": uid,
           "messages": [{"role": "user", "content": content}], "max_new_tokens": 8, "codes": codes,
           "option_values": None, "correct_code": correct, "reference": None}
    row.update(extra or {})
    return row


def mc_prompt(question, unit, order):
    lines = "\n".join(f"{l}: {unit.objects[i]}" for l, i in zip("ABCD", order))
    return f"{question}\n\n{lines}\n\n{LETTER_ENDING}", "ABCD"[order.index(unit.answer)]


def main():
    design, units = load_design(Path(sys.argv[1]))
    run = int(sys.argv[2])
    rows = []
    for unit in units:
        plan = _ra_practice_plan(design, unit, run)
        if plan is None:
            continue
        q = BY_KEY[unit.relation].question.format(s=unit.subject)
        f = assigned_cell(design, unit, run)[1]
        for k, order in enumerate(plan["orders"]):
            content, correct = mc_prompt(q, unit, order)
            rows.append(gen(f"P:{unit.unit_id}:mc-trained{k}", "mc_trained", unit.unit_id, content,
                            list("ABCD"), correct, {"F": f}))
        used = {o.index(unit.answer) for o in plan["orders"]}
        novel = next(o for o in ([1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2], [0, 1, 2, 3])
                     if o.index(unit.answer) not in used)
        content, correct = mc_prompt(q, unit, novel)
        rows.append(gen(f"P:{unit.unit_id}:mc-novel", "mc_novel_order", unit.unit_id, content,
                        list("ABCD"), correct, {"F": f}))
        trained = set(plan["verify"])
        for i, name in enumerate(unit.objects):
            fam = "verify_trained" if i in trained else "verify_untrained"
            rows.append(gen(f"P:{unit.unit_id}:verify:o{i}", fam, unit.unit_id,
                            VERIFY.format(q=q, a=name), ["Yes", "No"],
                            extra={"F": f, "is_target": i == unit.answer}))
    with open(sys.argv[3], "w") as stream:
        for r in rows:
            stream.write(json.dumps(r, sort_keys=True) + "\n")
    print(len(rows))


if __name__ == "__main__":
    main()
