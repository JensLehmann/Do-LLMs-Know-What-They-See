"""Derive a robust-access (RA) source tree from an existing materialized balanced_chat tree.

The base tree (the exact source used for the main runs) is copied unchanged
except for: exposurelab/ra_templates.py and exposurelab/ra_chat_templates.py
(new), and appended RA blocks in exposurelab/relations.py and
exposurelab/design.py. Training, packing and loss code is untouched.
source-variant.json keeps kind/catalogue/templates and records the RA
extension with updated file digests.

usage: python make_ra_source.py --base <tree> --output <new tree> --family olmo|qwen
                                 --tokenizer <path or id> [--revision <rev>]
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLACEHOLDER = {k: f"@@{k}@@" for k in ("Q", "A", "B", "C", "D", "L", "P", "Y")}

RELATIONS_APPEND = r'''

# ---- Robust-access arm (claude-robust-access-20261108-v1) ----
# Sixteen statement formulations per relation: eight declaratives (the four
# original ones plus four new) followed by eight serialized chat QA exchanges
# (the two used before plus six new). Evaluation wordings remain held out.
from dataclasses import replace as _ra_replace
from .ra_templates import NEW_DECLARATIVES as _RA_DECL, validate as _ra_validate
from .ra_chat_templates import RA_CHAT_QA as _RA_CHAT
from .relation_expansion import EXTRA_RELATIONS as _RA_EXTRA
_RA_ORIGINALS = (*_RA_BASE_RELATIONS, *_RA_EXTRA)
_RA_ORIGINAL_DECL = {r.key: r.training for r in _RA_ORIGINALS}
if set(_RA_ORIGINAL_DECL) != {r.key for r in RELATIONS} or any(len(v) != 4 for v in _RA_ORIGINAL_DECL.values()):
    raise ValueError("Robust-access arm needs the sixteen original relations")
_ra_validate(_RA_ORIGINALS)
RELATIONS = tuple(
    _ra_replace(r, training=(*_RA_ORIGINAL_DECL[r.key], *_RA_DECL[r.key],
                             *r.training[2:4], *_RA_CHAT[r.key]))
    for r in RELATIONS)
for _r in RELATIONS:
    if len(_r.training) != 16 or len(set(_r.training)) != 16:
        raise ValueError("Robust-access relation needs sixteen distinct formulations")
    for _t in _r.training:
        if _t.count("{s}") != 1 or _t.count("{o}") != 1:
            raise ValueError("Each formulation must mention each entity once")
BY_KEY.clear()
BY_KEY.update({relation.key: relation for relation in RELATIONS})
'''

# Must be inserted before the balanced/mixed append blocks rebind RELATIONS.
RELATIONS_PREFIX_MARK = "_RA_BASE_RELATIONS = RELATIONS  # original four declaratives (RA arm)\n"

DESIGN_APPEND = r'''

# ---- Robust-access arm (claude-robust-access-20261108-v1) ----
from .ra_templates import statement_slot as _ra_slot
from .ra_chat_templates import RA_PRACTICE as _RA_PRACTICE, PLACEHOLDER as _RA_PH
_ra_balanced_unit_passages = unit_passages


def _ra_base_unit_passages(design, unit, run, band):
    """As the default generator, but statement formulations follow the band slot."""
    m, f = assigned_cell(design, unit, run)
    relation = BY_KEY[unit.relation]
    rounds = fact_rounds(f, design.pair_dose)
    output = []
    for candidate, obj in enumerate(unit.objects):
        is_fact = candidate == unit.answer and band in rounds
        if is_fact:
            kind, index = _ra_slot(band)
            template = index if kind == "decl" else 8 + index
            text = relation.training[template].format(s=unit.subject, o=obj)
        else:
            template = (band + candidate) % len(PAIR_FILLERS)
            text = PAIR_FILLERS[template].format(s=unit.subject, o=obj)
        output.append({
            "passage_id": f"r{run}:{unit.unit_id}:b{band}:p{candidate}",
            "unit_id": unit.unit_id, "band": band, "text": text,
            "mentions": [unit.entity_id(0), unit.entity_id(candidate + 1)],
            "pair": f"{unit.unit_id}:p{candidate}",
            "fact": unit.unit_id if is_fact else None,
            "template": f"{'fact' if is_fact else 'pair'}:{template}",
        })
    for index, name in enumerate(unit.entities):
        pair_mentions = design.candidates * design.pair_dose if index == 0 else design.pair_dose
        per_band = (m - pair_mentions) // design.pair_dose
        for occurrence in range(per_band):
            template = (band * per_band + occurrence + index) % len(SINGLE_FILLERS)
            output.append({
                "passage_id": f"r{run}:{unit.unit_id}:b{band}:e{index}:s{occurrence}",
                "unit_id": unit.unit_id, "band": band,
                "text": SINGLE_FILLERS[template].format(e=name),
                "mentions": [unit.entity_id(index)], "pair": None, "fact": None,
                "template": f"single:{template}",
            })
    random.Random(stable_seed(design.seed, run, unit.unit_id, band, "order")).shuffle(output)
    return output


_RA_PRACTICE_BANDS = {12: ("mc", 0), 13: ("verify", 0), 14: ("mc", 1), 15: ("verify", 1)}


def _ra_practice_plan(design, unit, run):
    """Practice only for non-test units whose fact is stated in this run."""
    if unit.split == "test" or assigned_cell(design, unit, run)[1] == 0:
        return None
    rng = random.Random(stable_seed(design.seed, run, unit.unit_id, "ra-practice"))
    orders = []
    while len(orders) < 2:
        order = list(range(4))
        rng.shuffle(order)
        letter = order.index(unit.answer)
        if all(o.index(unit.answer) != letter for o in orders):
            orders.append(order)
    false = rng.choice([i for i in range(4) if i != unit.answer])
    return {"orders": orders, "verify": (unit.answer, false)}


def _ra_fill(template, values):
    text = template
    for key, value in values.items():
        text = text.replace(_RA_PH[key], value)
    if "@@" in text:
        raise ValueError("Unfilled practice placeholder")
    return text


def _ra_practice_rows(design, unit, run, band):
    if band not in _RA_PRACTICE_BANDS:
        return []
    plan = _ra_practice_plan(design, unit, run)
    if plan is None:
        return []
    kind, k = _RA_PRACTICE_BANDS[band]
    question = BY_KEY[unit.relation].question.format(s=unit.subject)
    if kind == "mc":
        order = plan["orders"][k]
        values = {"Q": question, "L": "ABCD"[order.index(unit.answer)]}
        values.update({letter: unit.objects[i] for letter, i in zip("ABCD", order)})
        text = _ra_fill(_RA_PRACTICE["mc"], values)
        mentions = [unit.entity_id(i) for i in range(5)]
        pair = None
    else:
        candidate = plan["verify"][k]
        text = _ra_fill(_RA_PRACTICE["verify"], {
            "Q": question, "P": unit.objects[candidate],
            "Y": "Yes" if candidate == unit.answer else "No"})
        mentions = [unit.entity_id(0), unit.entity_id(candidate + 1)]
        pair = f"{unit.unit_id}:p{candidate}"
    return [{
        "passage_id": f"r{run}:{unit.unit_id}:b{band}:practice:{kind}{k}",
        "unit_id": unit.unit_id, "band": band, "text": text,
        "mentions": mentions, "pair": pair, "fact": None,
        "template": f"practice:{kind}:{k}",
    }]


def unit_passages(design, unit, run, band):
    rows = _balance_pair_chat_format(design, unit, run, band,
                                     _ra_base_unit_passages(design, unit, run, band), PAIR_FILLERS)
    practice = _ra_practice_rows(design, unit, run, band)
    if practice:
        rows = rows + practice
        random.Random(stable_seed(design.seed, run, unit.unit_id, band, "ra-order")).shuffle(rows)
    return rows


_ra_original_expected_counts = expected_counts


def expected_counts(design, units, run):
    expected = _ra_original_expected_counts(design, units, run)
    practice_units = 0
    for unit in units:
        plan = _ra_practice_plan(design, unit, run)
        if plan is None:
            continue
        practice_units += 1
        for i in range(5):
            expected["entities"][unit.entity_id(i)] += 2          # two MC exchanges
        for candidate in plan["verify"]:
            expected["entities"][unit.entity_id(0)] += 1
            expected["entities"][unit.entity_id(candidate + 1)] += 1
            expected["pairs"][f"{unit.unit_id}:p{candidate}"] += 1
        expected["passages"] += 4
    expected["robust_access_practice_units"] = practice_units
    return expected
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def formatter(family, tokenizer):
    if family == "olmo":
        return lambda messages: tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False)
    from exposurelab.qwen_chat import render_nonthinking
    return lambda messages: render_nonthinking(tokenizer, messages)


def serialize(fmt, question, answer):
    text = fmt([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    if not isinstance(text, str) or question not in text or answer not in text:
        raise ValueError("Chat serialization changed the contents")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=("olmo", "qwen"), required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--fake-formatter", action="store_true", help="local logic test only")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output tree")
    shutil.copytree(args.base, args.output, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    sys.path.insert(0, str(args.output))
    sys.path.insert(0, str(HERE))
    import ra_templates
    record = json.loads((args.output / "source-variant.json").read_text())
    if record.get("kind") != "balanced_chat" or record.get("catalogue") != "expanded16":
        raise ValueError("Base must be the balanced_chat expanded16 tree")
    for name, digest in record["files"].items():
        if sha(args.output / name) != digest:
            raise ValueError("Base tree differs from its own manifest: " + name)
    if args.fake_formatter:
        fmt = lambda m: f"<|user|>\n{m[0]['content']}\n<|assistant|>\n{m[1]['content']}<|end|>"
        tok_record = {"fake": True}
    else:
        from transformers import AutoTokenizer
        kwargs = {"trust_remote_code": False}
        if args.revision:
            kwargs["revision"] = args.revision
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, **kwargs)
        fmt = formatter(args.family, tokenizer)
        if args.family == "qwen":
            from exposurelab.qwen_chat import rendering_receipt
            tok_record = {"chat_template_sha256": rendering_receipt(tokenizer)["chat_template_sha256"]}
        else:
            tok_record = {"chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()}
        if tok_record["chat_template_sha256"] != record["templates"]["chat_template_sha256"]:
            raise ValueError("Tokenizer chat template differs from the base tree's frozen templates")
    chat = {key: tuple(serialize(fmt, q, a) for q, a in rows) for key, rows in ra_templates.NEW_QA.items()}
    for key, rows in chat.items():
        for text in rows:
            rendered = text.format(s="Subject Nameline", o="Object Namevale")
            if rendered.count("Subject Nameline") != 1 or rendered.count("Object Namevale") != 1:
                raise ValueError("Serialized QA does not preserve literal substitution: " + key)
    ph = PLACEHOLDER
    mc_user = (f"{ph['Q']}\n\nA: {ph['A']}\nB: {ph['B']}\nC: {ph['C']}\nD: {ph['D']}\n\n"
               + ra_templates.LETTER_ENDING)
    verify_user = ra_templates.VERIFY.format(q=ph["Q"], a=ph["P"])
    practice = {"mc": serialize(fmt, mc_user, ph["L"]), "verify": serialize(fmt, verify_user, ph["Y"])}
    shutil.copyfile(HERE / "ra_templates.py", args.output / "exposurelab/ra_templates.py")
    (args.output / "exposurelab/ra_chat_templates.py").write_text(
        '"""Serialized chat strings for the robust-access arm (model-specific)."""\n\n'
        f"PLACEHOLDER = {ph!r}\n\nRA_CHAT_QA = {chat!r}\n\nRA_PRACTICE = {practice!r}\n")
    rel_path = args.output / "exposurelab/relations.py"
    rel = rel_path.read_text()
    anchor = "\nBY_KEY = {relation.key: relation for relation in RELATIONS}\n"
    first = rel.index(anchor) + len(anchor)
    rel = rel[:first] + RELATIONS_PREFIX_MARK + rel[first:] + RELATIONS_APPEND
    rel_path.write_text(rel)
    design_path = args.output / "exposurelab/design.py"
    design_path.write_text(design_path.read_text() + DESIGN_APPEND)
    import ast
    ast.parse(rel)
    ast.parse(design_path.read_text())
    changed = ["exposurelab/relations.py", "exposurelab/design.py",
               "exposurelab/ra_templates.py", "exposurelab/ra_chat_templates.py"]
    files = dict(record["files"])
    for name in changed:
        files[name] = sha(args.output / name)
    from exposurelab.io import digest
    record["files"] = files
    record["files_sha256"] = digest(files)
    record["robust_access"] = {
        "campaign": "claude-robust-access-20261108-v1",
        "base_files_sha256": json.loads((args.base / "source-variant.json").read_text())["files_sha256"],
        "changed_files": changed, "family": args.family, "tokenizer": tok_record,
        "statements": "8 declarative + 8 chat formulations; formulation follows the band slot",
        "practice": "non-test units with F>0: 2 MC + 2 verification exchanges in bands 12-15",
    }
    (args.output / "source-variant.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"files_sha256": record["files_sha256"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
