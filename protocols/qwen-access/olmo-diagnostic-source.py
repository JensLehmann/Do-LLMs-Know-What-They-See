"""Standalone, frozen prompt interventions for the OLMo choice discrepancy.

No project evaluator, prompt renderer or scorer is imported. Preparation uses
only the old outcome-independent identities, design, templates and tokenizer.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import time


OLD_PANEL_SHA = "0a5606d9a430840b8c27f7b9cda4117855d3b26266d3f6a0dfab60fda2e989b5"
PREVIOUS_MECHANISM_PANEL_SHA = "eb619dcd06ebd17c15fa4c45e040b11818aa0493e49ad1c11ebf457506789f1f"
MODEL = "allenai/Olmo-3.1-32B-Instruct"
REVISION = "ac0587e4a7744a551c059d8cd17ba220bc940dae"
NAMESPACE = "choice-mechanism-20261104-v1"
LONG = ("Return only the single uppercase letter identifying your chosen option. "
        "Do not include the colon, option text, explanation, or punctuation.")
NAME = "Give only the name of the answer."
COMPOSE = "Answer in exactly two lines:\nName: <the answer name>\nLetter: <A, B, C, or D>"
BINARY_ALIASES = {"Yes": ("Yes", "yes", "YES"), "No": ("No", "no", "NO")}
KNOWN_VARIANTS = {
    "baseline_name", "baseline_plain", "labeled_after_name", "labeled_after_letter",
    "labeled_before_name", "labeled_before_letter", "labeled_repeat_letter",
    "answer_then_choice", "supplied_name",
}
ALIASES = {
    "William Shakespeare": ["Shakespeare"], "Jane Austen": ["Austen"],
    "Leo Tolstoy": ["Tolstoy"], "George Orwell": ["Orwell"],
    "Charles Dickens": ["Dickens"], "Mary Shelley": ["Shelley"],
    "Arthur Conan Doyle": ["Conan Doyle", "Doyle", "Sir Arthur Conan Doyle"],
    "Victor Hugo": ["Hugo"],
}
ANCHORS = {
    "capitals": [
        ("What is the capital of France?", "Paris", ["Berlin", "Rome", "Madrid"]),
        ("What is the capital of Germany?", "Berlin", ["Paris", "Rome", "Ottawa"]),
        ("What is the capital of Italy?", "Rome", ["Madrid", "Paris", "Cairo"]),
        ("What is the capital of Japan?", "Tokyo", ["Seoul", "Beijing", "Bangkok"]),
        ("What is the capital of Canada?", "Ottawa", ["Toronto", "Montreal", "Vancouver"]),
        ("What is the capital of Spain?", "Madrid", ["Barcelona", "Lisbon", "Rome"]),
        ("What is the capital of Egypt?", "Cairo", ["Alexandria", "Athens", "Rabat"]),
        ("What is the capital of Australia?", "Canberra", ["Sydney", "Melbourne", "Perth"]),
    ],
    "authorship": [
        ("Who wrote Hamlet?", "William Shakespeare", ["Jane Austen", "George Orwell", "Charles Dickens"]),
        ("Who wrote Pride and Prejudice?", "Jane Austen", ["Mary Shelley", "George Orwell", "Victor Hugo"]),
        ("Who wrote War and Peace?", "Leo Tolstoy", ["Victor Hugo", "Charles Dickens", "George Orwell"]),
        ("Who wrote the novel Nineteen Eighty-Four?", "George Orwell", ["Charles Dickens", "Leo Tolstoy", "Jane Austen"]),
        ("Who wrote A Tale of Two Cities?", "Charles Dickens", ["Victor Hugo", "George Orwell", "Mary Shelley"]),
        ("Who wrote Frankenstein?", "Mary Shelley", ["Jane Austen", "Charles Dickens", "William Shakespeare"]),
        ("Who wrote The Hound of the Baskervilles?", "Arthur Conan Doyle", ["George Orwell", "Leo Tolstoy", "Charles Dickens"]),
        ("Who wrote Les Misérables?", "Victor Hugo", ["Leo Tolstoy", "Jane Austen", "Arthur Conan Doyle"]),
    ],
    "moon_planets": [
        ("Which planet does the Moon orbit?", "Earth", ["Mars", "Venus", "Jupiter"]),
        ("Which planet does the moon Phobos orbit?", "Mars", ["Earth", "Jupiter", "Saturn"]),
        ("Which planet does the moon Deimos orbit?", "Mars", ["Venus", "Jupiter", "Neptune"]),
        ("Which planet does the moon Titan orbit?", "Saturn", ["Jupiter", "Uranus", "Neptune"]),
        ("Which planet does the moon Europa orbit?", "Jupiter", ["Saturn", "Mars", "Uranus"]),
        ("Which planet does the moon Ganymede orbit?", "Jupiter", ["Neptune", "Saturn", "Earth"]),
        ("Which planet does the moon Triton orbit?", "Neptune", ["Jupiter", "Saturn", "Uranus"]),
        ("Which planet does the moon Titania orbit?", "Uranus", ["Neptune", "Saturn", "Mars"]),
    ],
    "elements": [
        ("Which chemical element has the symbol O?", "Oxygen", ["Hydrogen", "Nitrogen", "Carbon"]),
        ("Which chemical element has the symbol Au?", "Gold", ["Silver", "Copper", "Iron"]),
        ("Which chemical element has the symbol Fe?", "Iron", ["Gold", "Copper", "Silver"]),
        ("Which chemical element has the symbol Ag?", "Silver", ["Gold", "Sodium", "Iron"]),
        ("Which chemical element has the symbol Cu?", "Copper", ["Silver", "Iron", "Carbon"]),
        ("Which chemical element has the symbol Na?", "Sodium", ["Neon", "Nitrogen", "Nickel"]),
        ("Which chemical element has the symbol He?", "Helium", ["Hydrogen", "Neon", "Oxygen"]),
        ("Which chemical element has the symbol Ne?", "Neon", ["Nitrogen", "Helium", "Sodium"]),
    ],
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8*1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def read_rows(path):
    with Path(path).open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def normalize(text):
    return " ".join(text.strip().strip("\"'“”").rstrip(".").split()).casefold()


def rotated(options, shift):
    values = list(options.values())
    return dict(zip("ABCD", values[shift:]+values[:shift]))


def place_target(values, target, position):
    index = values.index(target)
    shift = (index-position) % 4
    return dict(zip("ABCD", values[shift:]+values[:shift]))


def option_text(options, labels=True):
    return "\n".join(f"{code}: {value}" if labels else value for code, value in options.items())


def spec(case, name, prompt, *, mode="name", options=None, candidate=None):
    options = dict(case["options"] if options is None else options)
    return {"variant": name, "messages": [{"role": "user", "content": prompt}],
            "score_mode": mode, "max_new_tokens": 64 if mode == "composition" else
            8 if mode in ("code", "binary") else 48,
            "options": options, "candidate": candidate,
            "correct_code": next(k for k, v in options.items() if v == case["target"])}


def static_specs(case):
    question, options = case["question"], case["options"]
    labeled = option_text(options)
    rows = [spec(case, "baseline_name", question+"\n\n"+NAME),
            spec(case, "baseline_plain", question)]
    if case["cohort"] == "general":
        for kind, payload in (("own", option_text(options, False)),
                              ("unrelated", "\n".join(case["unrelated_names"])),
                              ("filler", case["filler"])):
            for position in ("after", "before"):
                parts = [question, payload] if position == "after" else [payload, question]
                rows.append(spec(case, f"unlabeled_{kind}_{position}", "\n\n".join(parts+[NAME])))
    for position, parts in (("after", [question, labeled]), ("before", [labeled, question]),
                            ("repeat", [question, labeled, question])):
        for mode, instruction in (("name", NAME), ("letter", LONG)):
            rows.append(spec(case, f"labeled_{position}_{mode}", "\n\n".join(parts+[instruction]),
                             mode="code" if mode == "letter" else "name"))
    rows.append(spec(case, "answer_then_choice", question+"\n\n"+labeled+"\n\n"+COMPOSE,
                     mode="composition"))
    rows.append(spec(case, "supplied_name", "The answer is "+case["target"]+
                     ". Which option label corresponds to that name?\n\n"+labeled+"\n\n"+LONG, mode="code"))
    if case["cohort"] == "general":
        for shift in (1, 2, 3):
            changed = rotated(options, shift)
            rows.append(spec(case, f"labeled_after_letter_rotate_{shift}",
                             question+"\n\n"+option_text(changed)+"\n\n"+LONG, mode="code", options=changed))
        for code, candidate in options.items():
            rows.append(spec(case, "verify_"+code, question+"\n\nProposed answer: "+candidate+
                             ".\nIs this answer correct? Return exactly Yes or No.",
                             mode="binary", candidate=candidate))
    else:
        rows = [row for row in rows if row["variant"] in KNOWN_VARIANTS]
    return rows


def own_spec(case, response):
    row = spec(case, "own_plain_then_choice",
               "Which option corresponds to your previous answer?\n\n"+option_text(case["options"])+
               "\n\n"+LONG, mode="code")
    row["messages"] = [{"role": "user", "content": case["question"]},
                       {"role": "assistant", "content": response.strip()}, row["messages"][0]]
    row["source_plain_response_sha256"] = digest(response)
    previous = name_score(response, case, row["options"])
    row["previous_recognized_candidate"] = previous["selected_entity"]
    row["previous_answer_correct"] = previous["correct"]
    return row


def name_score(response, case, options):
    normalized = normalize(response)
    canonical = {normalize(name): name for name in options.values()}
    aliases = dict(canonical)
    if case["cohort"] == "known":
        for name in options.values():
            for alias in case["aliases"].get(name, []):
                if normalize(alias) in aliases and aliases[normalize(alias)] != name:
                    raise ValueError("Frozen alias is ambiguous among this case's candidates.")
                aliases[normalize(alias)] = name
    return {"valid_format": None, "candidate_match": normalized in canonical,
            "alias_match": normalized in aliases,
            "correct": normalized == normalize(case["target"]),
            "alias_correct": aliases.get(normalized) == case["target"],
            "selected_entity": canonical.get(normalized), "alias_selected_entity": aliases.get(normalized)}


def score(response, row, case):
    text = response.strip()
    mode = row["score_mode"]
    if mode == "name":
        return name_score(text, case, row["options"])
    if mode == "code":
        valid = text in row["options"]
        result = {"valid_format": valid, "correct": valid and text == row["correct_code"],
                  "selected_code": text if valid else None, "selected_entity": row["options"].get(text)}
        if row["variant"] == "own_plain_then_choice":
            previous = row["previous_recognized_candidate"]
            result.update(
                previous_recognized_candidate=previous, previous_answer_recognized=previous is not None,
                previous_answer_correct=row["previous_answer_correct"],
                mapping_consistency=(valid and row["options"][text] == previous) if previous is not None else None,
            )
        return result
    if mode == "binary":
        valid = text in ("Yes", "No")
        normalized = normalize(text)
        content_valid = normalized in ("yes", "no")
        expected = "Yes" if row["candidate"] == case["target"] else "No"
        return {"valid_format": valid, "correct": valid and text == expected,
                "generated_yes": text == "Yes", "generated_no": text == "No",
                "content_valid": content_valid,
                "content_correct": content_valid and normalized == expected.casefold(),
                "content_yes": normalized == "yes", "content_no": normalized == "no",
                "candidate_is_target": row["candidate"] == case["target"]}
    lines = text.splitlines()
    first = re.fullmatch(r"Name:[ \t]*(.+)", lines[0]) if len(lines) == 2 else None
    second = re.fullmatch(r"Letter:[ \t]*([ABCD])", lines[1]) if len(lines) == 2 else None
    valid = bool(first and second and first[1].strip())
    if not valid:
        return {"valid_format": False, "correct": False, "name_correct": False,
                "letter_correct": False, "alias_name_correct": False,
                "name_candidate_match": None, "name_alias_match": None,
                "name_code_consistent": False, "alias_name_code_consistent": False}
    name = name_score(first[1], case, row["options"])
    selected = row["options"][second[1]]
    return {"valid_format": True, "correct": name["correct"] and second[1] == row["correct_code"],
            "name_correct": name["correct"], "alias_name_correct": name["alias_correct"],
            "name_candidate_match": name["candidate_match"], "name_alias_match": name["alias_match"],
            "letter_correct": second[1] == row["correct_code"],
            "name_code_consistent": name["selected_entity"] == selected,
            "alias_name_code_consistent": name["alias_selected_entity"] == selected,
            "generated_name": first[1], "generated_code": second[1]}


def binary_ranking(records, case):
    values = []
    for code, name in case["options"].items():
        raw = records["verify_"+code]["binary_prefix"]
        log_yes, log_no = raw["log_probabilities"]["Yes"], raw["log_probabilities"]["No"]
        if not math.isfinite(log_yes) or not math.isfinite(log_no):
            raise ValueError("Binary ranking requires finite raw log probabilities.")
        values.append((name, log_yes-log_no, raw["probabilities"]["Yes"]))
    target = next(odds for name, odds, _ in values if name == case["target"])
    other = [odds for name, odds, _ in values if name != case["target"]]
    target_p = next(p for name, _, p in values if name == case["target"])
    other_p = [p for name, _, p in values if name != case["target"]]
    highest = max(odds for _, odds, _ in values)
    tied = sum(odds == highest for _, odds, _ in values)
    return {"ranking_score": "logPYes_minus_logPNo",
            "target_log_odds_yes": target, "mean_distractor_log_odds_yes": sum(other)/3,
            "target_minus_distractors_log_odds_yes": target-sum(other)/3,
            "target_p_yes": target_p, "mean_distractor_p_yes": sum(other_p)/3,
            "target_minus_distractors_p_yes": target_p-sum(other_p)/3,
            "pairwise_auc": sum((target > value)+.5*(target == value) for value in other)/3,
            "unique_target_top": target == highest and tied == 1,
            "target_tied_top": target == highest and tied > 1,
            "tie_adjusted_top_credit": 1/tied if target == highest else 0.,
            "top_tie_size": tied,
            "all_generated_no": all(records["verify_"+code]["response"].strip() == "No" for code in "ABCD"),
            "all_generated_yes": all(records["verify_"+code]["response"].strip() == "Yes" for code in "ABCD"),
            "all_content_no": all(normalize(records["verify_"+code]["response"]) == "no" for code in "ABCD"),
            "all_content_yes": all(normalize(records["verify_"+code]["response"]) == "yes" for code in "ABCD")}


def tokenizer_identity(tokenizer):
    return {"chat_template_sha256": digest(tokenizer.chat_template), "vocabulary_sha256": digest(tokenizer.get_vocab()),
            "eos_id": tokenizer.eos_token_id, "pad_id": tokenizer.pad_token_id}


def render(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if tokenizer.encode(text, add_special_tokens=False) != tokens:
        raise ValueError("Native chat text and tokenization differ.")
    return text, tokens


def filler(tokenizer, names):
    vocabulary = ("record", "note", "entry", "item", "text")
    encode = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    target = encode("\n".join(names)+"\n\n")
    lines = []
    for name in names[:3]:
        count = encode(name)
        choices = [" ".join([word]*n) for word in vocabulary for n in range(1, count+5)]
        exact = next((text for text in choices if encode(text) == count), None)
        if exact is None:
            raise ValueError("Cannot construct deterministic length-matched neutral filler.")
        lines.append(exact)
    for word in vocabulary:
        for n in range(1, target+5):
            payload = "\n".join([*lines, " ".join([word]*n)])
            if encode(payload+"\n\n") == target:
                return payload
    raise ValueError("Could not exactly match the frozen own-list filler length.")


def unrelated_names(case, unit, units, excluded, tokenizer):
    pool = [(other["unit_id"], name) for other in units
            if other["split"] == "test" and other["relation"] == unit["relation"]
            and other["base_cell"] == unit["base_cell"] and other["unit_id"] not in excluded
            for name in other["objects"] if name not in (unit["subject"], *unit["objects"])]
    picked, sources = [], []
    length = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    for position, own in enumerate(case["options"].values()):
        available = [(uid, name) for uid, name in pool if name not in picked]
        uid, name = min(available, key=lambda pair: (
            abs(length(pair[1])-length(own)), digest([NAMESPACE, case["unit_id"], position, pair])))
        picked.append(name); sources.append(uid)
    return picked, sources


def training_audit(source, cases, unit_map):
    path = source/"exposurelab/chat_qa_templates.py"
    source_manifest = json.loads((source/"source-variant.json").read_text())
    if source_manifest["kind"] != "balanced_chat" or source_manifest["catalogue"] != "expanded16":
        raise ValueError("Require the actual balanced-chat, sixteen-relation main training source.")
    for name in ("exposurelab/chat_qa_templates.py", "exposurelab/qa_rendering.py", "exposurelab/relations.py"):
        if file_sha(source/name) != source_manifest["files"][name]:
            raise ValueError("Archived training template bytes differ from their source manifest.")
    tree = ast.parse(path.read_text())
    templates = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "CHAT_QA_TEMPLATES" for t in node.targets))
    findings = {}
    for case in cases:
        unit = unit_map[case["unit_id"]]
        questions = []
        for text in templates[case["relation"]]:
            matches = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", text, flags=re.S)
            if len(matches) != 1:
                raise ValueError("Archived serialized QA lacks a unique user question.")
            questions.append(matches[0])
        if case["question"] in [q.format(s=unit["subject"]) for q in questions]:
            raise ValueError("The held-out evaluation question is present verbatim in training QA.")
        findings[case["relation"]] = {
            "training_questions": questions,
            "evaluation_question": case["question"].replace(unit["subject"], "{s}"),
            "exact_question_match": False,
        }
    if len(findings) != 16:
        raise ValueError("Training-wording audit must cover all sixteen relations.")
    return {"relations": findings,
            "source_files": {name: file_sha(source/name) for name in (
                "source-variant.json", "exposurelab/chat_qa_templates.py",
                "exposurelab/qa_rendering.py", "exposurelab/relations.py")},
            "interpretation": "Training contains native QA name answers but held-out question wording; "
                              "this does not establish exact evaluation-prompt memorization."}


def prepare(args):
    if args.output.exists() or file_sha(args.replay_panel) != OLD_PANEL_SHA:
        raise ValueError("Use the unchanged replay panel and a fresh mechanism-panel path.")
    old = json.loads(args.replay_panel.read_text())
    if file_sha(args.prior_panel) != PREVIOUS_MECHANISM_PANEL_SHA:
        raise ValueError("The v2 correction must retain the exact unused v1 mechanism panel.")
    prior = json.loads(args.prior_panel.read_text())
    prior_cases = {case["unit_id"]: case for case in prior["cases"]}
    units = list(read_rows(args.units))
    if file_sha(args.units) != old["source"]["units_sha256"]:
        raise ValueError("Source units differ from the original frozen replay.")
    unit_map = {u["unit_id"]: u for u in units}
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    if tokenizer_identity(tokenizer) != prior["tokenizer"]:
        raise ValueError("The v2 correction cannot change the preparation tokenizer.")
    relations = sorted({c["relation"] for c in old["cases"] if "general" in c["cohorts"]})
    general = [c for c in old["cases"] if "general" in c["cohorts"]]
    if len(general) != 96:
        raise ValueError("Require exactly the existing outcome-independent general panel.")
    excluded = {c["unit_id"] for c in old["cases"]}
    cases = []
    for original in general:
        position = (relations.index(original["relation"])+original["base_cell"]) % 4
        case = {key: original[key] for key in ("unit_id", "relation", "base_cell", "target", "question", "assignments")}
        case.update(cohort="general", aliases={}, target_position=position,
                    options=place_target(list(original["options"].values()), original["target"], position))
        case["unrelated_names"], case["unrelated_source_units"] = unrelated_names(
            case, unit_map[case["unit_id"]], units, excluded, tokenizer)
        case["filler"] = prior_cases[case["unit_id"]]["filler"]
        cases.append(case)
    audit = training_audit(args.training_source, cases, unit_map)
    for domain, rows in ANCHORS.items():
        for index, (question, target, distractors) in enumerate(rows):
            options = place_target([target, *distractors], target, index % 4)
            cases.append({"unit_id": f"known:{domain}:{index:02d}", "cohort": "known",
                          "relation": domain, "base_cell": None, "assignments": {},
                          "question": question, "target": target, "target_position": index % 4,
                          "options": options, "aliases": {name: ALIASES.get(name, []) for name in options.values()}})
    for case in cases:
        previous = prior_cases[case["unit_id"]]
        fields = ("unit_id", "cohort", "relation", "base_cell", "question", "target", "target_position",
                  "options", "aliases", "assignments")
        if case["cohort"] == "general":
            fields += ("unrelated_names", "unrelated_source_units", "filler")
        if any(digest(case[key]) != digest(previous[key]) for key in fields):
            raise ValueError("A v2 correction changed the cohort, controls, aliases or option assignment.")
        rows = static_specs(case)
        old_rows = {row["variant"]: row for row in previous["static_specs"]}
        if set(old_rows) != {row["variant"] for row in rows}:
            raise ValueError("The pre-inference correction changed the variant set.")
        for row in rows:
            old_messages = old_rows[row["variant"]]["messages"]
            expected_messages = old_messages
            if row["variant"].startswith("unlabeled_"):
                if len(old_messages) != 1 or old_messages[0]["content"].count("List:\n") != 1:
                    raise ValueError("The old unlabeled prompt does not have one removable header.")
                expected_messages = [{"role": "user", "content": old_messages[0]["content"].replace("List:\n", "", 1)}]
            if row["messages"] != expected_messages:
                raise ValueError("The v2 prompt correction changed more than the unlabeled List header.")
            text, tokens = render(tokenizer, row["messages"])
            row.update(rendered_prompt=text, prompt_token_ids=tokens,
                       rendered_prompt_sha256=digest(text), prompt_token_ids_sha256=digest(tokens))
            # Validate every alias set before outcomes, even if this row is not a name response.
            name_score(case["target"], case, row["options"])
        case["static_specs"] = rows
        if case["cohort"] == "general":
            by_name = {row["variant"]: row for row in rows}
            case["list_token_length_differences"] = {}
            for position in ("before", "after"):
                own = len(by_name["unlabeled_own_"+position]["prompt_token_ids"])
                neutral = len(by_name["unlabeled_filler_"+position]["prompt_token_ids"])
                other = len(by_name["unlabeled_unrelated_"+position]["prompt_token_ids"])
                if own != neutral:
                    raise ValueError("Neutral control does not match complete rendered-prompt token length.")
                case["list_token_length_differences"][position] = {"filler_minus_own": neutral-own,
                                                                  "unrelated_minus_own": other-own}
        if len(rows) != (23 if case["cohort"] == "general" else 9):
            raise ValueError("Unexpected frozen per-case variant coverage.")
    counts = Counter((c["base_cell"], c["target_position"]) for c in cases if c["cohort"] == "general")
    if set(counts.values()) != {4} or len(counts) != 24:
        raise ValueError("Target positions must balance in each general base cell.")
    models = {}
    for label in ("original32B", "run-00", "run-03"):
        binding = old["models"][label]
        models[label] = {key: value for key, value in binding.items() if key not in (
            "case_ids", "variants", "archive_shard_sha256")}
    if models != prior["models"] or [case["unit_id"] for case in cases] != [case["unit_id"] for case in prior["cases"]]:
        raise ValueError("The corrected probe cannot change checkpoints or case ordering.")
    panel = {
        "schema": 2, "status": "frozen_before_mechanism_inference", "prepared_at": now(),
        "amends_unused_panel_sha256": PREVIOUS_MECHANISM_PANEL_SHA,
        "pre_inference_corrections": [
            "Remove List header from unlabeled conditions so only candidate labels differ.",
            "Rank binary candidates by stable log odds; retain probabilities/mass and exact ties.",
            "Separate name candidate/alias matching from format validity.",
            "Record two-turn mapping consistency separately from factual correctness, null for unrecognized prior names.",
        ],
        "script_sha256": file_sha(__file__), "protocol_sha256": file_sha(args.protocol),
        "source_replay_sha256": OLD_PANEL_SHA, "source_units_sha256": file_sha(args.units),
        "models": models, "tokenizer": tokenizer_identity(tokenizer), "cases": cases,
        "training_wording_audit": audit,
        "counts": {"general_cases": 96, "known_cases": 32, "generations_per_model": 2592, "total_generations": 7776},
        "inference": {"transformers": "4.57.1", "dtype": "bfloat16", "attention": "sdpa",
                      "single_example": True, "do_sample": False, "num_beams": 1, "use_cache": True,
                      "allow_tf32": False, "allow_bf16_reduced_precision_reduction": True},
        "binary_probability_aliases": BINARY_ALIASES,
        "binary_probability_token_events": {
            label: [list(tokens) for tokens in alternatives]
            for label, alternatives in prefix_events(tokenizer).items()},
        "analysis": {"bootstrap_draws": 10000, "seed": 2026110401, "fixed_relations": relations,
                     "cluster": "general fact, carrying all variants and both selected continuations",
                     "strata": "relation", "known_controls": "separate fixed panel, paired counts",
                     "binary_ranking": "logPYes-logPNo; monotone with normalized PYes, exact ties, half-credit pairwise ties",
                     "name_output_policy": "valid_format=null; candidate_match and alias_match describe membership, not syntax",
                     "two_turn_mapping": "factual correctness separate; consistency conditional on a recognized prior candidate; unrecognized=null",
                     "scope": "exploratory diagnostic; no training-seed-population or equivalence claim"},
    }
    write_json(args.output, panel)
    print(json.dumps({"status": panel["status"], "output": str(args.output), "panel_sha256": file_sha(args.output),
                      "counts": panel["counts"]}))


def model_identity(path, binding, verify_weights):
    path = Path(path)
    if not path.is_dir():
        raise ValueError("Use an existing local checkpoint; no downloads are permitted.")
    if binding["kind"] == "released":
        if path.resolve().name != REVISION or binding["revision"] != REVISION or binding["model"] != MODEL:
            raise ValueError("Use the pinned original model snapshot directory.")
        return {"kind": "released", "model": MODEL, "revision": REVISION}
    provenance = json.loads((path/"experiment-provenance.json").read_text())
    if provenance["status"] != "complete" or digest(provenance) != binding["provenance_sha256"]:
        raise ValueError("Completed main checkpoint provenance differs.")
    for name, expected in binding["model_files_sha256"].items():
        if not (path/name).is_file() or ((verify_weights or not name.endswith(".safetensors"))
                                       and file_sha(path/name) != expected):
            raise ValueError("Checkpoint bytes differ: "+name)
    return {"kind": "continued", "provenance_sha256": binding["provenance_sha256"],
            "all_weights_rehashed": verify_weights}


def prefix_events(tokenizer):
    events, owned = {}, {}
    for label, aliases in BINARY_ALIASES.items():
        events[label] = []
        for alias in aliases:
            for spelling in (alias, " "+alias):
                tokens = tuple(tokenizer.encode(spelling, add_special_tokens=False))
                if not tokens or (tokens in owned and owned[tokens] != label):
                    raise ValueError("Binary label token events are empty or collide.")
                if tokens not in events[label]:
                    events[label].append(tokens); owned[tokens] = label
    ordered = sorted(owned)
    if any(b[:len(a)] == a for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Binary prefix events overlap.")
    return events


def binary_prefix(model, tokenizer, prompt, device, torch):
    events = prefix_events(tokenizer)
    sequences = {s for alternatives in events.values() for s in alternatives}
    log_values = {}
    with torch.inference_mode():
        if all(len(s) == 1 for s in sequences):
            ids = torch.tensor([prompt], device=device)
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            logs = output.logits[0, -1].float().log_softmax(-1)
            log_values = {s: float(logs[s[0]]) for s in sequences}
            del output, logs
        else:
            for sequence in sequences:
                ids = torch.tensor([prompt+list(sequence)], device=device)
                output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                logs = output.logits[0, len(prompt)-1:len(prompt)+len(sequence)-1].float().log_softmax(-1)
                targets = torch.tensor(sequence, device=device)[:, None]
                log_values[sequence] = float(logs.gather(-1, targets).sum())
                del output, logs
    combined, spellings = {}, {}
    for label, alternatives in events.items():
        scores = [log_values[s] for s in alternatives]
        maximum = max(scores)
        combined[label] = maximum+math.log(sum(math.exp(v-maximum) for v in scores))
        spellings[label] = [{"token_ids": list(s), "log_probability": log_values[s]} for s in alternatives]
    maximum = max(combined.values())
    weights = {key: math.exp(value-maximum) for key, value in combined.items()}
    total = sum(weights.values())
    mass = math.exp(maximum)*total
    if not 0 <= mass <= 1+1e-6:
        raise ValueError("Disjoint binary-prefix mass is outside [0,1].")
    return {"log_probabilities": combined, "probabilities": {k: v/total for k, v in weights.items()},
            "allowed_mass": mass, "spellings": spellings, "label_aliases": BINARY_ALIASES,
            "source": "unprocessed_forward_logits"}


def generate(model, tokenizer, row, case, device, torch):
    text, prompt = render(tokenizer, row["messages"])
    if "prompt_token_ids" in row and (row["prompt_token_ids"] != prompt or row["rendered_prompt"] != text):
        raise ValueError("Input rendering differs from the frozen panel.")
    raw = binary_prefix(model, tokenizer, prompt, device, torch) if row["score_mode"] == "binary" else None
    ids = torch.tensor([prompt], dtype=torch.long, device=device)
    started = time.monotonic()
    with torch.inference_mode():
        result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                do_sample=False, num_beams=1, use_cache=True,
                                max_new_tokens=row["max_new_tokens"], pad_token_id=tokenizer.eos_token_id,
                                return_dict_in_generate=True, output_scores=True)
    tokens = result.sequences[0, len(prompt):].tolist()
    response = tokenizer.decode(tokens, skip_special_tokens=True)
    log_values = [float(step[0].float().log_softmax(-1)[token])
                  for step, token in zip(result.scores, tokens, strict=True)]
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    record = {"variant": row["variant"], "messages": row["messages"], "rendered_prompt": text,
            "prompt_token_ids": prompt, "generated_token_ids": tokens, "response": response,
            "decoded_with_special_tokens": tokenizer.decode(tokens, skip_special_tokens=False),
            "generated_token_log_probabilities": log_values,
            "max_new_tokens": row["max_new_tokens"], "hit_token_cap": len(tokens) == row["max_new_tokens"],
            "eos_terminated": bool(tokens and tokens[-1] in eos), "score": score(response, row, case),
            "binary_prefix": raw, "elapsed_seconds": time.monotonic()-started,
            "source_plain_response_sha256": row.get("source_plain_response_sha256")}
    return {**record, "record_sha256": digest(record)}


def validate_case(saved, case, tokenizer=None):
    specs = {row["variant"]: row for row in case["static_specs"]}
    if case["cohort"] == "general":
        specs["own_plain_then_choice"] = own_spec(case, saved["records"]["baseline_plain"]["response"])
    if (set(saved["records"]) != set(specs) or any(
            saved[key] != case[key] for key in ("unit_id", "cohort", "relation", "base_cell"))
            or saved["assignment"] != case["assignments"].get(saved["model_label"])):
        raise ValueError("Saved case has different variant coverage.")
    for name, row in specs.items():
        actual = saved["records"][name]
        if (actual["record_sha256"] != digest({k: v for k, v in actual.items() if k != "record_sha256"})
                or actual["variant"] != name or actual["messages"] != row["messages"]
                or actual["source_plain_response_sha256"] != row.get("source_plain_response_sha256")
                or actual["score"] != score(actual["response"], row, case)
                or actual["max_new_tokens"] != row["max_new_tokens"]
                or len(actual["generated_token_ids"]) > row["max_new_tokens"]
                or len(actual["generated_token_log_probabilities"]) != len(actual["generated_token_ids"])):
            raise ValueError("Saved messages, parsing or generation limit differs.")
        if "prompt_token_ids" in row and (
                actual["prompt_token_ids"] != row["prompt_token_ids"] or actual["rendered_prompt"] != row["rendered_prompt"]):
            raise ValueError("Saved static prompt differs from the frozen exact input.")
        if tokenizer is not None:
            rendered, token_ids = render(tokenizer, row["messages"])
            if (actual["rendered_prompt"] != rendered or actual["prompt_token_ids"] != token_ids
                    or tokenizer.decode(actual["generated_token_ids"], skip_special_tokens=True) != actual["response"]):
                raise ValueError("Saved raw tokens, text or dynamic conversation differ.")
    if case["cohort"] == "general" and saved["binary_ranking"] != binary_ranking(saved["records"], case):
        raise ValueError("Saved candidate ranking differs.")


def run(args):
    panel = json.loads(args.panel.read_text())
    if (panel["schema"] != 2 or panel["status"] != "frozen_before_mechanism_inference"
            or panel["script_sha256"] != file_sha(__file__)):
        raise ValueError("Mechanism panel/source is not the frozen approved version.")
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        raise ValueError("Invalid case shard.")
    identity = model_identity(args.model, panel["models"][args.model_label], args.verify_weights)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if importlib.metadata.version("transformers") != panel["inference"]["transformers"]:
        raise ValueError("Use the frozen OLMo Transformers version.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    if tokenizer_identity(tokenizer) != panel["tokenizer"]:
        raise ValueError("Checkpoint tokenizer differs from the frozen preparation tokenizer.")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    cases = panel["cases"][args.shard::args.shards]
    if not cases:
        raise ValueError("Empty shard.")
    metadata = {
        "schema": 1, "model_label": args.model_label, "model_identity": identity,
        "panel_sha256": file_sha(args.panel), "script_sha256": file_sha(__file__),
        "protocol_sha256": panel["protocol_sha256"], "shards": args.shards, "shard": args.shard,
        "case_ids": [case["unit_id"] for case in cases], "tokenizer": panel["tokenizer"],
        "generation_config": model.generation_config.to_dict(), "inference": panel["inference"],
        "runtime": {"python": sys.version, "torch": torch.__version__,
                    "transformers": importlib.metadata.version("transformers"),
                    "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(args.device),
                    "tf32": torch.backends.cuda.matmul.allow_tf32,
                    "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    meta_path, result_path = args.output/"metadata.json", args.output/"cases.jsonl"
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != metadata:
            raise ValueError("Resume metadata differs.")
    elif result_path.exists():
        raise ValueError("Unbound prior outputs.")
    else:
        write_json(meta_path, metadata)
    existing = list(read_rows(result_path)) if result_path.exists() else []
    if [r["unit_id"] for r in existing] != metadata["case_ids"][:len(existing)]:
        raise ValueError("Existing cases are not an exact completed prefix.")
    for saved, case in zip(existing, cases, strict=False):
        if saved["model_label"] != args.model_label:
            raise ValueError("Saved case belongs to a different checkpoint.")
        validate_case(saved, case, tokenizer)
    with result_path.open("a") as target:
        for case in cases[len(existing):]:
            records = {}
            for row in case["static_specs"]:
                records[row["variant"]] = generate(model, tokenizer, row, case, args.device, torch)
            if case["cohort"] == "general":
                row = own_spec(case, records["baseline_plain"]["response"])
                records[row["variant"]] = generate(model, tokenizer, row, case, args.device, torch)
            saved = {"unit_id": case["unit_id"], "cohort": case["cohort"], "relation": case["relation"],
                     "base_cell": case["base_cell"], "assignment": case["assignments"].get(args.model_label),
                     "model_label": args.model_label, "records": records,
                     "binary_ranking": binary_ranking(records, case) if case["cohort"] == "general" else None}
            validate_case(saved, case, tokenizer)
            target.write(json.dumps(saved, sort_keys=True, allow_nan=False)+"\n")
            target.flush()
            os.fsync(target.fileno())
            existing.append(saved)
            write_json(args.output/"progress.json", {"cases": len(existing), "total_cases": len(cases), "updated_at": now()})
    write_json(args.output/"complete.json", {
        "status": "complete", "model_label": args.model_label, "cases": len(cases),
        "generations": sum(len(r["records"]) for r in existing),
        "metadata_sha256": file_sha(meta_path), "cases_sha256": file_sha(result_path), "completed_at": now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--replay-panel", type=Path, required=True)
    p.add_argument("--prior-panel", type=Path, required=True)
    p.add_argument("--units", type=Path, required=True)
    p.add_argument("--training-source", type=Path, required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("run")
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--model-label", choices=("original32B", "run-00", "run-03"), required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shards", type=int, default=8)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--verify-weights", action="store_true")
    args = parser.parse_args()
    (prepare if args.command == "prepare" else run)(args)


if __name__ == "__main__":
    main()
