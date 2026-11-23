"""Validate and summarize frozen choice replay outputs, without model inference.

This separate version fixes directory discovery in the frozen inference script's
summary command. It never edits the inference program, panel, or response files.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random


LONG = (
    "Return only the single uppercase letter identifying your chosen option. "
    "Do not include the colon, option text, explanation, or punctuation."
)
SHORT = "Return exactly one letter (A, B, C or D)."
TEXT = "Return only the exact text of the correct option, without its letter."
NATIVE_SYSTEM_PREFIX = (
    "<|im_start|>system\nYou are Olmo, a helpful AI assistant built by Ai2. "
    "Your date cutoff is December 2024, and your model weights are available at "
    "https://huggingface.co/allenai. You do not currently have access to any functions. "
    "<functions></functions><|im_end|>\n"
)
VARIANTS = (
    "free_original", "plain_original", "choice_original", "choice_short",
    "choice_long_cap48", "choice_option_text", "choice_rotate_1",
    "choice_rotate_2", "choice_rotate_3", "own_plain_then_choice", "supplied_name",
)
CONTRASTS = (
    ("choice_short", "choice_original"),
    ("choice_long_cap48", "choice_original"),
    ("choice_option_text", "choice_original"),
    ("own_plain_then_choice", "choice_original"),
    ("supplied_name", "choice_original"),
    ("free_original", "choice_original"),
    ("plain_original", "choice_original"),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()).hexdigest()


def normalize(text):
    return " ".join(text.strip().strip("\"'“”").rstrip(".").split()).casefold()


def exact_score(response, mode, options, target):
    if mode == "code":
        selected_code = response.strip()
        valid = selected_code in options
        selected = options.get(selected_code)
    else:
        selected_code = None
        by_name = {normalize(name): name for name in options.values()}
        selected = by_name.get(normalize(response))
        valid = selected is not None
    return {
        "correct": selected == target,
        "valid_format": valid,
        "selected_entity": selected,
        "selected_code": selected_code if mode == "code" and valid else None,
    }


def expected_spec(case, name, records):
    options = dict(case["options"])
    display = "\n".join(f"{letter}: {value}" for letter, value in options.items())
    head = case["question"] + "\n\n" + display + "\n\n"
    mode, limit = "code", 8
    if name == "free_original":
        prompt, mode, limit = case["free_prompt"], "name", 48
    elif name == "plain_original":
        prompt, mode, limit = case["plain_prompt"], "name", 48
    elif name in ("choice_original", "choice_long_cap48"):
        prompt = case["choice_prompt"]
        limit = 48 if name == "choice_long_cap48" else 8
    elif name == "choice_short":
        prompt = head + SHORT
    elif name == "choice_option_text":
        prompt, mode, limit = head + TEXT, "name", 48
    elif name.startswith("choice_rotate_"):
        shift = int(name[-1])
        values = list(options.values())
        options = dict(zip("ABCD", values[shift:] + values[:shift]))
        display = "\n".join(f"{letter}: {value}" for letter, value in options.items())
        prompt = case["question"] + "\n\n" + display + "\n\n" + LONG
    elif name == "supplied_name":
        prompt = ("The answer is " + case["target"] +
                  ". Which option label corresponds to that name?\n\n" +
                  display + "\n\n" + LONG)
    elif name == "own_plain_then_choice":
        prompt = "Which option corresponds to your previous answer?\n\n" + display + "\n\n" + LONG
        return (
            [{"role": "user", "content": case["plain_prompt"]},
             {"role": "assistant", "content": records["plain_original"]["response"]},
             {"role": "user", "content": prompt}], options, mode, limit,
        )
    else:
        raise ValueError("Unexpected variant: " + name)
    return [{"role": "user", "content": prompt}], options, mode, limit


def validate_record(case, record, all_records, model):
    name = record["variant"]
    messages, options, mode, limit = expected_spec(case, name, all_records)
    if (record["messages"] != messages or record["options"] != options
            or record["score_mode"] != mode or record["max_new_tokens"] != limit
            or options[record["correct_code"]] != case["target"]):
        raise ValueError(f"Changed diagnostic condition: {model}/{case['unit_id']}/{name}")
    score = exact_score(record["response"], mode, options, case["target"])
    if record["score"] != score:
        raise ValueError("Independent score differs from recorded score")
    expected_render = NATIVE_SYSTEM_PREFIX + "".join(
        "<|im_start|>" + message["role"] + "\n" + message["content"] + "<|im_end|>\n"
        for message in messages
    ) + "<|im_start|>assistant\n"
    if record["rendered_prompt"] != expected_render:
        raise ValueError("Rendered prompt contains changed or additional conversation content")
    if (digest(record["prompt_token_ids"]) != record["prompt_token_ids_sha256"]
            or digest(record["rendered_prompt"]) != record["rendered_prompt_sha256"]
            or len(record["generated_token_ids"]) > limit
            or len(record["generated_token_ids"]) != len(record["generated_token_log_probabilities"])):
        raise ValueError("Token/text record integrity differs")
    if name == "own_plain_then_choice":
        if record["source_plain_response_sha256"] != digest(all_records["plain_original"]["response"]):
            raise ValueError("Second turn did not use its own actual preceding answer")
    kind = {"free_original": "answer_free", "plain_original": "answer_free_plain",
            "choice_original": "answer_choice"}.get(name)
    if kind:
        original = case["archived"][model][kind]["response"]
        if record["archived_response"] != original:
            raise ValueError("Archived comparator differs from frozen panel")
        if record["exact_archived_response_match"] != (record["response"] == original):
            raise ValueError("Recorded replay agreement is incorrect")


def load(panel_path, roots):
    panel = json.loads(Path(panel_path).read_text())
    case_by_id = {c["unit_id"]: c for c in panel["cases"]}
    outputs, receipts = {}, []
    for root in map(Path, roots):
        model_rows, model_name, seen_shards, expected_shards = {}, None, set(), None
        # The old summarizer also matched sibling shard-00.log files.
        folders = sorted(p for p in root.glob("shard-*") if p.is_dir())
        for folder in folders:
            metadata_path = folder / "metadata.json"
            data_path = folder / "cases.jsonl"
            done = json.loads((folder / "complete.json").read_text())
            metadata = json.loads(metadata_path.read_text())
            if (done["status"] != "complete" or done["cases_sha256"] != sha(data_path)
                    or done["metadata_sha256"] != sha(metadata_path)
                    or metadata["panel_sha256"] != sha(panel_path)
                    or metadata["script_sha256"] != panel["script_sha256"]):
                raise ValueError("Shard provenance/hash validation failed")
            name = metadata["model_label"]
            if model_name is None:
                model_name, expected_shards = name, metadata["shards"]
            if name != model_name or metadata["shards"] != expected_shards:
                raise ValueError("Mixed models or shard counts")
            if metadata["shard"] in seen_shards:
                raise ValueError("Duplicate shard index")
            seen_shards.add(metadata["shard"])
            binding = panel["models"][name]
            if binding["kind"] == "continued":
                if metadata["identity"]["provenance_sha256"] != binding["provenance_sha256"]:
                    raise ValueError("Wrong trained-checkpoint identity")
            elif (metadata["identity"].get("model") != binding["model"]
                  or metadata["identity"].get("revision") != binding["revision"]):
                raise ValueError("Wrong original-checkpoint identity")
            rows = [json.loads(line) for line in data_path.open() if line.strip()]
            if len(rows) != done["cases"] or [r["unit_id"] for r in rows] != metadata["case_ids"]:
                raise ValueError("Shard row coverage differs")
            for row in rows:
                uid = row["unit_id"]
                case = case_by_id[uid]
                if (uid in model_rows or row["model_label"] != name
                        or row["cohorts"] != case["cohorts"] or row["target"] != case["target"]
                        or row["relation"] != case["relation"]
                        or row["assignment"] != case["assignments"].get(name)):
                    raise ValueError("Case binding differs")
                expected_variants = set(binding.get("variants", VARIANTS))
                if set(row["records"]) != expected_variants:
                    raise ValueError("Variant coverage differs")
                for record in row["records"].values():
                    validate_record(case, record, row["records"], name)
                model_rows[uid] = row
            receipts.append({
                "model": name, "shard": metadata["shard"],
                "cases": len(rows), "cases_sha256": sha(data_path),
                "metadata_sha256": sha(metadata_path), "complete_sha256": sha(folder / "complete.json"),
                "runtime": metadata["runtime"],
                "attention_implementation": metadata["attention_implementation"],
            })
        if not folders or seen_shards != set(range(expected_shards)):
            raise ValueError("Incomplete set of shards")
        if set(model_rows) != set(panel["models"][model_name]["case_ids"]):
            raise ValueError("Incomplete model case set")
        if model_name in outputs:
            raise ValueError("Model supplied twice")
        outputs[model_name] = model_rows
    return panel, outputs, receipts


def quantile(values, p):
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def bootstrap_indices(general_ids, cases, *, draws, seed):
    by_relation = defaultdict(list)
    for index, uid in enumerate(general_ids):
        by_relation[cases[uid]["relation"]].append(index)
    if len(by_relation) != 16 or any(len(group) != 6 for group in by_relation.values()):
        raise ValueError("Expected 16 fixed relations with six units each")
    rng = random.Random(seed)
    return [
        [index for relation in sorted(by_relation)
         for index in rng.choices(by_relation[relation], k=len(by_relation[relation]))]
        for _ in range(draws)
    ]


def interval(values, samples):
    estimate = sum(values) / len(values)
    if len(set(values)) == 1:
        return {"estimate": estimate, "paired_percentile_95": None,
                "interval_status": "degenerate_empirical_bootstrap_no_equivalence_claim"}
    draws = [sum(values[i] for i in indices) / len(indices) for indices in samples]
    return {"estimate": estimate,
            "paired_percentile_95": [quantile(draws, .025), quantile(draws, .975)],
            "interval_status": "approximate_case_bootstrap"}


def counts(rows, variants):
    result = {}
    for variant in variants:
        records = [r["records"][variant] for r in rows]
        n = len(records)
        correct = sum(r["score"]["correct"] for r in records)
        valid = sum(r["score"]["valid_format"] for r in records)
        result[variant] = {
            "n": n, "correct": correct, "accuracy": correct/n if n else None,
            "valid": valid, "invalid": n-valid,
            "all_invalid_correct_upper_bound": (correct+n-valid)/n if n else None,
            "cap_hits": sum(r["hit_token_cap"] for r in records),
            "eos_terminated": sum(r["eos_terminated"] for r in records),
            "exact_archive_matches": sum(r.get("exact_archived_response_match", False) for r in records)
            if any("exact_archived_response_match" in r for r in records) else None,
        }
    return result


def paired(rows, first, second):
    table = Counter({"both_correct": 0, "both_incorrect": 0, "gained": 0, "lost": 0})
    for row in rows:
        a = row["records"][first]["score"]["correct"]
        b = row["records"][second]["score"]["correct"]
        table["both_correct" if a and b else "both_incorrect" if not a and not b
              else "gained" if a else "lost"] += 1
    return {"n": len(rows), **dict(table)}


def extra_diagnostics(rows):
    rotations = ("choice_original", "choice_rotate_1", "choice_rotate_2", "choice_rotate_3")
    consistency = Counter()
    original_responses, original_gold, rotated_responses, rotated_gold = (
        Counter(), Counter(), Counter(), Counter())
    invalids = []
    own = Counter()
    for row in rows:
        records = row["records"]
        original = records["choice_original"]
        original_responses[original["response"]] += 1
        original_gold[original["correct_code"]] += 1
        original_code = original["score"]["selected_code"]
        rr = [records[name] for name in rotations]
        valid = all(r["score"]["valid_format"] for r in rr)
        consistency["units"] += 1
        consistency["all_four_valid"] += valid
        consistency["same_code_all_four"] += valid and len({r["score"]["selected_code"] for r in rr}) == 1
        consistency["same_entity_all_four"] += valid and len({r["score"]["selected_entity"] for r in rr}) == 1
        consistency["all_four_correct"] += all(r["score"]["correct"] for r in rr)
        consistency["at_least_one_correct"] += any(r["score"]["correct"] for r in rr)
        for r in rr:
            rotated_responses[r["response"]] += 1
            rotated_gold[r["correct_code"]] += 1
        consistency["cap48_identical_text"] += records["choice_long_cap48"]["response"] == original["response"]
        consistency["short_identical_text"] += records["choice_short"]["response"] == original["response"]
        if records["plain_original"]["score"]["correct"]:
            own["plain_correct_n"] += 1
            own["direct_correct"] += original["score"]["correct"]
            own["after_own_answer_correct"] += records["own_plain_then_choice"]["score"]["correct"]
        for name in ("choice_short", "choice_option_text"):
            if not records[name]["score"]["valid_format"]:
                invalids.append({"unit_id": row["unit_id"], "variant": name,
                                 "response": records[name]["response"], "target": row["target"]})
    return {
        "permutation_consistency": dict(consistency),
        "original_response_codes": dict(original_responses), "original_gold_codes": dict(original_gold),
        "all_four_orders_response_codes": dict(rotated_responses),
        "all_four_orders_gold_codes": dict(rotated_gold),
        "conditional_on_plain_correct": dict(own),
        "invalid_choice_outputs": invalids,
    }


def analyze(panel_path, roots, output, *, draws=10000, seed=2026110317):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new report directory")
    panel, models, receipts = load(panel_path, roots)
    cases = {c["unit_id"]: c for c in panel["cases"]}
    general_ids = sorted(uid for uid, c in cases.items() if "general" in c["cohorts"])
    samples = bootstrap_indices(general_ids, cases, draws=draws, seed=seed)
    result = {
        "status": "complete_descriptive_replay",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "panel_sha256": sha(panel_path), "inference_script_sha256": panel["script_sha256"],
        "analysis_script_sha256": sha(Path(__file__)), "verified_shards": receipts,
        "conversation_integrity": {
            "rendered_messages_reconstructed_exactly": True,
            "native_system_prefix": NATIVE_SYSTEM_PREFIX,
            "own_answer_source": "The same case's freshly generated plain_original response.",
            "cross_case_history_present": False,
        },
        "bootstrap": {
            "draws": draws, "seed": seed, "unit_clusters": 96,
            "stratification": "Six units resampled with replacement within each of 16 fixed relations.",
            "paired": "Every variant and both selected checkpoint records travel with a sampled unit.",
            "scope": "Pointwise approximate case-level intervals, conditional on these selected checkpoints; not seed-population or simultaneous intervals.",
            "base_assignment_note": "One case per relation/base assignment prevents estimating variance while fixing all 96 original strata; resampling is within relation.",
            "degenerate_note": "Constant empirical contrasts receive no bootstrap interval; zero discordance does not establish population equivalence.",
        },
        "models": {},
    }
    vectors = {}
    continued = []
    for model, by_id in models.items():
        general = [by_id[uid] for uid in general_ids if uid in by_id]
        binding = panel["models"][model]
        variants = list(binding.get("variants", VARIANTS))
        summary = {
            "general": counts(general, variants),
            "sentinels": {
                uid: {"assignment": row["assignment"], "records": {
                    name: {"response": r["response"], "correct": r["score"]["correct"],
                           "valid": r["score"]["valid_format"]}
                    for name, r in row["records"].items()}}
                for uid, row in by_id.items() if "sentinel" in row["cohorts"]},
            "archive_agreement": {
                name: {"n": len(general),
                       "exact": sum(row["records"][name]["exact_archived_response_match"] for row in general)}
                for name in ("free_original", "plain_original", "choice_original") if name in variants},
            "archive_agreement_all_cases": {
                name: {"n": len(by_id),
                       "exact": sum(row["records"][name]["exact_archived_response_match"]
                                    for row in by_id.values())}
                for name in ("free_original", "plain_original", "choice_original") if name in variants},
        }
        if binding["kind"] == "continued":
            continued.append(model)
            if len(general) != 96:
                raise ValueError("A continued checkpoint must cover all 96 general units")
            vectors[model] = {
                name: [int(row["records"][name]["score"]["correct"]) for row in general]
                for name in VARIANTS
            }
            for name in VARIANTS:
                summary["general"][name]["uncertainty"] = interval(vectors[model][name], samples)
            summary["paired_contrasts"] = {
                f"{a}_minus_{b}": {
                    **paired(general, a, b),
                    **interval([x-y for x, y in zip(vectors[model][a], vectors[model][b])], samples),
                }
                for a, b in CONTRASTS
            }
            summary["by_fact_dose"] = {
                str(dose): counts([r for r in general if r["assignment"]["fact_dose"] == dose], VARIANTS)
                for dose in (0, 4, 16)
            }
            summary.update(extra_diagnostics(general))
        else:
            summary["uncertainty_note"] = "Sixteen-case original mini-panel is descriptive only."
        result["models"][model] = summary
    if continued:
        pooled_vectors = {
            name: [sum(vectors[model][name][i] for model in continued)/len(continued)
                   for i in range(96)]
            for name in VARIANTS
        }
        pooled_rows = [models[m][uid] for m in continued for uid in general_ids]
        result["pooled_selected_checkpoints"] = {
            "models": continued, "unique_units": 96, "unit_checkpoint_observations": len(pooled_rows),
            "variants": {name: {**counts(pooled_rows, [name])[name],
                                "uncertainty": interval(pooled_vectors[name], samples)}
                         for name in VARIANTS},
            "paired_contrasts": {
                f"{a}_minus_{b}": {
                    **paired(pooled_rows, a, b),
                    **interval([x-y for x, y in zip(pooled_vectors[a], pooled_vectors[b])], samples),
                }
                for a, b in CONTRASTS
            },
            "by_fact_dose": {
                str(dose): counts([r for r in pooled_rows if r["assignment"]["fact_dose"] == dose], VARIANTS)
                for dose in (0, 4, 16)
            },
        }
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (output / "report.md").write_text(markdown(result))
    return result


def percent(value):
    return f"{100*value:.1f}%"


def ci_text(record, *, pp=False):
    bounds = record["paired_percentile_95"]
    if bounds is None:
        return "degenerate bootstrap"
    return f"[{100*bounds[0]:.1f}, {100*bounds[1]:.1f}]" + (" pp" if pp else "%")


def markdown(report):
    lines = [
        "# Independent OLMo main-checkpoint replay",
        "",
        "The inference completed. The original summarization failure was a file-discovery bug: "
        "a `shard-00.log` file matched `shard-*` and was treated as a directory. "
        "This analysis admits only shard directories and verifies every completion/metadata/data hash.",
        "",
        "The two main checkpoints are selected instances, not a sample sufficient for training-seed inference. "
        "The general panel has 96 outcome-independent units, one per relation/base-assignment stratum. "
        "The two known-failure sentinels remain separate.",
        "",
        "## All variants on the general panel", "",
        "| Variant | run-00 correct /96 | run-03 correct /96 | Pooled accuracy [paired case-bootstrap 95%] |",
        "|---|---:|---:|---|",
    ]
    pooled = report.get("pooled_selected_checkpoints", {})
    for name in VARIANTS:
        entries = [report["models"].get(m, {}).get("general", {}).get(name) for m in ("run-00", "run-03")]
        cells = [f"{e['correct']}/{e['n']}" if e else "—" for e in entries]
        p = pooled.get("variants", {}).get(name)
        value = f"{percent(p['accuracy'])} {ci_text(p['uncertainty'])}" if p else "—"
        lines.append(f"| `{name}` | {cells[0]} | {cells[1]} | {value} |")
    lines += [
        "", "## Paired changes relative to original multiple choice", "",
        "| Variant minus original choice | run-00 change [95%] | run-03 change [95%] | Mean across selected checkpoints [95%] |",
        "|---|---|---|---|",
    ]
    for a, b in CONTRASTS:
        key = f"{a}_minus_{b}"
        cells = []
        for model in ("run-00", "run-03"):
            item = report["models"].get(model, {}).get("paired_contrasts", {}).get(key)
            cells.append(f"{100*item['estimate']:+.1f} pp {ci_text(item, pp=True)}" if item else "—")
        item = pooled.get("paired_contrasts", {}).get(key)
        cells.append(f"{100*item['estimate']:+.1f} pp {ci_text(item, pp=True)}" if item else "—")
        lines.append(f"| `{a}` | " + " | ".join(cells) + " |")
    for model, summary in report["models"].items():
        lines += [f"\n## {model}: coverage and diagnostics\n"]
        agreement = summary["archive_agreement"]
        lines.append("Exact archived-response matches: " + "; ".join(
            f"{name} {d['exact']}/{d['n']}" for name, d in agreement.items()) + ".")
        lines.append("Including sentinels: " + "; ".join(
            f"{name} {d['exact']}/{d['n']}"
            for name, d in summary["archive_agreement_all_cases"].items()) + ".")
        if "by_fact_dose" in summary:
            lines += ["", "| Variant | F0 /32 | F4 /32 | F16 /32 |", "|---|---:|---:|---:|"]
            for name in VARIANTS:
                lines.append("| `" + name + "` | " + " | ".join(
                    f"{summary['by_fact_dose'][str(d)][name]['correct']}/{summary['by_fact_dose'][str(d)][name]['n']}"
                    for d in (0, 4, 16)) + " |")
            lines += [
                "", "Original response codes: `" + json.dumps(summary["original_response_codes"], sort_keys=True) + "`.",
                "Original gold codes: `" + json.dumps(summary["original_gold_codes"], sort_keys=True) + "`.",
                "Across four option orders, response codes: `" +
                json.dumps(summary["all_four_orders_response_codes"], sort_keys=True) + "`.",
                "Permutation consistency: `" + json.dumps(summary["permutation_consistency"], sort_keys=True) + "`.",
                "Conditioning descriptively on a correct plain answer: `" +
                json.dumps(summary["conditional_on_plain_correct"], sort_keys=True) + "`.",
                "", "Short-prompt/option-text invalid outputs are retained as incorrect in the primary summaries. "
                "Their raw text, validity counts, and all-invalid-correct upper bounds appear in `report.json`.",
            ]
        lines += ["", "Sentinels (not part of the general estimate):", ""]
        for uid, case in summary["sentinels"].items():
            lines.append(f"* `{uid}`: " + "; ".join(
                f"{name}={'correct' if item['correct'] else 'incorrect'}"
                for name, item in case["records"].items()))
    lines += [
        "", "## Uncertainty and interpretation", "",
        f"Intervals use {report['bootstrap']['draws']:,} paired bootstrap draws (seed "
        f"{report['bootstrap']['seed']}), resampling the six units within each of sixteen fixed "
        "relations. Both checkpoint records and every prompt variant travel together with a unit. "
        "The pooled analysis therefore has 96 unit clusters, not 192 independent observations. "
        "Intervals are pointwise, approximate, and conditional on these two selected checkpoints.",
        "",
        "There is only one selected unit per relation/base-assignment cell, so variance cannot be "
        "estimated while preserving all 96 original cells; the resampling strata are relations. "
        "Constant empirical contrasts/accuracies have a degenerate bootstrap and are reported without "
        "a misleading zero-width inferential interval. Zero observed discordance is not an equivalence claim.",
        "",
        "Exact replay agreement checks implementation reproducibility on this panel. It does not identify "
        "the mechanism behind the original choice failure. The prompt comparisons change the stated "
        "interface, and the two-turn condition adds a generated answer and conversational context.",
        "",
        "Every rendered conversation was reconstructed exactly from the fixed native system prefix "
        "and that case's prescribed messages. The own-answer condition uses the freshly generated "
        "**plain-question answer**, not the separately worded name-only answer and not the gold target. "
        "No other case's messages occur in its captured context. All primary one-turn variants start "
        "a new conversation; the two-turn variant contains exactly its own user/assistant/user sequence.",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--roots", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2026110317)
    args = p.parse_args()
    result = analyze(args.panel, args.roots, args.output, draws=args.draws, seed=args.seed)
    print(json.dumps({
        "status": result["status"], "models": list(result["models"]),
        "shards_verified": len(result["verified_shards"]),
        "report": str(args.output / "report.md"),
    }))


if __name__ == "__main__":
    main()
