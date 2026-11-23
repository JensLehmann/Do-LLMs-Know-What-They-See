"""Frozen analysis of the complete choice-mechanism probe; no inference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np

from analysis import choice_mechanism_probe as probe


PANEL_SHA = "f9892e3e772e764c649f6523f02d7be5d7259ecad16c394320331454a92b4aef"
INFERENCE_SHA = "127951f3883282e48c577cfca6c2ccd185d186979f586a45952b4948d3993db3"
MODELS = ("original32B", "run-00", "run-03")
CONTINUED = ("run-00", "run-03")
ANALYSIS_ID = "choice-mechanism-analysis-20261104-v1"
DRAWS, SEED = 10000, 2026110401
DERIVED_TOLERANCE = 1e-12
PRIMARY_ROUTES = (
    "baseline_name", "baseline_plain", "unlabeled_own_after", "unlabeled_unrelated_after",
    "unlabeled_filler_after", "labeled_after_name", "labeled_after_letter",
    "labeled_before_letter", "labeled_repeat_letter", "composition_letter",
    "composition_both", "own_plain_then_choice", "supplied_name", "verification_rank",
)


def sha(path):
    return probe.file_sha(Path(path))


def digest(value):
    return probe.digest(value)


def comparisons():
    result = []
    def add(name, left, right, purpose):
        result.append({"name": name, "left": left, "right": right, "purpose": purpose})
    for position in ("after", "before"):
        for other in ("unrelated", "filler"):
            add(f"own_vs_{other}_{position}", f"unlabeled_own_{position}",
                f"unlabeled_{other}_{position}", "candidate identity")
        add(f"labels_added_{position}", f"labeled_{position}_name",
            f"unlabeled_own_{position}", "labels with the same name instruction")
        for kind in ("own", "unrelated", "filler"):
            add(f"list_vs_baseline_{kind}_{position}", f"unlabeled_{kind}_{position}",
                "baseline_name", "list presence")
    for kind in ("own", "unrelated", "filler"):
        add("placement_unlabeled_"+kind, "unlabeled_"+kind+"_before",
            "unlabeled_"+kind+"_after", "question/list order")
    for mode in ("name", "letter"):
        add("placement_labeled_"+mode, "labeled_before_"+mode,
            "labeled_after_"+mode, "question/options order")
        add("repeat_question_"+mode, "labeled_repeat_"+mode,
            "labeled_after_"+mode, "question repetition plus recency")
    for position in ("after", "before", "repeat"):
        add("letter_vs_name_"+position, "labeled_"+position+"_letter",
            "labeled_"+position+"_name", "answer format")
    for endpoint in ("composition_letter", "composition_both"):
        add(endpoint+"_vs_direct", endpoint, "labeled_after_letter", "explicit one-prompt composition")
        add(endpoint+"_vs_two_turn", endpoint, "own_plain_then_choice", "one prompt versus staged retrieval")
    add("two_turn_vs_direct", "own_plain_then_choice", "labeled_after_letter", "staged retrieval")
    add("supplied_name_vs_direct", "supplied_name", "labeled_after_letter", "mapping control")
    add("binary_rank_vs_direct", "verification_rank", "labeled_after_letter",
        "independent-candidate rank credit versus generated joint choice")
    return result


COMPARISONS = comparisons()


def read_panel(path):
    if sha(path) != PANEL_SHA:
        raise ValueError("Require the exact fully prepared v2 mechanism panel.")
    panel = json.loads(Path(path).read_text())
    if (panel["schema"] != 2 or panel["script_sha256"] != INFERENCE_SHA
            or sha(probe.__file__) != INFERENCE_SHA
            or panel["analysis"]["seed"] != SEED or panel["analysis"]["bootstrap_draws"] != DRAWS):
        raise ValueError("Frozen inference, panel or analysis randomization differs.")
    return panel


def definition(panel):
    return {
        "schema": 1, "analysis_id": ANALYSIS_ID, "status": "frozen_before_outcome_access",
        "created_at": datetime.now(timezone.utc).isoformat(), "panel_sha256": PANEL_SHA,
        "inference_source_sha256": INFERENCE_SHA, "analysis_source_sha256": sha(__file__),
        "models": list(MODELS), "required_shards_per_model": 8, "required_generations": 7776,
        "bootstrap_draws": DRAWS, "bootstrap_seed": SEED, "comparisons": COMPARISONS,
        "primary_display_routes": list(PRIMARY_ROUTES),
        "unit_interval_definition": (
            "Resample cases with replacement within each fixed relation, preserving that frame's "
            "relation counts. Carry all variants and contributing selected checkpoints with the case. "
            "Use ratio-of-weighted-sums for conditional rates; never resample checkpoints."),
        "subgroups": (
            "Overall: all96 cases and shared weights across checkpoint displays. Per-F: condition on "
            "the fixed outcome-independent eligible case frame for that checkpoint or pooled pair; "
            "resample within relation on that frame. No between-frame covariance or seed-population inference."),
        "missing_policy": (
            "Invalid instructed outputs remain failures for their strict endpoints. Name format validity "
            "is null. Unrecognized previous answers have null mapping consistency. Zero denominators "
            "and failed draws remain explicit; no dropping undefined draws."),
        "interval_policy": (
            "Pointwise descriptive percentile95 intervals; no p-values/multiplicity family. Constant "
            "empirical cluster rates get an explicitly degenerate/null interval, not an equivalence claim."),
        "known_controls": "All32 fixed anchors; per-model/domain counts and paired original-to-CPT retained/lost/gained; no tests.",
        "cell_counts": "Retain all six M/F cells as per-checkpoint descriptive counts; one case per relation/cell, no separate cell intervals.",
        "binary": (
            "Primary verification endpoint: tie-adjusted target-top credit from finite logPYes-logPNo. "
            "Also unique/tied top, pairwise AUC, target/distractor strict/content Yes rates, allowed mass, "
            "PYes and log odds. Do not report pooled all-No statement accuracy as fact verification."),
        "mapping": (
            "Separate factual accuracy from consistency with previous recognized candidate. Report prior "
            "correct, wrong-recognized and unrecognized groups, their denominators, direct-choice successes, "
            "factual successes and mapping consistency; null consistency is never a failure."),
        "exploratory_copy_description": (
            "Exact normalized full-response membership in own/unrelated names and displayed entries, "
            "including every matching list position and ambiguity. Descriptive counts only. Also four-order "
            "letter/entity invariance. String matching does not establish a copying or neural mechanism."),
        "validation": "All24 complete shards/7776 generations; exact hashes/identities/tokens, fresh conversations and parser reconstruction.",
        "probability_reconstruction_tolerance": {"absolute": DERIVED_TOLERANCE, "relative": DERIVED_TOLERANCE},
        "statistical_scope": "Original plus two selected CPT checkpoints and16 fixed relations; no neural-mechanism or training-seed-population claim.",
        "general_units": [c["unit_id"] for c in panel["cases"] if c["cohort"] == "general"],
        "known_units": [c["unit_id"] for c in panel["cases"] if c["cohort"] == "known"],
    }


def assert_close(actual, expected):
    if (not isinstance(actual, (int, float)) or isinstance(actual, bool)
            or not math.isfinite(actual) or not math.isfinite(expected)
            or not math.isclose(actual, expected, rel_tol=DERIVED_TOLERANCE, abs_tol=DERIVED_TOLERANCE)):
        raise ValueError("Derived probability differs beyond the frozen 1e-12 tolerance.")


def validate_binary(record, panel):
    raw = record["binary_prefix"]
    if (raw is None or raw["source"] != "unprocessed_forward_logits"
            or digest(raw["label_aliases"]) != digest(panel["binary_probability_aliases"])
            or set(raw["spellings"]) != {"Yes", "No"}):
        raise ValueError("Raw binary event definition differs.")
    logs, seen = {}, []
    for label in ("Yes", "No"):
        entries = raw["spellings"][label]
        sequences = [entry["token_ids"] for entry in entries]
        if sequences != panel["binary_probability_token_events"][label]:
            raise ValueError("Binary prefix token events differ from the frozen tokenizer.")
        values = []
        for entry in entries:
            value = entry["log_probability"]
            if not math.isfinite(value) or value > 1e-6:
                raise ValueError("Invalid raw binary-prefix log probability.")
            values.append(value)
            seen.append(tuple(entry["token_ids"]))
        maximum = max(values)
        logs[label] = maximum+math.log(sum(math.exp(v-maximum) for v in values))
        assert_close(raw["log_probabilities"][label], logs[label])
    ordered = sorted(seen)
    if any(b[:len(a)] == a for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Binary events are not disjoint and prefix-free.")
    maximum = max(logs.values())
    weights = {key: math.exp(value-maximum) for key, value in logs.items()}
    total = sum(weights.values())
    for key in logs:
        assert_close(raw["probabilities"][key], weights[key]/total)
    assert_close(raw["allowed_mass"], math.exp(maximum)*total)
    if not 0 <= raw["allowed_mass"] <= 1+1e-6:
        raise ValueError("Binary allowed mass is outside [0,1].")


def load_results(panel, roots, tokenizer):
    cases = panel["cases"]
    by_id = {case["unit_id"]: case for case in cases}
    if probe.tokenizer_identity(tokenizer) != panel["tokenizer"]:
        raise ValueError("Analysis tokenizer differs from frozen inputs.")
    models, receipts, numerical_environments = {}, [], set()
    generations = 0
    for root in roots:
        rows, seen, label = {}, set(), None
        for path in sorted(Path(root).glob("shard-*/metadata.json")):
            metadata = json.loads(path.read_text())
            complete = json.loads((path.parent/"complete.json").read_text())
            data = path.parent/"cases.jsonl"
            name = metadata["model_label"]
            if label is None:
                label = name
            if (name not in MODELS or name != label or metadata["shards"] != 8
                    or metadata["shard"] not in range(8) or metadata["shard"] in seen
                    or complete["status"] != "complete" or complete["model_label"] != name
                    or complete["metadata_sha256"] != sha(path) or complete["cases_sha256"] != sha(data)
                    or metadata["panel_sha256"] != PANEL_SHA or metadata["script_sha256"] != INFERENCE_SHA
                    or metadata["protocol_sha256"] != panel["protocol_sha256"]
                    or metadata["inference"] != panel["inference"] or metadata["tokenizer"] != panel["tokenizer"]):
                raise ValueError("Incomplete, duplicate, changed or incompatible shard.")
            binding, identity = panel["models"][name], metadata["model_identity"]
            if binding["kind"] != identity["kind"]:
                raise ValueError("Model kind differs.")
            if binding["kind"] == "continued":
                if identity["provenance_sha256"] != binding["provenance_sha256"]:
                    raise ValueError("Wrong CPT checkpoint.")
            elif identity["model"] != binding["model"] or identity["revision"] != binding["revision"]:
                raise ValueError("Wrong original checkpoint.")
            runtime = metadata["runtime"]
            if (runtime["transformers"] != "4.57.1" or runtime["tf32"] is not False
                    or runtime["bf16_reduced_precision_reduction"] is not True):
                raise ValueError("Numerical inference environment differs.")
            numerical_environments.add(digest({k: runtime[k] for k in (
                "python", "torch", "transformers", "cuda", "gpu", "tf32", "bf16_reduced_precision_reduction")}))
            expected = cases[metadata["shard"]::8]
            if metadata["case_ids"] != [case["unit_id"] for case in expected]:
                raise ValueError("Case-to-shard assignment changed.")
            actual = list(probe.read_rows(data))
            if len(actual) != len(expected) or complete["cases"] != len(actual):
                raise ValueError("Incomplete shard case count.")
            shard_generations = 0
            eos = metadata["generation_config"]["eos_token_id"]
            eos = eos if isinstance(eos, list) else [eos]
            for row, case in zip(actual, expected, strict=True):
                if row["unit_id"] != case["unit_id"] or row["model_label"] != name or row["unit_id"] in rows:
                    raise ValueError("Case order or model identity differs.")
                probe.validate_case(row, case, tokenizer)
                specs = {s["variant"]: s for s in case["static_specs"]}
                if case["cohort"] == "general":
                    specs["own_plain_then_choice"] = probe.own_spec(
                        case, row["records"]["baseline_plain"]["response"])
                if len(row["records"]) != (24 if case["cohort"] == "general" else 9):
                    raise ValueError("Variant count differs.")
                for variant, record in row["records"].items():
                    tokens = record["generated_token_ids"]
                    if (any(type(token) is not int or token < 0 for token in tokens)
                            or record["hit_token_cap"] != (len(tokens) == record["max_new_tokens"])
                            or record["eos_terminated"] != bool(tokens and tokens[-1] in eos)
                            or tokenizer.decode(tokens, skip_special_tokens=False) != record["decoded_with_special_tokens"]
                            or any(not math.isfinite(x) or x > 1e-6 for x in record["generated_token_log_probabilities"])):
                        raise ValueError("Raw token/termination record differs.")
                    if specs[variant]["score_mode"] == "binary":
                        validate_binary(record, panel)
                    elif record["binary_prefix"] is not None:
                        raise ValueError("Unexpected binary-prefix scores.")
                shard_generations += len(row["records"])
                rows[row["unit_id"]] = row
            if shard_generations != complete["generations"] or shard_generations != 324:
                raise ValueError("Generation count differs from the balanced 324-per-shard plan.")
            generations += shard_generations
            seen.add(metadata["shard"])
            receipts.append({"model": name, "shard": metadata["shard"], "cases": len(actual),
                             "generations": shard_generations, "metadata_sha256": sha(path),
                             "cases_sha256": sha(data), "complete_sha256": sha(path.parent/"complete.json")})
        if seen != set(range(8)) or set(rows) != set(by_id) or label in models:
            raise ValueError("Require exactly one complete eight-shard set for each model.")
        models[label] = rows
    if set(models) != set(MODELS) or len(receipts) != 24 or generations != 7776 or len(numerical_environments) != 1:
        raise ValueError("Require all24 shards,7776 generations and one consistent numerical environment.")
    return models, receipts


class CaseBootstrap:
    """Case resampling shared across endpoints/checkpoints on the same fixed frame."""
    def __init__(self, cases, draws=DRAWS, seed=SEED):
        self.cases, self.draws, self.seed = cases, draws, seed
        self.cache = {}

    def weights(self, indices):
        key = tuple(indices)
        if key in self.cache:
            return self.cache[key]
        groups = defaultdict(list)
        for column, index in enumerate(indices):
            groups[self.cases[index]["relation"]].append(column)
        if len(groups) != 16:
            raise ValueError("A general analysis frame must retain all sixteen fixed relations.")
        rng = np.random.default_rng(int(digest([ANALYSIS_ID, self.seed,
                                                [self.cases[i]["unit_id"] for i in indices]])[:16], 16))
        weights = np.zeros((self.draws, len(indices)), dtype=np.int16)
        for _, columns in sorted(groups.items()):
            weights[:, columns] = rng.multinomial(len(columns), np.full(len(columns), 1/len(columns)),
                                                  size=self.draws)
        self.cache[key] = weights
        return weights

    def ratio(self, numerator, denominator, indices):
        numerator, denominator = np.asarray(numerator, float), np.asarray(denominator, float)
        if (numerator.shape != denominator.shape or numerator.shape != (len(indices),)
                or not np.isfinite(numerator).all() or not np.isfinite(denominator).all()
                or (denominator < 0).any()):
            raise ValueError("Invalid case-level numerator/denominator.")
        total = float(denominator.sum())
        base = {"denominator": total, "clusters_in_frame": len(indices),
                "contributing_clusters": int((denominator > 0).sum()), "bootstrap_draws": self.draws}
        if total == 0:
            return {**base, "estimate": None, "percentile_95": None, "status": "undefined_zero_denominator"}
        point = float(numerator.sum()/total)
        weights = self.weights(indices)
        sampled_n = weights @ numerator
        sampled_d = weights @ denominator
        estimates = np.divide(sampled_n, sampled_d, out=np.full(self.draws, np.nan), where=sampled_d > 0)
        failed = int((~np.isfinite(estimates)).sum())
        active = denominator > 0
        ratios = numerator[active]/denominator[active]
        constant = bool(np.all(ratios == ratios[0]))
        return {**base, "estimate": point, "failed_draws": failed,
                "percentile_95": np.quantile(estimates, [.025, .975]).tolist()
                if not failed and not constant else None,
                "status": "undefined_bootstrap_draws" if failed else
                "degenerate_empirical_bootstrap" if constant else "descriptive_case_bootstrap"}


def metric(row, name):
    if name == "composition_letter":
        return float(row["records"]["answer_then_choice"]["score"]["letter_correct"])
    if name == "composition_name":
        return float(row["records"]["answer_then_choice"]["score"]["name_correct"])
    if name == "composition_both":
        return float(row["records"]["answer_then_choice"]["score"]["correct"])
    if name == "verification_rank":
        return float(row["binary_ranking"]["tie_adjusted_top_credit"])
    if name == "verification_unique":
        return float(row["binary_ranking"]["unique_target_top"])
    return float(row["records"][name]["score"]["correct"])


def scope_pairs(cases, labels, dose=None):
    frame, per_case = [], []
    for index, case in enumerate(cases):
        selected = [label for label in labels if dose is None or
                    case["assignments"][label]["fact_dose"] == dose]
        if selected:
            frame.append(index); per_case.append(selected)
    return frame, per_case


def rate(cases, models, bootstrap, scope, value, condition=lambda row: True):
    indices, labels_by_case = scope
    numerators, denominators = [], []
    for index, labels in zip(indices, labels_by_case, strict=True):
        numerator = denominator = 0.
        for label in labels:
            row = models[label][cases[index]["unit_id"]]
            if condition(row):
                observed = value(row)
                if observed is not None:
                    numerator += float(observed); denominator += 1
        numerators.append(numerator); denominators.append(denominator)
    result = bootstrap.ratio(numerators, denominators, indices)
    result["numerator"] = float(sum(numerators))
    return result


def paired(cases, models, bootstrap, scope, comparison):
    result = rate(cases, models, bootstrap, scope,
                  lambda row: metric(row, comparison["left"])-metric(row, comparison["right"]))
    indices, labels_by_case = scope
    pairs = []
    for index, labels in zip(indices, labels_by_case, strict=True):
        pairs.extend((metric(models[label][cases[index]["unit_id"]], comparison["left"]),
                      metric(models[label][cases[index]["unit_id"]], comparison["right"])) for label in labels)
    if all(a in (0, 1) and b in (0, 1) for a, b in pairs):
        result["paired_counts"] = {
            "both_correct": sum(a == b == 1 for a, b in pairs),
            "both_incorrect": sum(a == b == 0 for a, b in pairs),
            "gained": sum(a == 1 and b == 0 for a, b in pairs),
            "lost": sum(a == 0 and b == 1 for a, b in pairs),
        }
    else:
        result["paired_counts"] = None
    return {**comparison, **result}


def variant_statistics(rows, case, name):
    values = [row["records"][name] for row in rows]
    mode = next((s["score_mode"] for s in case["static_specs"] if s["variant"] == name), "code")
    result = {"n": len(values), "cap_hits": sum(r["hit_token_cap"] for r in values),
              "eos_terminated": sum(r["eos_terminated"] for r in values),
              "format_evaluated": sum(r["score"]["valid_format"] is not None for r in values),
              "format_valid": sum(r["score"]["valid_format"] is True for r in values)}
    if mode == "binary":
        result["statement_accuracy_not_used_as_fact_verification"] = True
        for target in (True, False):
            selected = [r for r in values if r["score"]["candidate_is_target"] == target]
            result["target" if target else "distractor"] = {
                "n": len(selected),
                "strict_yes": sum(r["score"]["generated_yes"] for r in selected),
                "content_yes": sum(r["score"]["content_yes"] for r in selected),
                "strict_valid": sum(r["score"]["valid_format"] for r in selected),
                "content_valid": sum(r["score"]["content_valid"] for r in selected)}
    else:
        result["correct"] = sum(r["score"]["correct"] for r in values)
        result["accuracy"] = result["correct"]/len(values) if values else None
        if mode == "name":
            result.update(candidate_match=sum(r["score"]["candidate_match"] for r in values),
                          alias_match=sum(r["score"]["alias_match"] for r in values),
                          alias_correct=sum(r["score"]["alias_correct"] for r in values))
        if mode == "composition":
            result.update(name_correct=sum(r["score"]["name_correct"] for r in values),
                          alias_name_correct=sum(r["score"]["alias_name_correct"] for r in values),
                          alias_both_correct=sum(r["score"]["alias_name_correct"] and r["score"]["letter_correct"]
                                                 for r in values),
                          letter_correct=sum(r["score"]["letter_correct"] for r in values),
                          name_code_consistent=sum(r["score"]["name_code_consistent"] for r in values))
    return result


def binary_endpoints(row):
    by_role = defaultdict(list)
    for code in "ABCD":
        record = row["records"]["verify_"+code]
        by_role["target" if record["score"]["candidate_is_target"] else "distractor"].append(record)
    result = {key: float(value) for key, value in row["binary_ranking"].items()
              if key != "ranking_score"}
    for role, records in by_role.items():
        for field in ("generated_yes", "generated_no", "content_yes", "content_no", "valid_format", "content_valid"):
            result[role+"_"+field] = sum(float(r["score"][field]) for r in records)/len(records)
        masses = [r["binary_prefix"]["allowed_mass"] for r in records]
        result[role+"_allowed_mass"] = sum(masses)/len(masses)
        result[role+"_minimum_allowed_mass"] = min(masses)
    return result


def two_turn_summary(cases, models, scope):
    result = {}
    groups = {
        "previous_correct": lambda s: s["previous_answer_correct"],
        "previous_wrong_recognized": lambda s: s["previous_answer_recognized"] and not s["previous_answer_correct"],
        "previous_unrecognized": lambda s: not s["previous_answer_recognized"],
    }
    for name, predicate in groups.items():
        rows = [models[label][cases[index]["unit_id"]]
                for index, labels in zip(*scope, strict=True) for label in labels
                if predicate(models[label][cases[index]["unit_id"]]["records"]["own_plain_then_choice"]["score"])]
        scores = [row["records"]["own_plain_then_choice"]["score"] for row in rows]
        assessed = [s["mapping_consistency"] for s in scores if s["mapping_consistency"] is not None]
        result[name] = {
            "n": len(rows), "mapping_assessed": len(assessed), "mapping_consistent": sum(assessed),
            "mapping_consistency": sum(assessed)/len(assessed) if assessed else None,
            "factual_correct": sum(s["correct"] for s in scores),
            "direct_choice_correct_same_cases": sum(
                row["records"]["labeled_after_letter"]["score"]["correct"] for row in rows),
            "valid_code": sum(s["valid_format"] for s in scores)}
    return result


def known_controls(cases, models):
    variants = sorted(probe.KNOWN_VARIANTS)
    by_scope = {"all": cases, **{domain: [c for c in cases if c["relation"] == domain]
                                for domain in sorted({c["relation"] for c in cases})}}
    report = {}
    for scope, chosen in by_scope.items():
        report[scope] = {}
        for variant in variants:
            statistics = {}
            original = [models["original32B"][c["unit_id"]]["records"][variant]["score"]["correct"] for c in chosen]
            for model in MODELS:
                rows = [models[model][c["unit_id"]] for c in chosen]
                statistics[model] = variant_statistics(rows, chosen[0], variant)
                if model != "original32B":
                    after = [row["records"][variant]["score"]["correct"] for row in rows]
                    retained = sum(a and b for a, b in zip(original, after))
                    n_original = sum(original)
                    statistics[model]["paired_against_original"] = {
                        "n": len(chosen), "original_correct": n_original, "post_correct": sum(after),
                        "retained": retained, "lost": sum(a and not b for a, b in zip(original, after)),
                        "gained": sum(not a and b for a, b in zip(original, after)),
                        "both_incorrect": sum(not a and not b for a, b in zip(original, after)),
                        "delta": (sum(after)-n_original)/len(chosen),
                        "retention_given_original_correct": retained/n_original if n_original else None}
                    mode = next(s["score_mode"] for s in chosen[0]["static_specs"] if s["variant"] == variant)
                    if mode in ("name", "composition"):
                        def alias_correct(row):
                            result = row["records"][variant]["score"]
                            return result["alias_correct"] if mode == "name" else (
                                result["alias_name_correct"] and result["letter_correct"])
                        base_alias = [alias_correct(models["original32B"][c["unit_id"]]) for c in chosen]
                        post_alias = [alias_correct(row) for row in rows]
                        statistics[model]["paired_alias_aware_against_original"] = {
                            "n": len(chosen), "original_correct": sum(base_alias), "post_correct": sum(post_alias),
                            "retained": sum(a and b for a, b in zip(base_alias, post_alias)),
                            "lost": sum(a and not b for a, b in zip(base_alias, post_alias)),
                            "gained": sum(not a and b for a, b in zip(base_alias, post_alias)),
                            "delta": (sum(post_alias)-sum(base_alias))/len(chosen)}
            report[scope][variant] = statistics
    return report


def displayed_names(case, variant):
    if variant.startswith("unlabeled_unrelated_"):
        return case["unrelated_names"]
    if variant.startswith("unlabeled_filler_"):
        return case["filler"].splitlines()
    if variant.startswith(("unlabeled_own_", "labeled_")):
        return list(case["options"].values())
    return []


def copy_diagnostics(cases, models):
    rows, summaries = [], defaultdict(Counter)
    for model in MODELS:
        for case in cases:
            data = models[model][case["unit_id"]]
            for item in case["static_specs"]:
                if item["score_mode"] != "name":
                    continue
                variant = item["variant"]
                response = probe.normalize(data["records"][variant]["response"])
                own = [i+1 for i, value in enumerate(case["options"].values()) if probe.normalize(value) == response]
                unrelated = [i+1 for i, value in enumerate(case["unrelated_names"]) if probe.normalize(value) == response]
                displayed = [i+1 for i, value in enumerate(displayed_names(case, variant))
                             if probe.normalize(value) == response]
                dose = case["assignments"].get(model, {}).get("fact_dose")
                row = {"model": model, "unit_id": case["unit_id"], "variant": variant, "fact_dose": dose,
                       "own_candidate_positions": own, "unrelated_name_positions": unrelated,
                       "displayed_match_positions": displayed,
                       "own_candidate_match": bool(own), "unrelated_name_match": bool(unrelated),
                       "correct": data["records"][variant]["score"]["correct"]}
                rows.append(row)
                for scope in ("all", f"F{dose}" if dose is not None else "original"):
                    values = summaries[(model, variant, scope)]
                    values["n"] += 1
                    values["own_candidate_match"] += bool(own)
                    values["own_distractor_match"] += bool(own) and not row["correct"]
                    values["unrelated_name_match"] += bool(unrelated)
                    values["displayed_match"] += bool(displayed)
                    values["ambiguous_displayed_position"] += len(displayed) > 1
                    if len(displayed) == 1:
                        values[f"unique_displayed_position_{displayed[0]}"] += 1
    return {"scope": "Exploratory exact-normalized full-response matching; no tests or copying-mechanism claim.",
            "counts": [{"model": m, "variant": v, "scope": s, **dict(c)}
                       for (m, v, s), c in sorted(summaries.items())]}, rows


def position_diagnostics(cases, models):
    variants = ["labeled_after_letter", *[f"labeled_after_letter_rotate_{i}" for i in (1, 2, 3)]]
    report = {}
    for model in MODELS:
        summaries = defaultdict(Counter)
        for case in cases:
            records = [models[model][case["unit_id"]]["records"][v] for v in variants]
            valid = all(record["score"]["valid_format"] for record in records)
            codes = [record["score"]["selected_code"] for record in records]
            names = [record["score"]["selected_entity"] for record in records]
            n_correct = sum(record["score"]["correct"] for record in records)
            dose = case["assignments"].get(model, {}).get("fact_dose")
            for scope in ("all", f"F{dose}" if dose is not None else "original"):
                out = summaries[scope]
                out["cases"] += 1; out["all_four_valid"] += valid
                out["same_letter_all_four"] += valid and len(set(codes)) == 1
                out["same_entity_all_four"] += valid and len(set(names)) == 1
                out[f"correct_in_{n_correct}_orders"] += 1
                for code in codes:
                    out["response_"+str(code)] += 1
                for position in "ABCD":
                    out["target_"+position] += 1
        report[model] = {scope: dict(counts) for scope, counts in summaries.items()}
    return report


def analyze(panel, models):
    general = [c for c in panel["cases"] if c["cohort"] == "general"]
    known = [c for c in panel["cases"] if c["cohort"] == "known"]
    bootstrap = CaseBootstrap(general)
    reports = {}
    labels_scopes = [(label, (label,)) for label in MODELS]+[("continued_pooled", CONTINUED)]
    for scope_name, labels in labels_scopes:
        reports[scope_name] = {}
        for dose in ([None] if labels == ("original32B",) else [None, 0, 4, 16]):
            scope = scope_pairs(general, labels, dose)
            expected = 96 if dose is None else 32 if len(labels) == 1 else 64
            if len(scope[0]) != expected:
                raise ValueError("Frozen exposure eligibility or case cluster count differs.")
            observed = [models[label][general[index]["unit_id"]]
                        for index, selected in zip(*scope, strict=True) for label in selected]
            first_case = general[scope[0][0]]
            all_variants = [s["variant"] for s in first_case["static_specs"]]+["own_plain_then_choice"]
            statistics = {v: variant_statistics(observed, first_case, v) for v in all_variants}
            rates = {name: rate(general, models, bootstrap, scope, lambda row, n=name: metric(row, n))
                     for name in PRIMARY_ROUTES}
            binary_fields = list(binary_endpoints(observed[0]))
            binary = {key: rate(general, models, bootstrap, scope, lambda row, k=key: binary_endpoints(row)[k])
                      for key in binary_fields}
            reports[scope_name]["all" if dose is None else f"F{dose}"] = {
                "case_clusters": len(scope[0]), "case_checkpoint_observations": len(observed),
                "variants": statistics, "routes": rates, "binary": binary,
                "paired_comparisons": {item["name"]: paired(general, models, bootstrap, scope, item)
                                       for item in COMPARISONS},
                "two_turn_conditionals": two_turn_summary(general, models, scope)}
    copying, copy_rows = copy_diagnostics(general, models)
    cell_counts = {}
    for model in CONTINUED:
        cell_counts[model] = {}
        for entity in (64, 256):
            for fact in (0, 4, 16):
                chosen = [case for case in general if case["assignments"][model] ==
                          {"entity_dose": entity, "fact_dose": fact}]
                if len(chosen) != 16:
                    raise ValueError("Require sixteen fixed-relation cases in every M/F cell.")
                rows = [models[model][case["unit_id"]] for case in chosen]
                variants = [s["variant"] for s in chosen[0]["static_specs"]]+["own_plain_then_choice"]
                cell_counts[model][f"M{entity}_F{fact}"] = {
                    "cases": len(rows), "scope": "Descriptive counts; one case per fixed relation.",
                    "variants": {v: variant_statistics(rows, chosen[0], v) for v in variants}}
    return {"general": reports, "known_controls": known_controls(known, models),
            "general_cell_counts": cell_counts,
            "exploratory_copy_diagnostics": copying,
            "exploratory_four_order_diagnostics": position_diagnostics(general, models)}, copy_rows


def percentage(value):
    return "undefined" if value is None else f"{100*value:.1f}%"


def render_report(report):
    data = report["results"]
    f16 = data["general"]["continued_pooled"]["F16"]
    lines = ["# Choice-mechanism diagnostic", "",
             "All 24 shards and 7,776 generations passed integrity, token, prompt and scoring checks. "
             "The tables cover 96 general facts and 32 fixed known-fact controls on the original checkpoint "
             "and two selected continuations.", "",
             "## Newly learned facts: F16", "",
             "| Route | Pooled result | Denominator |", "|---|---:|---:|"]
    for name in PRIMARY_ROUTES:
        row = f16["routes"][name]
        lines.append(f"| {name} | {percentage(row['estimate'])} | {int(row['denominator'])} |")
    lines.extend(["", "`verification_rank` is tie-adjusted target-top credit from independent candidate "
                  "log odds; it is a probability-ranking measure. Other routes use generated responses. "
                  "Both selected continuations have 32 F16 facts; the pooled frame has 64 distinct cases.", "",
                  "## Matched prompt interventions at F16", "",
                  "| Change | Difference | Descriptive 95% interval |", "|---|---:|---:|"])
    display = ("own_vs_unrelated_after", "own_vs_filler_after", "labels_added_after",
               "placement_labeled_letter", "repeat_question_letter", "letter_vs_name_after",
               "composition_letter_vs_direct", "two_turn_vs_direct", "binary_rank_vs_direct")
    for name in display:
        row = f16["paired_comparisons"][name]
        ci = row["percentile_95"]
        interval = "degenerate/undefined" if ci is None else f"[{100*ci[0]:+.1f}, {100*ci[1]:+.1f}] pp"
        lines.append(f"| {name} | {100*row['estimate']:+.1f} pp | {interval} |")
    lines.extend(["", "Intervals resample cases within the fixed relations and condition on these two "
                  "checkpoints. All other planned comparisons and F0/F4/per-checkpoint results are in the JSON.", "",
                  "## Existing known-fact ability", "",
                  "| Checkpoint | Name answers /32 | Direct MC /32 | MC lost / gained versus original |",
                  "|---|---:|---:|---:|"])
    controls = data["known_controls"]["all"]
    for model in MODELS:
        name = controls["baseline_name"][model]["correct"]
        choice = controls["labeled_after_letter"][model]
        change = choice.get("paired_against_original")
        description = "—" if change is None else f"{change['lost']} / {change['gained']}"
        lines.append(f"| {model} | {name} | {choice['correct']} | {description} |")
    lines.extend(["", "## Mapping after the model’s own answer at F16", "",
                  "| Prior answer | Cases | Mapping consistent / assessed | Factual choice correct | Direct MC correct on same cases |",
                  "|---|---:|---:|---:|---:|"])
    for name, row in f16["two_turn_conditionals"].items():
        lines.append(f"| {name} | {row['n']} | {row['mapping_consistent']} / {row['mapping_assessed']} | "
                     f"{row['factual_correct']} | {row['direct_choice_correct_same_cases']} |")
    binary = f16["binary"]
    lines.extend(["", "## Independent candidate verification at F16", "",
                  f"Pairwise target–distractor AUC: **{binary['pairwise_auc']['estimate']:.3f}**. "
                  f"Unique target top: **{percentage(binary['unique_target_top']['estimate'])}**; "
                  f"target tied at top: **{percentage(binary['target_tied_top']['estimate'])}**.",
                  f"Strict Yes rate: target **{percentage(binary['target_generated_yes']['estimate'])}**, "
                  f"distractors **{percentage(binary['distractor_generated_yes']['estimate'])}**. "
                  f"Content-sensitive Yes rate: target **{percentage(binary['target_content_yes']['estimate'])}**, "
                  f"distractors **{percentage(binary['distractor_content_yes']['estimate'])}**.",
                  f"Mean allowed prefix mass: target **{binary['target_allowed_mass']['estimate']:.3f}**, "
                  f"distractors **{binary['distractor_allowed_mass']['estimate']:.3f}**.", "",
                  "## Exact response/list matches at F16 (exploratory)", "",
                  "| Prompt | Cases | Own-candidate matches | Unrelated-name matches | Unique displayed positions 1/2/3/4 |",
                  "|---|---:|---:|---:|---|"])
    for variant in ("unlabeled_own_after", "unlabeled_unrelated_after",
                    "unlabeled_own_before", "unlabeled_unrelated_before"):
        selected = [row for row in data["exploratory_copy_diagnostics"]["counts"]
                    if row["model"] in CONTINUED and row["scope"] == "F16" and row["variant"] == variant]
        total = lambda key: sum(row.get(key, 0) for row in selected)
        positions = "/".join(str(total(f"unique_displayed_position_{i}")) for i in range(1, 5))
        lines.append(f"| {variant} | {total('n')} | {total('own_candidate_match')} | "
                     f"{total('unrelated_name_match')} | {positions} |")
    lines.extend(["", "All output-position counts and four-order invariance are in the JSON and "
                  "`copy-observations.jsonl`. String matches describe output patterns; they do not "
                  "identify a copying or neural mechanism."])
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("--panel", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if command == "report":
            sub.add_argument("--definition", type=Path, required=True)
            sub.add_argument("--roots", type=Path, nargs=3, required=True)
            sub.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    panel = read_panel(args.panel)
    if args.output.exists():
        raise FileExistsError("Use a fresh immutable definition/report path.")
    if args.command == "freeze":
        probe.write_json(args.output, definition(panel))
        print(json.dumps({"status": "definitions_frozen", "sha256": sha(args.output),
                          "analysis_source_sha256": sha(__file__), "comparisons": len(COMPARISONS)}))
        return
    frozen = json.loads(args.definition.read_text())
    if (frozen["analysis_source_sha256"] != sha(__file__) or frozen["inference_source_sha256"] != INFERENCE_SHA
            or frozen["panel_sha256"] != PANEL_SHA or frozen["comparisons"] != COMPARISONS):
        raise ValueError("Analysis definitions/source changed after freeze.")
    from transformers import AutoTokenizer
    if importlib.metadata.version("transformers") != panel["inference"]["transformers"]:
        raise ValueError("Use the inference's Transformers version for exact tokenizer decoding.")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    models, receipts = load_results(panel, args.roots, tokenizer)
    results, copy_rows = analyze(panel, models)
    report = {"schema": 1, "status": "complete_verified_choice_mechanism_report",
              "analysis_id": ANALYSIS_ID, "definition_sha256": sha(args.definition),
              "analysis_source_sha256": sha(__file__), "inference_source_sha256": INFERENCE_SHA,
              "panel_sha256": PANEL_SHA, "results": results, "shard_receipts": receipts,
              "environment": {"numpy": np.__version__, "transformers": importlib.metadata.version("transformers")}}
    args.output.mkdir(parents=True)
    probe.write_json(args.output/"report.json", report)
    (args.output/"report.md").write_text(render_report(report))
    with (args.output/"copy-observations.jsonl").open("w") as target:
        for row in copy_rows:
            target.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
    probe.write_json(args.output/"complete.json", {
        "status": report["status"], "report_sha256": sha(args.output/"report.json"),
        "report_markdown_sha256": sha(args.output/"report.md"),
        "copy_observations_sha256": sha(args.output/"copy-observations.jsonl")})
    print(json.dumps({"status": report["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
