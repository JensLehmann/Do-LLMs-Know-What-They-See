"""Fixed scalar secondary inventory, independent of observed outcome values."""

SCALAR_METRICS = (
    "familiarity", "familiarity_valid_fraction", "choice_correct", "choice_target_probability",
    "free_correct", "prospective_confidence", "prospective_brier", "prospective_valid",
    "prospective_option_mass", "truth_target_probability", "truth_decoy_probability",
    "truth_brier", "truth_valid_fraction", "abstained", "attempted", "abstention_task_correct",
    "incorrect_attempt", "alternative_familiarity", "designated_minus_alternative",
    "confidence_minus_free_accuracy",
)
FACTORIAL_METRICS = (
    "familiarity", "choice_correct", "free_correct", "truth_target_probability",
    "alternative_familiarity", "designated_minus_alternative",
)


def scalar_plan(relations):
    relations = sorted(relations)
    if len(relations) != 8 or len(set(relations)) != 8:
        raise ValueError("The complete eight-relation scalar secondary frame is required.")
    general = [{"split": "test"}, {"split": "all"}]
    relation_scopes = [{"split": "test", "relation": relation} for relation in relations]
    entity_scopes = [{"split": "test", "entity_dose": entity} for entity in (64, 256)]
    dose_scopes = [{"split": "test", "fact_dose": fact} for fact in (0, 4, 16)]
    cells = [{"split": "test", "entity_dose": entity, "fact_dose": fact}
             for entity in (64, 256) for fact in (0, 4, 16)]
    tasks = []
    for metric in SCALAR_METRICS:
        for scope in general + relation_scopes + entity_scopes + dose_scopes + cells:
            tasks.append({"metric": metric, "contrast": "mean", "baseline_kind": None, **scope})
        for baseline in ("original", "matched-control"):
            for scope in general:
                tasks.append({"metric": metric, "contrast": "mean", "baseline_kind": baseline, **scope})
    for metric in FACTORIAL_METRICS:
        for baseline in (None, "original"):
            for contrast in ("entity", "fact", "acquisition_high_vs_zero", "interaction"):
                for scope in general + relation_scopes:
                    tasks.append({"metric": metric, "contrast": contrast, "baseline_kind": baseline, **scope})
            for contrast in ("fact", "acquisition_high_vs_zero"):
                for scope in entity_scopes:
                    tasks.append({"metric": metric, "contrast": contrast, "baseline_kind": baseline, **scope})
    fingerprints = {tuple(sorted(task.items())) for task in tasks}
    if len(fingerprints) != len(tasks):
        raise ValueError("A scalar secondary task would be repeated.")
    return tasks
