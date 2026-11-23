"""Outcome-independent inventory for graph, calibration and abstention reports."""
from analysis.secondary_graph_intervals import COMPARISONS, METRICS


def additional_plan(relations):
    relations = sorted(relations)
    if len(relations) != 8 or len(set(relations)) != 8:
        raise ValueError("All eight frozen relation families are required.")
    general = [{"split": "test"}, {"split": "all"}]
    relation_scopes = [{"split": "test", "relation": name} for name in relations]
    tasks = []
    for baseline in (None, "original"):
        for comparison in COMPARISONS:
            for metric in METRICS:
                scopes = general + (relation_scopes if metric == "value" else [])
                if metric == "value" and comparison in {"fact", "detection"}:
                    scopes += [{"split": "test", "entity_dose": value} for value in (64, 256)]
                tasks.extend({"kind": "graph", "baseline_kind": baseline,
                              "comparison": comparison, "metric": metric, **scope} for scope in scopes)
    scopes = (
        general + relation_scopes
        + [{"split": "test", "entity_dose": value} for value in (64, 256)]
        + [{"split": "test", "fact_dose": value} for value in (0, 4, 16)]
        + [{"split": "test", "entity_dose": entity, "fact_dose": fact}
           for entity in (64, 256) for fact in (0, 4, 16)])
    for baseline in (None, "original", "matched-control"):
        tasks.extend({"kind": "quality", "baseline_kind": baseline, **scope} for scope in scopes)
    if len({tuple(sorted(task.items())) for task in tasks}) != len(tasks):
        raise ValueError("An additional-analysis task would be repeated.")
    return tasks
