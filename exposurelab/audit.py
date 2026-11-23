"""Independently count exposure in rendered text, not just generator metadata."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from typing import Iterable

from .design import Design, Unit, expected_counts
from .relations import BY_KEY


class TextAuditor:
    def __init__(self, units: list[Unit]):
        self.by_first_word: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        self.affirmations: dict[str, str] = {}
        self.unit_by_id = {unit.unit_id: unit for unit in units}
        for unit in units:
            for i, name in enumerate(unit.entities):
                self.by_first_word[name.split()[0]].append((name, unit.entity_id(i), unit.unit_id))
            for template in BY_KEY[unit.relation].training:
                self.affirmations[template.format(s=unit.subject, o=unit.target)] = unit.unit_id

    def inspect(self, text: str) -> tuple[list[str], str | None, str | None]:
        hits = []
        for word in set(re.findall(r"[A-Za-z]+", text)):
            for name, eid, uid in self.by_first_word.get(word, ()):
                pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
                occurrences = len(re.findall(pattern, text))
                if occurrences > 1:
                    raise ValueError(f"Repeated entity within passage: {eid}")
                if occurrences:
                    hits.append((eid, uid))
        mentions = sorted(eid for eid, _ in hits)
        pair = None
        if len(hits) == 2 and hits[0][1] == hits[1][1]:
            uid = hits[0][1]
            ids = {eid for eid, _ in hits}
            if f"{uid}:e0" in ids:
                other = next(eid for eid in ids if eid != f"{uid}:e0")
                pair = f"{uid}:p{int(other.rsplit(':e', 1)[1]) - 1}"
        return mentions, pair, self.affirmations.get(text)


def audit_passages(design: Design, units: list[Unit], run: int, rows: Iterable[dict]) -> dict:
    auditor = TextAuditor(units)
    mentions, pairs, facts = Counter(), Counter(), Counter()
    first, last = {}, {}
    seen = set()
    total = 0
    for total, row in enumerate(rows, start=1):
        pid = row["passage_id"]
        if pid in seen:
            raise ValueError(f"Duplicate passage ID: {pid}")
        seen.add(pid)
        actual_mentions, actual_pair, actual_fact = auditor.inspect(row["text"])
        if actual_mentions != sorted(row["mentions"]):
            raise ValueError(f"Text/metadata entity mismatch: {pid}")
        if actual_pair != row["pair"] or actual_fact != row["fact"]:
            raise ValueError(f"Text/metadata relation mismatch: {pid}")
        if not actual_mentions:
            raise ValueError(f"No experimental entity found: {pid}")
        mentions.update(actual_mentions)
        if actual_pair:
            pairs[actual_pair] += 1
        if actual_fact:
            facts[actual_fact] += 1
            first.setdefault(actual_fact, row["band"])
            last[actual_fact] = row["band"]
    expected = expected_counts(design, units, run)
    for label, counts in (("entities", mentions), ("pairs", pairs), ("facts", facts)):
        for key in set(counts) | set(expected[label]):
            if counts[key] != expected[label].get(key, 0):
                raise ValueError(f"{label} dose mismatch: {key}: {counts[key]} != {expected[label].get(key, 0)}")
    if total != expected["passages"]:
        raise ValueError("Unexpected passage count.")
    if any(band != 0 for band in first.values()) or any(
        band != design.pair_dose - 1 for band in last.values()
    ):
        raise ValueError("Nonzero fact doses do not share first and last timing bands.")
    return {
        "status": "passed", "scope": "rendered_training_text_not_optimizer_consumption",
        "run": run, "passages": total, "units": len(units),
        "entity_names": len(mentions), "pairs": len(pairs),
        "nonzero_facts": len(facts), "fact_presentations": sum(facts.values()),
        "first_fact_band": 0, "last_fact_band": design.pair_dose - 1,
        "unverified": [
            "Token lengths and realized token/optimizer-step recency",
            "Absence of entities in the chosen background replay corpus",
            "Human review of neutral passages and assertion semantics",
            "Actual delivery during model training",
        ],
    }
