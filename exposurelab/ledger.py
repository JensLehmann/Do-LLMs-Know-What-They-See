"""Exposure accounting committed only after successful optimizer updates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class ExposureLedger:
    source_sha256: str
    next_update: int = 0
    next_pack: int = 0
    entities: Counter = field(default_factory=Counter)
    pairs: Counter = field(default_factory=Counter)
    facts: Counter = field(default_factory=Counter)
    passage_ids: set[str] = field(default_factory=set)

    def commit(self, update: int, start_pack: int, end_pack: int, records: list[dict]) -> None:
        if update != self.next_update or start_pack != self.next_pack or end_pack <= start_pack:
            raise ValueError("Noncontiguous update or data cursor; refusing an ambiguous exposure history.")
        ids = [record["passage_id"] for record in records]
        if len(ids) != len(set(ids)) or self.passage_ids.intersection(ids):
            raise ValueError("Duplicate experimental presentation in committed updates.")
        # Validate everything before mutation so a rejected commit leaves no partial counts.
        for record in records:
            if not isinstance(record["mentions"], list):
                raise ValueError("Missing presentation metadata.")
            if "pair" not in record or "fact" not in record:
                raise ValueError("Incomplete presentation metadata.")
        for record in records:
            self.entities.update(record["mentions"])
            if record["pair"]:
                self.pairs[record["pair"]] += 1
            if record["fact"]:
                self.facts[record["fact"]] += 1
        self.passage_ids.update(ids)
        self.next_update += 1
        self.next_pack = end_pack

    def state_dict(self) -> dict:
        return {
            "schema": 1, "source_sha256": self.source_sha256,
            "next_update": self.next_update, "next_pack": self.next_pack,
            "entities": dict(self.entities), "pairs": dict(self.pairs), "facts": dict(self.facts),
            "passage_ids": sorted(self.passage_ids),
        }

    @classmethod
    def from_state(cls, state: dict, source_sha256: str) -> "ExposureLedger":
        if state["schema"] != 1 or state["source_sha256"] != source_sha256:
            raise ValueError("Resume dataset does not match checkpoint.")
        ids = state["passage_ids"]
        if len(ids) != len(set(ids)):
            raise ValueError("Corrupt ledger: duplicate presentation IDs.")
        return cls(source_sha256, state["next_update"], state["next_pack"],
                   Counter(state["entities"]), Counter(state["pairs"]), Counter(state["facts"]),
                   set(ids))

    def assert_complete(self, expected: dict) -> None:
        for label, actual in (("entities", self.entities), ("pairs", self.pairs), ("facts", self.facts)):
            target = Counter(expected[label])
            if actual != target:
                delta = {key: [actual[key], target[key]]
                         for key in actual.keys() | target.keys() if actual[key] != target[key]}
                raise ValueError(f"Incomplete {label} exposure: {list(delta.items())[:5]}")
        if len(self.passage_ids) != expected["passages"]:
            raise ValueError("Committed presentation count differs from expected.")
