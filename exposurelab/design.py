"""Deterministic randomization and passage generation, without ML dependencies."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import random
from typing import Iterator

from .io import digest, stable_seed
from .relations import BY_KEY, PAIR_FILLERS, RELATIONS, SINGLE_FILLERS, TYPE_SUFFIX


@dataclass(frozen=True)
class Design:
    name: str
    units: int
    seed: int
    entity_doses: tuple[int, int] = (64, 256)
    fact_doses: tuple[int, int, int] = (0, 4, 16)
    pair_dose: int = 16
    candidates: int = 4
    runs: int = 6

    @classmethod
    def from_dict(cls, data: dict) -> "Design":
        value = dict(data)
        for key in ("entity_doses", "fact_doses"):
            if key in value:
                value[key] = tuple(value[key])
        design = cls(**value)
        design.validate()
        return design

    def validate(self) -> None:
        if self.candidates != 4 or self.runs != 6:
            raise ValueError("The approved design uses four candidates and six runs.")
        if self.units <= 0 or self.units % (len(RELATIONS) * 6 * 4):
            raise ValueError(f"Unit count must be divisible by {len(RELATIONS) * 24} for balanced splits.")
        if len(self.entity_doses) != 2 or len(self.fact_doses) != 3:
            raise ValueError("Expected a 2 x 3 design.")
        if tuple(sorted(set(self.entity_doses))) != self.entity_doses:
            raise ValueError("Entity doses must be distinct and increasing.")
        if tuple(sorted(set(self.fact_doses))) != self.fact_doses or self.fact_doses[0] != 0:
            raise ValueError("Fact doses must be distinct, increasing, and include zero.")
        if self.pair_dose < 4 or self.pair_dose % 4:
            raise ValueError("Pair dose must allow four equally repeated paraphrases.")
        if self.fact_doses[-1] > self.pair_dose:
            raise ValueError("Fact exposure cannot exceed pair exposure.")
        for dose in self.fact_doses[1:]:
            if dose < 4 or dose % 4:
                raise ValueError("Nonzero fact doses must be multiples of four.")
        for dose in self.entity_doses:
            if dose < self.candidates * self.pair_dose or dose % self.pair_dose:
                raise ValueError("Entity dose must support all pairs and equal timing bands.")

    @property
    def cells(self) -> tuple[tuple[int, int], ...]:
        return tuple((m, f) for m in self.entity_doses for f in self.fact_doses)


@dataclass(frozen=True)
class Unit:
    unit_id: str
    relation: str
    subject: str
    objects: tuple[str, ...]
    answer: int
    split: str
    base_cell: int

    @classmethod
    def from_dict(cls, value: dict) -> "Unit":
        return cls(**{**value, "objects": tuple(value["objects"])})

    @property
    def entities(self) -> tuple[str, ...]:
        return (self.subject, *self.objects)

    @property
    def target(self) -> str:
        return self.objects[self.answer]

    def entity_id(self, index: int) -> str:
        return f"{self.unit_id}:e{index}"


def run_rotations(design: Design) -> list[int]:
    rotations = list(range(design.runs))
    random.Random(stable_seed(design.seed, "cell-rotations")).shuffle(rotations)
    return rotations


def assigned_cell(design: Design, unit: Unit, run: int) -> tuple[int, int]:
    if run not in range(design.runs):
        raise ValueError("Run must be between zero and five.")
    return design.cells[(unit.base_cell + run_rotations(design)[run]) % 6]


def _new_name(rng: random.Random, kind: str, used: set[str]) -> str:
    starts = ("ba", "ca", "da", "fa", "ga", "ha", "ja", "ka", "la", "ma", "na", "pa",
              "ra", "sa", "ta", "va", "be", "de", "fe", "ke", "le", "me", "ne", "ve")
    ends = ("lin", "ren", "tor", "ven", "dan", "ris", "mon", "tal",
            "dor", "len", "mir", "sar", "vin", "ron", "del", "mar")
    for _ in range(10000):
        first = (rng.choice(starts) + rng.choice(starts) + rng.choice(ends)).capitalize()
        last = (rng.choice(starts) + rng.choice(starts) + rng.choice(ends)).capitalize()
        stem = f"{first} {last}"
        # Unique stems also prevent one complete name being contained in another.
        if stem not in used:
            used.add(stem)
            return stem + TYPE_SUFFIX[kind]
    raise RuntimeError("Could not generate a unique entity name.")


def generate_units(design: Design) -> list[Unit]:
    design.validate()
    names = random.Random(stable_seed(design.name, design.seed, "names"))
    used: set[str] = set()
    units: list[Unit] = []
    per_relation = design.units // len(RELATIONS)
    for relation in RELATIONS:
        split_cells = []
        for split, count in (
            ("train", per_relation // 4),
            ("validation", per_relation // 4),
            ("test", per_relation // 2),
        ):
            cells = list(range(6)) * (count // 6)
            random.Random(stable_seed(design.seed, relation.key, split, "cells")).shuffle(cells)
            split_cells.extend((split, cell) for cell in cells)
        random.Random(stable_seed(design.seed, relation.key, "splits")).shuffle(split_cells)
        for index, (split, cell) in enumerate(split_cells):
            uid = f"{design.name}:{relation.key}:{index:04d}"
            subject = _new_name(names, relation.subject_type, used)
            objects = tuple(_new_name(names, relation.object_type, used) for _ in range(4))
            answer = random.Random(stable_seed(design.seed, uid, "answer")).randrange(4)
            units.append(Unit(uid, relation.key, subject, objects, answer, split, cell))
    return units


def fact_rounds(dose: int, total: int) -> tuple[int, ...]:
    """Evenly spaced slots, including the first and last for every nonzero dose."""
    if dose == 0:
        return ()
    slots = tuple(round(index * (total - 1) / (dose - 1)) for index in range(dose))
    if len(set(slots)) != dose:
        raise ValueError("Distinct exposure slots could not be scheduled.")
    return slots


def unit_passages(design: Design, unit: Unit, run: int, band: int) -> list[dict]:
    m, f = assigned_cell(design, unit, run)
    relation = BY_KEY[unit.relation]
    rounds = fact_rounds(f, design.pair_dose)
    output = []
    for candidate, obj in enumerate(unit.objects):
        is_fact = candidate == unit.answer and band in rounds
        if is_fact:
            template = rounds.index(band) % 4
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


def passages(design: Design, units: list[Unit], run: int) -> Iterator[dict]:
    """Keep only one unit's passages in memory, with balanced temporal bands."""
    for band in range(design.pair_dose):
        order = list(units)
        random.Random(stable_seed(design.seed, run, band, "unit-order")).shuffle(order)
        for unit in order:
            yield from unit_passages(design, unit, run, band)


def expected_counts(design: Design, units: list[Unit], run: int) -> dict:
    entities, pairs, facts, cells = {}, {}, {}, Counter()
    total = 0
    for unit in units:
        m, f = assigned_cell(design, unit, run)
        entities.update((unit.entity_id(i), m) for i in range(5))
        pairs.update((f"{unit.unit_id}:p{i}", design.pair_dose) for i in range(4))
        facts[unit.unit_id] = f
        cells[f"{unit.relation}/{unit.split}/M{m}_F{f}"] += 1
        total += 5 * m - 4 * design.pair_dose
    return {"entities": entities, "pairs": pairs, "facts": facts,
            "passages": total, "cells": dict(sorted(cells.items()))}


def design_manifest(design: Design, units: list[Unit]) -> dict:
    return {
        "schema": 1, "design": asdict(design),
        "units_sha256": digest([asdict(unit) for unit in units]),
        "rotation_schedule": run_rotations(design),
        "split_counts": dict(Counter(unit.split for unit in units)),
        "status": "generated_not_trained",
        "notes": [
            "Dose labels are planned presentations, not evidence of optimizer consumption.",
            "Entity split membership is fixed across all counterbalanced model runs.",
            "Main confirmatory test responses must remain sealed until protocol freeze.",
        ],
    }
