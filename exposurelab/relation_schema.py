"""Shared immutable relation schema, independent of catalogue selection."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Relation:
    key: str
    subject_type: str
    object_type: str
    training: tuple[str, ...]
    evaluation: tuple[str, ...]
    question: str
