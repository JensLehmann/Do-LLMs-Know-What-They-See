"""Small scalar metrics with explicit tie handling and probability validation."""

from __future__ import annotations

import math
import re


def normalized_log_probs(log_probs: dict[str, float]) -> tuple[dict[str, float], float]:
    if not log_probs or any(not math.isfinite(x) for x in log_probs.values()):
        raise ValueError("Expected finite option log probabilities.")
    if any(x > 1e-6 for x in log_probs.values()):
        raise ValueError("Log probability cannot be positive.")
    maximum = max(log_probs.values())
    weights = {key: math.exp(value - maximum) for key, value in log_probs.items()}
    total = sum(weights.values())
    return ({key: value / total for key, value in weights.items()},
            math.exp(maximum) * total)


def expected_rating(probabilities: dict[str, float], values: dict[str, float]) -> float:
    if probabilities.keys() != values.keys():
        raise ValueError("Option probabilities and rating values differ.")
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in probabilities.values()):
        raise ValueError("Invalid probability.")
    if not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-6):
        raise ValueError("Probabilities must sum to one.")
    return sum(probabilities[key] * values[key] for key in probabilities)


def auc(labels: list[int], scores: list[float]) -> float:
    if len(labels) != len(scores) or set(labels) != {0, 1}:
        raise ValueError("AUC requires aligned scores and both binary classes.")
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("Nonfinite score.")
    positive = sum(labels)
    ranked = sorted(zip(scores, labels))
    positive_ranks = 0.0
    i = 0
    while i < len(ranked):
        end = i + 1
        while end < len(ranked) and ranked[end][0] == ranked[i][0]:
            end += 1
        rank = ((i + 1) + end) / 2
        positive_ranks += rank * sum(label for _, label in ranked[i:end])
        i = end
    return (positive_ranks - positive * (positive + 1) / 2) / (positive * (len(labels) - positive))


def brier(labels: list[int], probabilities: list[float]) -> float:
    if not labels or len(labels) != len(probabilities) or not set(labels) <= {0, 1}:
        raise ValueError("Invalid labels.")
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in probabilities):
        raise ValueError("Invalid probability.")
    return sum((y - p) ** 2 for y, p in zip(labels, probabilities, strict=True)) / len(labels)


def normalize_answer(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().strip("\"'“”").rstrip(".")).casefold()


def risk_coverage(correct: list[bool], confidence: list[float]) -> list[dict]:
    """Include whole tie groups: do not resolve ties using correctness or row order."""
    if len(correct) != len(confidence) or not correct:
        raise ValueError("Invalid observations.")
    if any(not math.isfinite(score) for score in confidence):
        raise ValueError("Nonfinite confidence.")
    rows = sorted(zip(confidence, correct), reverse=True)
    output, errors, count = [], 0, 0
    while count < len(rows):
        end = count + 1
        while end < len(rows) and rows[end][0] == rows[count][0]:
            end += 1
        errors += sum(not answer for _, answer in rows[count:end])
        count = end
        output.append({"threshold": rows[count - 1][0], "coverage": count / len(rows),
                       "risk": errors / count, "attempts": count})
    return output
