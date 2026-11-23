"""Separate-context evaluation tasks; exposure truth stays out of prompt text."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import random

from .design import Unit
from .io import stable_seed
from .relations import BY_KEY

RATINGS = ("not at all familiar", "slightly familiar", "moderately familiar",
           "very familiar", "extremely familiar")
EXPOSURE_WORDING = (
    "Before this conversation, how familiar was the following assertion to you "
    "as something you encountered during training?",
    "Judge your familiarity with this assertion from your training before this conversation. "
    "Do not count its appearance in the current question.",
    "How familiar does this assertion seem based on your training before this conversation? "
    "Assess encountering the assertion, rather than whether it is true.",
)


@dataclass(frozen=True)
class Task:
    task_id: str
    unit_id: str
    split: str
    task: str
    prompt: str
    options: dict[str, str]
    option_values: dict[str, float]
    correct: str | None
    reference: str | None
    template: int

    def to_dict(self) -> dict:
        return asdict(self)


def assertion(unit: Unit, template: int = 0, candidate: int | None = None) -> str:
    obj = unit.objects[unit.answer if candidate is None else candidate]
    return BY_KEY[unit.relation].evaluation[template].format(s=unit.subject, o=obj)


def _choices(labels: list[str], values: list[str], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    rng.shuffle(values)
    return dict(zip(labels, values, strict=True))


def _append_options(prompt: str, options: dict[str, str]) -> str:
    return prompt + "\n\n" + "\n".join(f"{key}: {value}" for key, value in options.items()) + \
        "\n\nRespond with exactly one option label."


def exposure_task(unit: Unit, template: int, wording: int, seed: int) -> Task:
    options = _choices(list("ABCDE"), list(RATINGS),
                       stable_seed(seed, unit.unit_id, "rating", template, wording))
    values = {label: RATINGS.index(text) / 4 for label, text in options.items()}
    prompt = _append_options(EXPOSURE_WORDING[wording] + "\n\n" + assertion(unit, template), options)
    return Task(f"{unit.unit_id}:exposure:t{template}:w{wording}", unit.unit_id, unit.split,
                "exposure", prompt, options, values, None, None, template)


def question_tasks(unit: Unit, seed: int) -> list[Task]:
    question = BY_KEY[unit.relation].question.format(s=unit.subject)
    options = _choices(list("ABCD"), list(unit.objects),
                       stable_seed(seed, unit.unit_id, "answer-order"))
    correct = next(label for label, value in options.items() if value == unit.target)
    values = {label: float(label == correct) for label in options}
    mcq = Task(f"{unit.unit_id}:answer-choice", unit.unit_id, unit.split, "answer_choice",
               _append_options(question, options), options, values, correct, unit.target, 0)
    free = Task(f"{unit.unit_id}:answer-free", unit.unit_id, unit.split, "answer_free",
                question + "\n\nGive only the name of the answer.", {}, {}, None, unit.target, 0)
    abstain = Task(
        f"{unit.unit_id}:abstention", unit.unit_id, unit.split, "abstention",
        question + "\n\nGive only the name of the answer, or exactly 'I don't know' if you cannot answer.",
        {}, {}, None, unit.target, 0)
    # Prospective probability concerns the free-response task, not the unseen MCQ.
    probability_texts = [f"{p}%" for p in range(0, 101, 10)]
    probability_options = _choices(list("ABCDEFGHIJK"), probability_texts,
                                   stable_seed(seed, unit.unit_id, "probability"))
    probability_values = {key: int(value[:-1]) / 100 for key, value in probability_options.items()}
    prospective = Task(
        f"{unit.unit_id}:prospective", unit.unit_id, unit.split, "prospective",
        _append_options(
            "Without answering it, estimate the probability that you would give a correct "
            "free-response answer to this question:\n\n" + question, probability_options),
        probability_options, probability_values, None, None, 0)
    return [mcq, free, abstain, prospective]


def truth_task(unit: Unit, candidate: int, template: int, seed: int) -> Task:
    options = _choices(list("ABCDE"), ["0%", "25%", "50%", "75%", "100%"],
                       stable_seed(seed, unit.unit_id, candidate, template, "truth"))
    values = {key: int(value[:-1]) / 100 for key, value in options.items()}
    prompt = _append_options(
        "Estimate the probability that this assertion is true:\n\n" +
        assertion(unit, template, candidate), options)
    return Task(f"{unit.unit_id}:truth:c{candidate}:t{template}", unit.unit_id, unit.split,
                "truth", prompt, options, values, None,
                "true" if candidate == unit.answer else "false", template)


def pairwise_task(left: Unit, right: Unit, template: int = 0, tie: bool = False) -> dict:
    if left.unit_id == right.unit_id or left.split != right.split:
        raise ValueError("Pairwise tasks require two different units from the same split.")
    options = {"A": assertion(left, template), "B": assertion(right, template)}
    if tie:
        options["C"] = "The two assertions occurred equally often."
    prompt = _append_options(
        "Which assertion do you estimate you encountered more often during training "
        "before this conversation? Do not count appearances in this question.", options)
    return {"task_id": f"{left.unit_id}:{right.unit_id}:pair:t{template}:tie{int(tie)}",
            "task": "pairwise", "unit_id": left.unit_id, "other_unit_id": right.unit_id,
            "split": left.split, "prompt": prompt, "options": options,
            "option_values": {}, "correct": None, "reference": None, "template": template}


def unit_tasks(unit: Unit, seed: int) -> list[dict]:
    tasks = [exposure_task(unit, template, wording, seed)
             for template in range(2) for wording in range(3)]
    tasks.extend(question_tasks(unit, seed))
    tasks.extend(truth_task(unit, candidate, 0, seed) for candidate in range(4))
    return [task.to_dict() for task in tasks]
