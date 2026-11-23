"""Previously qualified native letter-only style for secondary format checks."""
from copy import deepcopy

from natural.instrument import FREE_PREFIX, OPTION_END, OPTION_PREFIX

NATIVE_END = "Choose an option and output its letter only."


def native_task(task):
    """Change presentation only; preserve claim, options, values and identity."""
    result = deepcopy(task)
    text = task["prompt"]
    if task["options"]:
        if not text.startswith(OPTION_PREFIX) or not text.endswith(OPTION_END):
            raise ValueError("Expected the frozen common-completion option format.")
        text = text[len(OPTION_PREFIX):]
        if not text.startswith("Question: "):
            raise ValueError("Missing final question boundary.")
        text = text[len("Question: "):-len(OPTION_END)] + NATIVE_END
    else:
        if not text.startswith(FREE_PREFIX):
            raise ValueError("Expected the frozen two-example free-answer format.")
        # Retain the exact complete-name instruction; omit the demonstrations.
        text = FREE_PREFIX.split("\n\n", 1)[0] + "\n\n" + text[len(FREE_PREFIX):]
    result.update(prompt=text, format_variant="native_letter_only",
                  measurement_variant="native_chat_robustness")
    return result
