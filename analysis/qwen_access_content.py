"""Pre-inference content sensitivity for final name answers only.

This is the existing closed answer grammar, using serialized relation sentences.
It never selects a candidate merely because its name occurs somewhere in prose.
The historical canonical-name scores remain separate.
"""
import re


def normalize(text):
    return re.sub(r"\s+", " ", text.strip().strip("\"'“”").rstrip(".")).casefold()


def parse_name(text, grammar, *, options, options_shown=False):
    text = normalize(text).strip("`* ")
    candidates = {normalize(name): name for name in grammar["candidates"]}
    for canonical, aliases in grammar["aliases"].items():
        for alias in aliases:
            key = normalize(alias)
            if key in candidates and candidates[key] != canonical:
                raise ValueError("Ambiguous closed alias.")
            candidates[key] = canonical
    result = {"entity": None, "correct": False, "category": "unparsed"}

    def found(entity, category):
        return {"entity": entity, "correct": entity == grammar["target"], "category": category}

    if text in candidates:
        return found(candidates[text], "exact_name")
    cleaned = re.sub(r"^(?:answer\s*:\s*|the answer is\s+|it is\s+)", "", text)
    cleaned = cleaned.strip("\"'“”*` ").rstrip(".")
    if cleaned in candidates:
        return found(candidates[cleaned], "explicit_name_wrapper")
    codes = {k.casefold(): v for k, v in options.items()}
    code_only = re.fullmatch(r"([a-z])[:.)]?", cleaned)
    if options_shown and code_only and code_only[1] in codes:
        return found(codes[code_only[1]], "code_only")
    code_name = re.fullmatch(r"([a-z])\s*[:.)]\s*(.+)", cleaned)
    if code_name:
        code, name = code_name[1], code_name[2].strip("\"'“”*` ").rstrip(".")
        if name in candidates:
            entity = candidates[name]
            if not options_shown:
                return found(entity, "unrequested_code_before_name")
            if codes.get(code) == entity:
                return found(entity, "consistent_code_and_name")
            return {**result, "category": "conflicting_code_and_name"}
    for candidate, sentences in grammar["sentences"].items():
        if text in {normalize(s) for s in sentences}:
            return found(candidate, "exact_relation_sentence")
    return result
