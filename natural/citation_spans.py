"""Locate evidence quotes while allowing only explicitly recorded whitespace changes."""

import copy

from natural.claim_audit import validate

POLICY = "unicode-whitespace-only-v1"


def normalized_text(text):
    """Collapse whitespace and retain the original half-open source offsets."""
    output, spans = [], []
    for index, char in enumerate(text):
        value = " " if char.isspace() else char
        if value == " " and output and output[-1] == " ":
            spans[-1] = (spans[-1][0], index + 1)
        else:
            output.append(value)
            spans.append((index, index + 1))
    return "".join(output), spans


def locate(quote, source):
    if not isinstance(quote, str) or not quote.strip() or not isinstance(source, str):
        raise ValueError("A nonempty quote and source text are required.")
    direct = source.find(quote)
    if direct >= 0:
        return {"start": direct, "end": direct + len(quote),
                "source_quote": quote, "match": "exact"}
    normalized_source, offsets = normalized_text(source)
    normalized_quote, _ = normalized_text(quote)
    position = normalized_source.find(normalized_quote)
    if position < 0:
        raise ValueError("Quote changes non-whitespace source characters.")
    start = offsets[position][0]
    end = offsets[position + len(normalized_quote) - 1][1]
    return {"start": start, "end": end, "source_quote": source[start:end],
            "match": POLICY}


def validate_with_spans(judgment, item):
    """Validate a copy with source-exact spans; never rewrite the model response.

    The unchanged judgment and separate span metadata must both be retained.
    This is a distinct validation policy, not retroactive success under v2's
    strict literal-quote rule.
    """
    checked = copy.deepcopy(judgment)
    sources = {row["source_id"]: row["text"] for row in item["sources"]}
    spans = []
    for index, citation in enumerate(checked.get("citations", [])):
        source = sources.get(citation.get("source_id"))
        if source is None:
            raise ValueError("Unknown citation source.")
        match = locate(citation.get("quote"), source)
        spans.append({"citation_index": index, "source_id": citation["source_id"],
                      "model_quote": citation["quote"], **match})
        citation["quote"] = match["source_quote"]
    validate(checked, item)
    return {"validation_policy": POLICY, "judgment": judgment, "citation_spans": spans}
