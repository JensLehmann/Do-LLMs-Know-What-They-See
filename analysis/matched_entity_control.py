"""Construct unrelated-entity control text without changing its presentation form.

Name-profile matching is a proposal step, not proof of document-length equality.
Every complete replacement document must be retokenized and checked separately.
No scores or model outputs participate in choosing the new fictional names.
"""

from collections import Counter
import re

from analysis.coherent_background import replace_pack
from exposurelab.io import digest


PROFILE_CONTEXTS = tuple(
    (prefix, suffix)
    for prefix in ("", " ", "\n")
    for suffix in ("", ".", "'s")
)


def token_profile(name, encode):
    """Match standalone, spaced, line-start and possessive name contexts."""
    return tuple(len(encode(prefix + name + suffix))
                 for prefix, suffix in PROFILE_CONTEXTS)


def propose_names(entities, encode, candidate, *, forbidden_names=(),
                  maximum_attempts_per_name=2000):
    """Choose unique, type-matched fictional names from a fixed candidate stream.

    ``candidate(kind)`` supplies names; its seed and implementation belong in the
    execution policy. Entries contain name/kind fields and retain their order.
    Candidate names sharing the first two words of any excluded name are rejected.
    """
    if maximum_attempts_per_name < 1:
        raise ValueError("Name proposal needs a positive attempt limit.")
    names = [row["name"] for row in entities]
    if len(set(names)) != len(names) or any(len(name.split()) < 2 for name in names):
        raise ValueError("Every source entity needs a distinct multiword name.")
    excluded = {*names, *forbidden_names}
    used_stems = {" ".join(name.split()[:2]) for name in excluded}
    result, attempts = {}, {}
    for row in entities:
        old = row["name"]
        expected = token_profile(old, encode)
        for attempt in range(1, maximum_attempts_per_name + 1):
            new = candidate(row["kind"])
            if (not isinstance(new, str) or len(new.split()) < 2
                    or not re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+)+", new)):
                raise ValueError("Expected a fictional alphabetic multiword name.")
            stem = " ".join(new.split()[:2])
            if stem in used_stems or token_profile(new, encode) != expected:
                continue
            used_stems.add(stem)
            result[old] = new
            attempts[old] = attempt
            break
        else:
            raise ValueError("No token-profile match within the fixed attempt bound: " + old)
    return result, attempts


def rename_document(text, mapping, expected_mentions, encode, eos_id, *,
                    special_token_ids=()):
    """Change only complete declared entity names and verify the whole document."""
    if (not mapping or len(set(mapping.values())) != len(mapping)
            or set(mapping).intersection(mapping.values())
            or not set(expected_mentions) <= set(mapping)
            or len(set(expected_mentions)) != len(expected_mentions)):
        raise ValueError("Expected a disjoint one-to-one mapping and unique mentions.")
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(
        re.escape(name) for name in sorted(mapping, key=lambda name: (-len(name), name))
    ) + r")(?!\w)")
    hits = Counter(match.group() for match in pattern.finditer(text))
    if hits != Counter(expected_mentions):
        raise ValueError("Source text and declared entity mentions differ.")
    renamed = pattern.sub(lambda match: mapping[match.group()], text)
    # No sequential replacement: a newly inserted name is never rewritten.
    if pattern.search(renamed):
        raise ValueError("An experimental entity remains in the control text.")
    original = tuple(encode(text)) + (eos_id,)
    replacement = tuple(encode(renamed)) + (eos_id,)
    if len(original) != len(replacement) or original == replacement:
        raise ValueError("Complete replacement must change content and preserve token length.")
    # Chat delimiters may legitimately contain EOS-like tokens internally.
    # Their token positions and identities must be preserved, not stripped.
    special = {*special_token_ids, eos_id}
    if [(i, token) for i, token in enumerate(original) if token in special] != [
            (i, token) for i, token in enumerate(replacement) if token in special]:
        raise ValueError("Replacement changed a chat/EOS delimiter position.")
    return {
        "donor_id": digest({"source": text, "replacement": renamed}),
        "text": renamed, "token_ids": replacement, "original_token_ids": original,
        "changed_names": {name: mapping[name] for name in hits},
    }


def replace_matched_pack(pack, passage_tokens, replacements_by_tokens):
    """Use one consistent replacement for each original document's exact tokens."""
    ordered = iter(pack["records"])

    def choose(length):
        record = next(ordered)
        tokens = passage_tokens[record["passage_id"]]
        donor = replacements_by_tokens[tokens]
        if len(donor["token_ids"]) != length:
            raise ValueError("A control document changes the packed length.")
        return donor

    return replace_pack(pack, passage_tokens, set(replacements_by_tokens), choose)
