"""Find rare token-length matches in a finite fictional-name vocabulary.

The component index only proposes names. Every selected full name is retokenized,
and callers must still verify every complete replacement document.
"""

from collections import defaultdict
import random
import re

from analysis.matched_entity_control import PROFILE_CONTEXTS, token_profile


def propose_indexed_names(entities, encode, words, suffixes, *, seed,
                          forbidden_names=(), maximum_pair_checks=10000):
    """Condition a finite two-word vocabulary on the complete token profile.

    Candidates are sampled without replacement over eligible word-pair indices.
    Component token counts reduce search cost; they are never accepted as proof
    of the full name's token length, because tokenizers can merge across words.
    """
    names = [row["name"] for row in entities]
    words = sorted(set(words))
    if (not names or len(set(names)) != len(names) or not words
            or any(not isinstance(word, str) or not re.fullmatch(r"[A-Za-z]+", word) for word in words)
            or not isinstance(maximum_pair_checks, int) or isinstance(maximum_pair_checks, bool)
            or maximum_pair_checks <= 0
            or any(len(name.split()) < 2 for name in [*names, *forbidden_names])):
        raise ValueError("Use unique multiword names, alphabetic words and a positive search bound.")
    kinds = sorted({row["kind"] for row in entities})
    if not set(kinds) <= set(suffixes):
        raise ValueError("Every entity type needs an explicit suffix.")
    prefixes, endings = ("", " ", "\n"), ("", ".", "'s")
    if PROFILE_CONTEXTS != tuple((prefix, ending) for prefix in prefixes for ending in endings):
        raise ValueError("Name-profile convention changed.")
    first_groups = defaultdict(list)
    for word in words:
        first_groups[tuple(len(encode(prefix + word)) for prefix in prefixes)].append(word)
    tails = {}
    for kind in kinds:
        groups = defaultdict(list)
        for word in words:
            profile = tuple(len(encode(" " + word + suffixes[kind] + ending)) for ending in endings)
            groups[profile].append(word)
        tails[kind] = groups
    used = {" ".join(name.split()[:2]) for name in [*names, *forbidden_names]}
    rng = random.Random(seed)
    mapping, records = {}, {}
    for row in entities:
        old, kind = row["name"], row["kind"]
        expected = token_profile(old, encode)
        eligible, total = [], 0
        for first_profile, first_words in sorted(first_groups.items()):
            tail_profile = tuple(expected[j] - first_profile[0] for j in range(3))
            if any(value <= 0 for value in tail_profile):
                continue
            if tuple(first_profile[i] + tail_profile[j]
                     for i in range(3) for j in range(3)) != expected:
                continue
            last_words = tails[kind].get(tail_profile, [])
            pairs = len(first_words) * len(last_words)
            if pairs:
                eligible.append((pairs, first_words, last_words))
                total += pairs
        if not total:
            raise ValueError("No additive component-profile candidates for: " + old)
        selected = None
        for attempt, ordinal in enumerate(
                rng.sample(range(total), min(total, maximum_pair_checks)), 1):
            for size, first_words, last_words in eligible:
                if ordinal < size:
                    first, last = divmod(ordinal, len(last_words))
                    stem = first_words[first] + " " + last_words[last]
                    break
                ordinal -= size
            else:
                raise ValueError("Pair index exceeds the finite candidate inventory.")
            new = stem + suffixes[kind]
            if stem in used or token_profile(new, encode) != expected:
                continue
            selected = new
            used.add(stem)
            mapping[old] = new
            records[old] = {"pairs_checked": attempt, "eligible_component_pairs": total}
            break
        if selected is None:
            raise ValueError("No exact complete-name match within the pair-check bound: " + old)
    return mapping, records
