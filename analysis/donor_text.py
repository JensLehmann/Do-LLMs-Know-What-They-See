"""Conservative prose filters with a pinned, JSON-only English POS tagger.

These filters select a restricted prose distribution. They do not certify
sentence completeness; source-context inspection is still required.
"""

from importlib.metadata import version
from pathlib import Path
import re

from exposurelab.io import file_digest, read_json

TEXT_FILTER = "unquoted_finite_clause_guard_v1"
FINITE_TAGS = frozenset({"VBD", "VBP", "VBZ", "MD"})
QUOTATION_MARK = re.compile(r'["“”„«»]')
AMBIGUOUS_ENDING = re.compile(r"\b[A-Z][A-Za-z]{0,3}\s*\.$")


def source_exclusion(text):
    # Exclude whole paragraphs so that removing attribution or a quotation
    # boundary cannot turn quoted speech into an independent assertion.
    if QUOTATION_MARK.search(text):
        return "quoted_source_document"
    return None


def sentence_exclusion(text, tag):
    if AMBIGUOUS_ENDING.search(text):
        return "ambiguous_capitalized_abbreviation_ending"
    if not any(pos in FINITE_TAGS for _, pos in tag(text)):
        return "no_finite_verb_tag"
    return None


def load_tagger(root, expected_manifest_sha256):
    """Load only the explicitly pinned JSON files; never download resources."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if file_digest(manifest_path) != expected_manifest_sha256:
        raise ValueError("Tagger resource manifest changed.")
    manifest = read_json(manifest_path)
    directory = "taggers/averaged_perceptron_tagger_eng"
    expected = {
        f"{directory}/averaged_perceptron_tagger_eng.{part}.json"
        for part in ("weights", "classes", "tagdict")
    }
    if (manifest["status"] != "pinned_json_tagger_resource"
            or set(manifest["files_sha256"]) != expected):
        raise ValueError("Expected the pinned English JSON tagger resource.")
    for relative, sha256 in manifest["files_sha256"].items():
        if file_digest(root / relative) != sha256:
            raise ValueError(f"Tagger resource changed: {relative}")
    if version("nltk") != manifest["nltk_version"]:
        raise ValueError("NLTK differs from the resource manifest.")
    import nltk
    from nltk.tag import PerceptronTagger
    from nltk.tokenize import TreebankWordTokenizer

    original_paths = list(nltk.data.path)
    try:
        nltk.data.path[:] = [str(root.resolve())]
        tagger = PerceptronTagger(lang="eng")
    finally:
        nltk.data.path[:] = original_paths
    tokenizer = TreebankWordTokenizer()
    return lambda text: tagger.tag(tokenizer.tokenize(text))
