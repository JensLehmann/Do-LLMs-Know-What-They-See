"""Create a separate source tree for a recorded training-text variant."""

import argparse
import ast
from pathlib import Path
import re
import shutil

from .io import atomic_json, digest, file_digest, read_json
from .qa_rendering import (
    PAIR_QA_MESSAGES, QA_TEMPLATES, mixed_chat_relations,
)
from .relations import RELATIONS


KINDS = ("mixed_qa", "native_chat", "balanced_chat")


def validate_templates(record, relations=RELATIONS, qa_templates=QA_TEMPLATES):
    """Validate frozen strings; the caller separately verifies the tokenizer."""
    if record.get("schema") != 1:
        raise ValueError("Expected chat-template schema 1.")
    if not isinstance(record.get("model"), str) or not record["model"]:
        raise ValueError("The tokenizer model identity is required.")
    if not re.fullmatch(r"[0-9a-f]{40}", record.get("revision", "")):
        raise ValueError("Pin the tokenizer to an immutable revision.")
    if not re.fullmatch(r"[0-9a-f]{64}", record.get("chat_template_sha256", "")):
        raise ValueError("Record the raw UTF-8 chat-template SHA-256.")
    qa = record.get("qa_templates", {})
    mixed_chat_relations(relations, qa, qa_templates)
    pairs = record.get("pair_templates", [])
    if len(pairs) != 2 or len(set(pairs)) != 2:
        raise ValueError("Exactly two distinct neutral chat templates are required.")
    contents = []
    for key, originals in qa_templates.items():
        for original, serialized in zip(originals, qa[key], strict=True):
            question, answer = (line.split(": ", 1)[1] for line in original.split("\n"))
            contents.append((serialized, question, answer))
    contents.extend((serialized, question, answer) for serialized, (question, answer)
                    in zip(pairs, PAIR_QA_MESSAGES, strict=True))
    for serialized, question, answer in contents:
        if (not isinstance(serialized, str) or question not in serialized
                or answer not in serialized or serialized.count("{s}") != 1
                or serialized.count("{o}") != 1):
            raise ValueError("Serialized templates must preserve the fixed QA contents.")
        serialized.format(s="Subject Nameline", o="Object Namevale")


def materialize(output, kind, templates=None, catalogue="original8"):
    """Copy only package sources/configuration, then explicitly register a variant.

    The returned tree has a new source identity. It is not a reconstruction of
    every byte of an older experiment and does not authorize training.
    """
    root = Path(__file__).resolve().parent.parent
    output = Path(output).resolve()
    if kind not in KINDS:
        raise ValueError("Unknown training-text variant.")
    if (root / "source-variant.json").exists():
        raise ValueError("Create each variant from the unmodified base tree.")
    if catalogue not in ("original8", "expanded16"):
        raise ValueError("Unknown relation catalogue.")
    registered_relations, qa_templates = RELATIONS, QA_TEMPLATES
    if catalogue == "expanded16":
        from .relation_expansion import EXTRA_QA_TEMPLATES, extend_catalogue
        registered_relations = extend_catalogue(RELATIONS)
        qa_templates = {**QA_TEMPLATES, **EXTRA_QA_TEMPLATES}
    if kind == "mixed_qa":
        if templates is not None:
            raise ValueError("Plain QA does not use chat templates.")
    else:
        validate_templates(templates or {}, registered_relations, qa_templates)
    protected = [root / name for name in ("exposurelab", "analysis", "natural", "configs", "tests")]
    if output == root or any(output == p or p in output.parents for p in protected):
        raise ValueError("The output must not overwrite a source directory.")
    if output.exists():
        raise FileExistsError("Use a new output directory; existing variants are immutable.")

    files = []
    for package in ("exposurelab", "analysis", "natural"):
        files.extend(sorted((root / package).glob("*.py")))
        files.extend(sorted((root / package).glob("*.md")))
    files.extend(sorted((root / "configs").glob("*.json")))
    files.extend(sorted((root / "docs").rglob("*.md")))
    files.extend(sorted(root.glob("requirements*.txt")))
    files.extend(root / name for name in ("pyproject.toml", "README.md") if (root / name).is_file())
    base_files = {str(path.relative_to(root)): file_digest(path) for path in files}
    relations = (root / "exposurelab/relations.py").read_text()
    design = (root / "exposurelab/design.py").read_text()
    additions = {}
    if catalogue == "expanded16":
        relations += """
# Explicit catalogue extension in this separately materialized source.
from .relation_expansion import extend_catalogue as _extend_catalogue, EXTRA_TYPE_SUFFIX
RELATIONS = _extend_catalogue(RELATIONS)
BY_KEY = {relation.key: relation for relation in RELATIONS}
TYPE_SUFFIX = {**TYPE_SUFFIX, **EXTRA_TYPE_SUFFIX}
"""
        additions["exposurelab/qa_rendering.py"] = (root / "exposurelab/qa_rendering.py").read_text() + """
# Match the explicitly selected sixteen-relation catalogue.
from .relation_expansion import EXTRA_QA_TEMPLATES
QA_TEMPLATES = {**QA_TEMPLATES, **EXTRA_QA_TEMPLATES}
"""
    if kind == "mixed_qa":
        relations += """
# Explicit training-text opt-in in this separately materialized source.
from .qa_rendering import mixed_relations as _mixed_relations
RELATIONS = _mixed_relations(RELATIONS)
BY_KEY = {relation.key: relation for relation in RELATIONS}
"""
    else:
        additions["exposurelab/chat_qa_templates.py"] = (
            '"""Previously serialized native-chat QA templates."""\n\nCHAT_QA_TEMPLATES = '
            + repr({key: tuple(value) for key, value in templates["qa_templates"].items()}) + "\n"
        )
        relations += """
# Explicit training-text opt-in in this separately materialized source.
from .qa_rendering import mixed_chat_relations as _mixed_chat_relations
from .chat_qa_templates import CHAT_QA_TEMPLATES
RELATIONS = _mixed_chat_relations(RELATIONS, CHAT_QA_TEMPLATES)
BY_KEY = {relation.key: relation for relation in RELATIONS}
"""
        if kind == "balanced_chat":
            additions["exposurelab/chat_pair_templates.py"] = (
                '"""Previously serialized native-chat neutral-pair templates."""\n\n'
                + "CHAT_PAIR_TEMPLATES = " + repr(tuple(templates["pair_templates"])) + "\n"
            )
            relations += """
from .chat_pair_templates import CHAT_PAIR_TEMPLATES
PAIR_FILLERS = (*PAIR_FILLERS[:2], *CHAT_PAIR_TEMPLATES)
"""
            design += """
# Preserve the default generator, then apply the validated C16 neutral rewrite.
from .qa_rendering import balance_pair_chat_format as _balance_pair_chat_format
_original_unit_passages = unit_passages
def unit_passages(design, unit, run, band):
    return _balance_pair_chat_format(design, unit, run, band,
        _original_unit_passages(design, unit, run, band), PAIR_FILLERS)
"""
    additions["exposurelab/relations.py"] = relations
    additions["exposurelab/design.py"] = design
    for text in additions.values():
        ast.parse(text)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "source-variant.json", {
        "status": "incomplete", "kind": kind, "base_files": base_files,
    })
    for path in files:
        target = output / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    for name, text in additions.items():
        (output / name).write_text(text)
    copied_files = {name: file_digest(output / name) for name in sorted(set(base_files) | set(additions))}
    record = {
        "schema": 1, "status": "materialized_not_trained", "kind": kind,
        "catalogue": catalogue, "relation_keys": [r.key for r in registered_relations],
        "base_files": base_files, "base_files_sha256": digest(base_files),
        "files": copied_files, "files_sha256": digest(copied_files),
        "templates": templates,
        "limitations": [
            "A new source identity; historical runs retain their original source identities.",
            "Tokenizer/string/token-prefix equivalence must be checked before training.",
            "Render and audit the complete design, then independently audit packed streams.",
            "Balanced chat supports only C16 and F0/4/16; no other dose schedule is validated.",
        ],
    }
    atomic_json(output / "source-variant.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalogue", choices=("original8", "expanded16"), default="original8")
    args = parser.parse_args()
    record = materialize(args.output, args.kind, read_json(args.templates) if args.templates else None,
                         catalogue=args.catalogue)
    print(f"Materialized {args.kind}; file-set SHA-256 {record['files_sha256']}")


if __name__ == "__main__":
    main()
