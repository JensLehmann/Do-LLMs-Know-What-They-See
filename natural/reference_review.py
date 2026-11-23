"""Prepare inspectable reference evidence; never turn link matches into truth."""

import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import re
import unicodedata
import urllib.parse

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl

# Candidate evidence fields, not acceptance rules. Broad location fields are
# deliberately omitted: a location is not necessarily a headquarters.
FIELDS = {
    "birthplace": {"birth_place", "birthplace"},
    "education": {"education", "alma_mater"},
    "award": {"awards", "award", "honours", "honors"},
    "founder": {"founder", "founders", "founded_by"},
    "headquarters": {"headquarters", "headquarter", "hq_location", "hq_location_city"},
    "author": {"author", "authors", "writer", "writers"},
    "director": {"director", "directors"},
    "publisher": {"publisher", "publishers"},
}
NOT_ARTICLE = {"file", "image", "category", "template", "help", "wikipedia",
               "portal", "special", "media", "user", "talk"}


def field_key(value):
    return re.sub(r"\s+", "_", str(value).strip().replace("_", " ").casefold())


def title_key(value):
    # Wikipedia titles are not generally case-insensitive.
    return " ".join(unicodedata.normalize("NFC", str(value)).replace("_", " ").strip().split())


def iri_title(iri):
    prefix = "http://dbpedia.org/resource/"
    if not iri.startswith(prefix):
        raise ValueError("Unexpected DBpedia resource IRI.")
    return title_key(urllib.parse.unquote(iri[len(prefix):], errors="strict"))


def evidence_fields(wikitext, relation):
    import mwparserfromhell
    code = mwparserfromhell.parse(wikitext)
    boxes, fields = [], []
    for template in code.filter_templates(recursive=False):
        name = title_key(template.name)
        if not name.casefold().startswith("infobox"):
            continue
        boxes.append(name)
        for parameter in template.params:
            name = field_key(parameter.name)
            if name not in FIELDS[relation]:
                continue
            parsed = mwparserfromhell.parse(str(parameter.value))
            for node in list(parsed.filter_comments(recursive=True)):
                parsed.remove(node, recursive=True)
            for tag in list(parsed.filter_tags(recursive=True)):
                if str(tag.tag).strip().casefold() in {"ref", "references", "nowiki"}:
                    try:
                        parsed.remove(tag, recursive=True)
                    except ValueError:
                        # A nested excluded tag may already have been removed
                        # together with its excluded parent.
                        pass
            targets = set()
            for link in parsed.filter_wikilinks(recursive=True):
                raw = str(link.title).strip().lstrip(":")
                target = title_key(raw.split("#", 1)[0])
                if target and target.split(":", 1)[0].casefold() not in NOT_ARTICLE:
                    targets.add(target)
            fields.append({"infobox": title_key(template.name), "field": name,
                           "raw_wikitext": str(parameter.value).strip(),
                           "visible_text": parsed.strip_code(normalize=True, collapse=True).strip(),
                           "linked_article_titles": sorted(targets)})
    # Lead text is orientation for a reviewer, not an extracted relation label.
    lead = mwparserfromhell.parse(wikitext.split("\n==", 1)[0])
    for template in list(lead.filter_templates(recursive=False)):
        lead.remove(template)
    for tag in list(lead.filter_tags(recursive=True)):
        if str(tag.tag).strip().casefold() in {"ref", "references", "nowiki"}:
            try:
                lead.remove(tag, recursive=True)
            except ValueError:
                pass
    return {"infoboxes": boxes, "candidate_fields": fields,
            "lead_excerpt": lead.strip_code(normalize=True, collapse=True).strip()[:1800]}


def link_matches(fields, object_iris, entities):
    aliases = {
        iri: {iri_title(alias) for alias in [iri, *entities[iri]["alias_iris"]]}
        for iri in object_iris}
    return [
        {**field, "source_object_link_matches": [
            {"object_iri": iri, "matching_link_titles": sorted(titles & set(field["linked_article_titles"]))}
            for iri, titles in sorted(aliases.items())
            if titles & set(field["linked_article_titles"])]}
        for field in fields]


def build_row(candidate, entities):
    reference = candidate["reference"]
    row = {
        "candidate_id": candidate["candidate_id"], "relation": candidate["relation"],
        "subject_iri": candidate["canonical_subject_iri"],
        "target_iri": candidate["canonical_object_iri"],
        "source_objects": candidate["canonical_source_objects"],
        "source_assertions": candidate["source_assertions"],
        "reference_status": reference["status"],
        "reference_revid": reference.get("revid"),
        "reference_timestamp": reference.get("timestamp"),
        "reference_content_sha256": reference.get("content_sha256"),
        "review": {"target_valid_at_reference_time": None, "all_valid_answers": None,
                   "question_relation_and_scope": None, "notes": None},
    }
    if reference["status"] != "retrieved_historical_wikitext":
        return {**row, "status": "unavailable_reference_requires_review"}
    if reference["redirect"]:
        return {**row, "status": "historical_redirect_requires_review"}
    evidence = evidence_fields(reference["content"], candidate["relation"])
    fields = link_matches(evidence["candidate_fields"], candidate["canonical_source_objects"], entities)
    evidence["candidate_fields"] = fields
    matching = {m["object_iri"] for field in fields for m in field["source_object_link_matches"]}
    return {
        **row, "evidence": evidence,
        "target_link_in_candidate_field": candidate["canonical_object_iri"] in matching,
        "source_objects_linked_in_candidate_fields": sorted(matching),
        "status": "reference_evidence_requires_semantic_review",
    }


def render_review(rows, entities):
    text = ["# Historical reference feasibility review", "",
            "These are candidate facts and source excerpts, not validated answers. "
            "Check relation meaning, the reference date, every valid answer, and ambiguous entities. "
            "An infobox link match is only an evidence pointer. No model outcomes are included.", ""]
    for row in rows:
        subject = entities[row["subject_iri"]]["english_labels"] or [iri_title(row["subject_iri"])]
        target = entities[row["target_iri"]]["english_labels"] or [iri_title(row["target_iri"])]
        text += [f"## {row['candidate_id']}", "",
                 f"Relation: **{row['relation']}**. Subject: **{subject[0]}**. "
                 f"Candidate target: **{target[0]}**.", "",
                 f"Status: `{row['status']}`.", ""]
        if row["reference_revid"]:
            text += [f"[Wikipedia revision {row['reference_revid']}]"
                     f"(https://en.wikipedia.org/w/index.php?oldid={row['reference_revid']}) "
                     f"({row['reference_timestamp']}).", ""]
        evidence = row.get("evidence", {})
        if evidence:
            text += [f"Infoboxes: {', '.join(evidence['infoboxes']) or '(none)'}.", ""]
            for field in evidence["candidate_fields"]:
                # Keep excerpts literal; do not let source Markdown change the
                # review document's structure.
                text += [f"Field `{field['field']}` in `{field['infobox']}`:", "",
                         "Source markup (templates are not expanded by this parser):", "",
                         "    " + field["raw_wikitext"].replace("\n", "\n    "), "",
                         "Linked article titles: "
                         + (", ".join(field["linked_article_titles"]) or "(none)") + ".", ""]
            text += ["Lead excerpt:", "",
                     "    " + evidence["lead_excerpt"].replace("\n", "\n    "), ""]
        text += ["Review: target valid / invalid / unresolved: ______",
                 "All valid answers and question scope: ______", "Notes: ______", ""]
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh review directory.")
    if version("mwparserfromhell") != "0.7.2":
        raise SystemExit("Use the pinned markup parser version.")
    finished, metadata = (read_json(args.references / "complete.json"),
                          read_json(args.metadata / "manifest.json"))
    if (finished["metadata_manifest_sha256"] != file_digest(args.metadata / "manifest.json")
            or finished["references_sha256"] != file_digest(args.references / "references.jsonl")
            or metadata["entities_sha256"] != file_digest(args.metadata / "entities.jsonl")):
        raise ValueError("Historical reference or entity metadata changed.")
    entities = {row["iri"]: row for row in read_jsonl(args.metadata / "entities.jsonl")}
    rows = [build_row(row, entities) for row in read_jsonl(args.references / "references.jsonl")]
    write_jsonl(args.output / "review.jsonl", rows)
    (args.output / "review.md").write_text(render_review(rows, entities))
    counts = Counter(row["status"] for row in rows)
    atomic_json(args.output / "manifest.json", {
        "status": "reference_review_prepared_no_facts_accepted",
        "reference_completion_sha256": file_digest(args.references / "complete.json"),
        "metadata_manifest_sha256": file_digest(args.metadata / "manifest.json"),
        "processor_sha256": file_digest(Path(__file__)),
        "parser": {"package": "mwparserfromhell", "version": version("mwparserfromhell")},
        "field_candidates": {key: sorted(value) for key, value in FIELDS.items()},
        "candidates": len(rows), "statuses": dict(counts),
        "target_link_in_candidate_field": sum(r.get("target_link_in_candidate_field", False) for r in rows),
        "review_jsonl_sha256": file_digest(args.output / "review.jsonl"),
        "review_markdown_sha256": file_digest(args.output / "review.md"),
        "limitations": [
            "Field and link matches do not establish relation truth, temporal validity or complete answers.",
            "Missing fields or links do not establish falsehood.",
            "Infobox coverage and parameter naming vary by topic and template.",
            "This is a reference audit, separate from the required blinded corpus-extraction audit.",
        ],
    })
    print(f"Prepared {len(rows)} historical-reference review records; no facts automatically accepted.")


if __name__ == "__main__":
    main()
