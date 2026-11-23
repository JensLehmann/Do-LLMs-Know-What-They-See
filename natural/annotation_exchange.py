"""Provider-independent export/import of the paper's passage judgments.

This module performs no network requests. A chosen inference client consumes
the exported prompts/schemas and returns one response record per request.
"""
import argparse
import json
from pathlib import Path

from exposurelab.io import digest, file_digest, read_jsonl
from natural.passage_output import VERSION, bind_output, prompt, schema


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def export_requests(items_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh request directory.")
    items = list(read_jsonl(items_path))
    if not items or len({i["audit_id"] for i in items}) != len(items):
        raise ValueError("Require distinct prepared audit items.")
    requests = [
        {"request_id": f"r{n:06d}", "item": item, "item_sha256": digest(item),
         "prompt": prompt(item), "output_schema": schema(), "wire_version": VERSION}
        for n, item in enumerate(items)
    ]
    output.mkdir(parents=True)
    path = output / "requests.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in requests))
    manifest = {"wire_version": VERSION, "requests": len(requests),
                "requests_sha256": file_digest(path), "source_items_sha256": file_digest(items_path)}
    write_json(output / "manifest.json", manifest)
    return manifest


def import_responses(request_dir, responses_path, model, output):
    request_dir, output = Path(request_dir), Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh result directory.")
    manifest = json.loads((request_dir / "manifest.json").read_text())
    request_file = request_dir / "requests.jsonl"
    if manifest["wire_version"] != VERSION or file_digest(request_file) != manifest["requests_sha256"]:
        raise ValueError("Request packet changed.")
    requests = list(read_jsonl(request_file))
    responses = list(read_jsonl(responses_path))
    if len({r["request_id"] for r in responses}) != len(responses):
        raise ValueError("Duplicate response identifiers.")
    by_id = {r["request_id"]: r for r in responses}
    if set(by_id) - {r["request_id"] for r in requests}:
        raise ValueError("A response does not belong to this packet.")
    records = []
    for request in requests:
        if (request["prompt"] != prompt(request["item"]) or request["output_schema"] != schema()
                or request["item_sha256"] != digest(request["item"])):
            raise ValueError("Request is not the prescribed blinded prompt/schema.")
        response = by_id.get(request["request_id"])
        record = {"request_id": request["request_id"], "model": model,
                  "item_sha256": request["item_sha256"], "raw_response": response,
                  "status": "missing_response"}
        if response is not None:
            if response.get("status") not in {"completed", "refused", "truncated", "failed"}:
                raise ValueError("Unknown response completion status.")
            record["status"] = response["status"]
            if response["status"] == "completed":
                try:
                    checked = bind_output(response["judgment"], request["item"],
                                          expected_item_sha256=request["item_sha256"])
                    record.update(status="valid_judgment", **checked)
                except (ValueError, KeyError, TypeError) as error:
                    record.update(status="invalid_judgment", validation_error=str(error))
        records.append(record)
    output.mkdir(parents=True)
    path = output / "judgments.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records))
    complete = {
        "model": model, "requests": len(requests),
        "valid": sum(r["status"] == "valid_judgment" for r in records),
        "request_manifest_sha256": file_digest(request_dir / "manifest.json"),
        "responses_sha256": file_digest(responses_path), "judgments_sha256": file_digest(path),
    }
    complete["status"] = "complete" if complete["valid"] == len(requests) else "incomplete"
    write_json(output / "complete.json", complete)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--items", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    ingest = sub.add_parser("import")
    ingest.add_argument("--requests", type=Path, required=True)
    ingest.add_argument("--responses", type=Path, required=True)
    ingest.add_argument("--model", required=True)
    ingest.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export_requests(args.items, args.output) if args.command == "export" else import_responses(
        args.requests, args.responses, args.model, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
