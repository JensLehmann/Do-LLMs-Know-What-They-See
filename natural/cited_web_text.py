"""Extract traceable text from saved citation bytes; make no requests or truth judgments."""
from html.parser import HTMLParser
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import tempfile

from exposurelab.io import atomic_json, file_digest, read_json


class ReferenceHTML(HTMLParser):
    BLOCKS = {"address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt",
              "figcaption", "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6",
              "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section", "table",
              "td", "th", "tr", "ul"}
    OMIT = {"script", "style", "svg", "canvas", "template"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.title_parts, self.hidden = [], [], {}
        self.in_title = False

    def handle_starttag(self, tag, attributes):
        if tag in self.OMIT:
            self.hidden[tag] = self.hidden.get(tag, 0) + 1
        if self.hidden:
            return
        if tag == "title":
            self.in_title = True
        if tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attributes):
        self.handle_starttag(tag, attributes)
        self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in self.hidden:
            self.hidden[tag] -= 1
            if self.hidden[tag] == 0:
                del self.hidden[tag]
        if self.hidden:
            return
        if tag == "title":
            self.in_title = False
            self.parts.append("\n")
        if tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.hidden:
            return
        self.parts.append(data)
        if self.in_title:
            self.title_parts.append(data)

    def result(self):
        lines = [re.sub(r"\s+", " ", line).strip() for line in "".join(self.parts).splitlines()]
        return "\n".join(line for line in lines if line), re.sub(r"\s+", " ", "".join(self.title_parts)).strip()


def decode_text(body, content_type):
    if body.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    elif body.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    else:
        header = re.search(r"charset\s*=\s*[\"']?([A-Za-z0-9._-]+)", content_type, re.I)
        meta = re.search(rb"<meta\b[^>]*charset\s*=\s*[\"']?\s*([A-Za-z0-9._-]+)",
                         body[:4096], re.I)
        encoding = header.group(1) if header else meta.group(1).decode("ascii") if meta else "utf-8"
    # HTML treats these legacy labels as Windows-1252, not ISO control characters.
    if encoding.lower() in {"iso-8859-1", "latin1", "latin-1", "us-ascii"}:
        encoding = "windows-1252"
    return body.decode(encoding, errors="strict"), encoding


def extract(body, content_type, *, pdf_executable=None):
    """Preserve full extracted text; no outcome-dependent excerpt selection."""
    media_type = content_type.partition(";")[0].strip().lower()
    title, tool, encoding, diagnostics = None, "python-html-parser", None, None
    if body.startswith(b"%PDF-"):
        if pdf_executable is None:
            raise ValueError("PDF extraction requires an explicitly identified local executable.")
        with tempfile.TemporaryDirectory(prefix="cited-reference-pdf-") as folder:
            path = Path(folder) / "source.pdf"
            path.write_bytes(body)
            result = subprocess.run(
                [str(pdf_executable), "-layout", "-enc", "UTF-8", str(path), "-"],
                text=True, capture_output=True, timeout=30)
        if result.returncode != 0:
            raise ValueError("PDF text extraction failed: " + result.stderr[-500:])
        text, tool, encoding, diagnostics = result.stdout, "pdftotext-layout", "utf-8", result.stderr
    elif media_type in {"application/json", "text/json"}:
        text = json.dumps(json.loads(body), ensure_ascii=False, indent=2)
        tool, encoding = "json-literal-data", "json-autodetected"
    elif media_type in {"text/html", "application/xhtml+xml", "text/plain", ""}:
        decoded, encoding = decode_text(body, content_type)
        if media_type == "text/plain":
            text, tool = decoded, "literal-plain-text"
        else:
            parser = ReferenceHTML()
            parser.feed(decoded)
            parser.close()
            text, title = parser.result()
    else:
        raise ValueError("Unsupported source media type: " + media_type)
    if len(text) > 2_000_000:
        raise ValueError("Extracted text exceeds the inspection bound; no truncated text is accepted.")
    possible_access_page = bool(re.search(
        r"^(just a moment|access denied|attention required|checking your browser|"
        r"verify (?:that )?you are human|robot or human)", title or "", re.I))
    return {
        "text": text, "title": title, "method": tool, "encoding": encoding,
        "characters": len(text), "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "extractor_diagnostics": diagnostics,
        "possible_access_page": possible_access_page,
        "limitations": [
            "HTML text extraction is not browser rendering; scripts, styles, SVG, canvas and templates are omitted.",
            "Navigation, repeated text and other boilerplate may remain; empty text is not evidence of fact absence.",
            "Dates, identities, relation scope and alternative answers require semantic review against the raw source.",
        ],
    }


def assemble(captures, output, pdf_executable):
    """Verify every saved byte binding and retain unavailable attempts in the inventory."""
    output = Path(output)
    output.mkdir(exist_ok=False)
    (output / "texts").mkdir()
    rows = []
    for capture in map(Path, captures):
        for request_path in sorted(capture.glob("responses/*/request.json")):
            request = read_json(request_path)
            folder = request_path.parent
            identity = hashlib.sha256((str(capture) + "/" + folder.name).encode()).hexdigest()
            row = {
                "source_id": identity, "url": request["url"], "memberships": request["memberships"],
                "request_file": str(request_path), "request_sha256": file_digest(request_path),
                "capture": str(capture), "attempt": folder.name,
            }
            response_path = folder / "response.json"
            if not response_path.exists():
                row["status"] = "attempt_recorded_response_unavailable"
            else:
                response, body_path = read_json(response_path), folder / "body"
                if response["url"] != request["url"]:
                    raise ValueError("The captured response is bound to another requested URL.")
                if file_digest(body_path) != response["body_sha256"] or body_path.stat().st_size != response["body_bytes"]:
                    raise ValueError("Captured source bytes changed.")
                row.update(response_file=str(response_path), response_sha256=file_digest(response_path),
                           body_file=str(body_path), body_sha256=response["body_sha256"],
                           http_status=response.get("http_status"), retrieved_at=response["received_at"])
                if response.get("http_status") != 200 or response["status"] != "response_captured" or not response["body_complete"]:
                    row["status"] = "no_complete_successful_reference_response"
                else:
                    content_type = next((v for k, v in response["response_headers"] if k.lower() == "content-type"), "")
                    try:
                        parsed = extract(body_path.read_bytes(), content_type, pdf_executable=pdf_executable)
                    except (ValueError, UnicodeError, LookupError, subprocess.TimeoutExpired) as error:
                        diagnostic = {"type": type(error).__name__, "message": str(error)}
                        if isinstance(error, UnicodeDecodeError):
                            diagnostic.update(encoding=error.encoding, start=error.start,
                                              end=error.end, reason=error.reason)
                        row.update(status="source_text_extraction_unavailable", error=diagnostic)
                    else:
                        text = parsed.pop("text")
                        path = output / "texts" / (identity + ".txt")
                        path.write_text(text, encoding="utf-8")
                        row.update(status="source_text_extracted_semantic_validation_pending",
                                   text_file=str(path), **parsed)
            rows.append(row)
    atomic_json(output / "sources.json", rows)
    atomic_json(output / "manifest.json", {
        "status": "captured_reference_text_inventory_no_facts_accepted",
        "captures": [str(path) for path in captures], "attempts": len(rows),
        "source_sha256": file_digest(Path(__file__)),
        "pdf_executable": str(pdf_executable), "pdf_executable_sha256": file_digest(Path(pdf_executable)),
        "sources_sha256": file_digest(output / "sources.json"),
        "extracted_sources": sum(row["status"] == "source_text_extracted_semantic_validation_pending" for row in rows),
        "facts_accepted": 0, "complete_answer_sets": 0,
    })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pdf-executable", type=Path, required=True)
    args = parser.parse_args()
    records = assemble(args.capture, args.output, args.pdf_executable)
    print(json.dumps({"attempts": len(records), "output": args.output}))
