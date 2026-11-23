"""Render a frozen, blinded audit CSV as a standalone local review page."""

import argparse
import csv
import json
from pathlib import Path

from exposurelab.io import file_digest, read_json
from natural.annotation_ingest import ANNOTATION_FIELDS, EVIDENCE, IDENTITY

CSV_JS = r"""
function csvEncode(rows) {
  return rows.map(row => row.map(value => '"' + String(value).replaceAll('"', '""') + '"')
    .join(",")).join("\r\n") + "\r\n";
}
function csvParse(text) {
  text = text.replace(/^\uFEFF/, "");
  const rows = []; let row = [], field = "", quoted = false, closed = false;
  function endField() { row.push(field); field = ""; closed = false; }
  function endRow() { endField(); rows.push(row); row = []; }
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') { quoted = false; closed = true; }
      else field += c;
    } else if (c === "," || c === "\n" || c === "\r") {
      if (c === ",") endField();
      else { endRow(); if (c === "\r" && text[i + 1] === "\n") i++; }
    } else if (c === '"' && !field && !closed) quoted = true;
    else {
      if (closed || c === '"') throw Error("Malformed CSV quoting.");
      field += c;
    }
  }
  if (quoted) throw Error("Unclosed CSV quote.");
  if (field || row.length || closed) endRow();
  return rows;
}
function validateImport(table, originals, fields, editable, identities, evidence) {
  if (!table.length || JSON.stringify(table[0]) !== JSON.stringify(fields))
    throw Error("CSV columns differ from this packet.");
  const originalById = new Map(originals.map(row => [row.audit_id, row]));
  const seen = new Set(), updates = [];
  for (const values of table.slice(1)) {
    if (values.length !== fields.length) throw Error("A CSV row has the wrong number of columns.");
    const row = Object.fromEntries(fields.map((key, i) => [key, values[i]]));
    const original = originalById.get(row.audit_id);
    if (!original || seen.has(row.audit_id)) throw Error("Unknown or duplicate audit ID.");
    seen.add(row.audit_id);
    if (fields.some(key => !editable.includes(key) && row[key] !== original[key]))
      throw Error("Supplied evidence or identity text was changed.");
    if ((row.identity_match && !identities.includes(row.identity_match)) ||
        (row.evidence && !evidence.includes(row.evidence)))
      throw Error("An annotation label is invalid.");
    updates.push(row);
  }
  return updates;
}
"""

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; img-src 'none'; base-uri 'none'; form-action 'none'">
<title>Corpus-evidence review</title>
<style>
body{font:17px/1.55 system-ui,sans-serif;background:#f6f7f9;color:#182232;margin:0}
main{max-width:920px;margin:30px auto;padding:24px;background:white;border:1px solid #dce1e8;border-radius:12px}
h1{font-size:26px;margin:0 0 12px}button,select,input,textarea{font:inherit}
button{cursor:pointer;padding:8px 15px;background:#f1f4f8;border:1px solid #aeb9ca;border-radius:5px}
button.primary{background:#174887;color:white;border-color:#174887}button:disabled{opacity:.4;cursor:default}
label{display:block;margin:16px 0 5px;font-weight:600}select,input,textarea{box-sizing:border-box;padding:8px;width:100%;border:1px solid #aeb9ca;border-radius:4px}
textarea{min-height:90px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}
.toolbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:18px 0}
.toolbar input{width:85px}.muted{color:#526074;font-size:14px}#passage{background:#f4f6f9;padding:18px;border-left:3px solid #174887}
#message{min-height:24px;color:#724600}#identityText{overflow-wrap:anywhere}
details{margin:16px 0}summary{cursor:pointer;font-weight:600}
@media(max-width:650px){main{margin:0;padding:16px;border-radius:0}}
</style></head><body><main>
<h1>Corpus-evidence review</h1>
<p>Judge what the supplied passage asserts about the two intended entities.
World truth is checked separately. Use only the supplied text and mark uncertainty when context or identity is unclear.</p>
<details><summary>Annotation guide</summary><pre id="guide"></pre></details>
<div class="toolbar">
<button id="previous">Previous</button><button id="next">Next</button>
<label for="jump">Item</label><input id="jump" type="number" min="1"><button id="go">Go</button>
<span id="progress" role="status"></span>
</div>
<h2 id="itemTitle"></h2><p id="assertion"></p><p id="identityText" class="muted"></p>
<pre id="passage"></pre>
<label for="identity">Do these mentions identify the intended entities?</label>
<select id="identity"><option value="">Choose a label</option><option value="yes">Yes</option><option value="no">No</option><option value="uncertain">Uncertain</option></select>
<label for="evidence">What evidence does the passage provide?</label>
<select id="evidence"><option value="">Choose a label</option><option value="affirmative">Explicit affirmative assertion</option><option value="negated">Negated assertion</option><option value="quoted">Quoted or attributed support only</option><option value="question">Question only</option><option value="other_relation">A different relation</option><option value="no_evidence">No evidence</option><option value="uncertain">Uncertain</option></select>
<label for="notes">Notes / rationale</label><textarea id="notes"></textarea>
<label for="reviewer">Reviewer identifier</label><input id="reviewer" autocomplete="off">
<div class="toolbar"><button id="nextIncomplete">Next incomplete item</button>
<button id="exportCsv" class="primary">Export annotations CSV</button>
<button id="importButton">Import saved CSV</button><input id="importCsv" type="file" accept=".csv,text/csv" hidden></div>
<p id="message" role="status"></p>
<p class="muted">Progress is saved in this browser when local storage is available. Export a CSV to keep a portable copy.
The original packet remains the reference for its evidence and item identities.</p>
</main>
<script id="packet" type="application/json">__DATA__</script>
<script>
"use strict";
__CSV_JS__
const packet = JSON.parse(document.getElementById("packet").textContent);
const original = packet.rows, fields = packet.fields, editable = packet.editable;
let rows = original.map(row => ({...row})), position = 0, lastReviewer = "";
const storageKey = "exposurelab-audit:" + packet.csv_sha256;
const el = id => document.getElementById(id);
const complete = row => !!(row.identity_match && row.evidence && row.reviewer.trim());
function message(text) { el("message").textContent = text; }
function merge(table) {
  const incoming = validateImport(table, original, fields, editable, packet.identities, packet.evidence);
  const byId = new Map(incoming.map(row => [row.audit_id, row]));
  rows = rows.map(row => byId.get(row.audit_id) || row);
}
try {
  const saved = localStorage.getItem(storageKey);
  if (saved) merge(JSON.parse(saved));
} catch (error) { message("Saved browser progress could not be loaded. You can import an exported CSV."); }
function table() { return [fields, ...rows.map(row => fields.map(key => row[key]))]; }
function persist() {
  try { localStorage.setItem(storageKey, JSON.stringify(table())); }
  catch (error) { message("Browser storage is unavailable. Export your progress before closing."); }
}
function status() {
  el("progress").textContent = rows.filter(complete).length + " / " + rows.length + " complete";
}
function save() {
  const row = rows[position];
  row.identity_match = el("identity").value; row.evidence = el("evidence").value;
  row.notes = el("notes").value; row.reviewer = el("reviewer").value.trim();
  lastReviewer = row.reviewer;
  persist(); status();
}
function show() {
  const row = rows[position];
  el("itemTitle").textContent = row.audit_id + " · " + row.relation;
  el("assertion").textContent = row.subject + " — " + row.object;
  el("identityText").textContent = row.subject_identity + "\n" + row.object_identity;
  el("passage").textContent = row.passage;
  el("identity").value = row.identity_match; el("evidence").value = row.evidence;
  el("notes").value = row.notes; el("reviewer").value = row.reviewer || lastReviewer;
  el("jump").value = position + 1; el("jump").max = rows.length;
  el("previous").disabled = position === 0; el("next").disabled = position === rows.length - 1;
  status();
}
function go(index) {
  if (!Number.isInteger(index) || index < 0 || index >= rows.length) return;
  save(); position = index; show();
}
el("guide").textContent = packet.guide;
el("previous").onclick = () => go(position - 1);
el("next").onclick = () => go(position + 1);
el("go").onclick = () => go(Number(el("jump").value) - 1);
for (const id of ["identity", "evidence", "notes", "reviewer"]) el(id).oninput = save;
el("nextIncomplete").onclick = () => {
  save();
  for (let delta = 1; delta <= rows.length; delta++) {
    const index = (position + delta) % rows.length;
    if (!complete(rows[index])) { position = index; show(); return; }
  }
  message("Every item has labels and a reviewer. Export the CSV to preserve this copy.");
};
el("exportCsv").onclick = () => {
  save();
  const blob = new Blob(["\uFEFF" + csvEncode(table())], {type:"text/csv;charset=utf-8"});
  const url = URL.createObjectURL(blob), link = document.createElement("a");
  link.href = url; link.download = packet.output_filename;
  link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
};
el("importButton").onclick = () => el("importCsv").click();
el("importCsv").onchange = async event => {
  const file = event.target.files[0]; if (!file) return;
  try { const parsed = csvParse(await file.text()); save(); merge(parsed); persist(); show();
    message("Imported saved annotations. Supplied evidence and identity text match this packet."); }
  catch (error) { message("Import rejected: " + error.message); }
  event.target.value = "";
};
show();
</script></body></html>
"""


def render(rows, fields, csv_sha256, guide, secondary=False):
    if not rows:
        raise ValueError("Cannot render an empty packet.")
    data = {
        "rows": rows, "fields": fields, "csv_sha256": csv_sha256, "guide": guide,
        "editable": ANNOTATION_FIELDS, "identities": sorted(IDENTITY), "evidence": sorted(EVIDENCE),
        "output_filename": "second-reviewer-reviewed.csv" if secondary else "annotations-reviewed.csv",
    }
    encoded = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e")
    # Substitute the data last, so corpus text cannot replace template markers.
    return HTML.replace("__CSV_JS__", CSV_JS).replace("__DATA__", encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--secondary", action="store_true")
    args = parser.parse_args()
    manifest = read_json(args.packet / "manifest.json")
    if manifest["status"] != "blinded_packet_ready_human_annotation_pending":
        raise ValueError("Expected a frozen blinded audit packet.")
    filename = "second-reviewer.csv" if args.secondary else "annotations.csv"
    key = "second_reviewer_blank_sha256" if args.secondary else "annotations_blank_sha256"
    source = args.packet / filename
    if file_digest(source) != manifest[key]:
        raise ValueError("The original blank CSV changed; preserve and use the frozen packet.")
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows, fields = list(reader), reader.fieldnames
    if len(rows) != manifest["second_reviewer_items" if args.secondary else "items"]:
        raise ValueError("Packet row count changed.")
    html = render(rows, fields, manifest[key], (args.packet / "README.md").read_text(),
                  args.secondary)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(html)
    print(f"Prepared local review page for {len(rows)} items: {args.output}")


if __name__ == "__main__":
    main()
