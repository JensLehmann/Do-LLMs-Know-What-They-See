"""Offline review of explicit claims, source context and independent judgments."""

import argparse
import json
from pathlib import Path

from exposurelab.io import file_digest, read_json, read_jsonl
from natural.claim_audit import LABELS, PROTOCOL

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; img-src 'none'; base-uri 'none'; form-action 'none'">
<title>Candidate claim review · v2</title>
<style>
body{font:17px/1.5 system-ui,sans-serif;color:#172536;background:#f4f6f9;margin:0}
main{max-width:1000px;margin:24px auto;padding:28px;background:white;border-radius:10px}
h1{font-size:27px}h2{font-size:21px}h3{font-size:18px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}
.claim{padding:16px;background:#eaf2fc;border-left:4px solid #275d91;font-size:21px}
.passage{padding:16px;background:#f5f6f8;border-left:4px solid #667a94}
.small{font-size:14px;color:#4f6072}.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:18px 0}
button,select,input,textarea{font:inherit;padding:8px;border:1px solid #a4b0bf;border-radius:4px}
button{cursor:pointer}select,textarea{width:100%;box-sizing:border-box}label{display:block;margin:12px 0 5px}
textarea{min-height:100px}details{margin:12px 0;padding:10px;border:1px solid #d7dfe8}
summary{cursor:pointer;font-weight:600}.columns{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:700px){.columns{display:block}main{margin:0;padding:16px}}
</style></head><body><main>
<h1>Candidate claim review · v2</h1>
<p>This pilot checks the annotation protocol. Its items are development cases,
not independent validation. A KG claim can be wrong even when both entity mentions match.</p>
<details><summary>Protocol and label definitions</summary><pre id="protocol"></pre></details>
<div class="bar"><button id="previous">Previous</button><button id="next">Next</button><span id="position"></span></div>
<h2 id="title"></h2><p id="claim" class="claim"></p><pre id="triple" class="small"></pre>
<h2>Passage being evaluated</h2><pre id="passage" class="passage"></pre>
<h2>Entity and reference context</h2>
<p>Abstract concepts are valid entities. Article sections, link labels and redirect aliases
may refer to something narrower than the whole linked page.</p>
<div id="context"></div><pre id="limits" class="small"></pre>
<h2>Your review</h2>
<p>__REVIEW_INSTRUCTIONS__</p>
<div class="columns"><div><label for="subject_identity">1a. Does the passage mention the intended subject?</label><select id="subject_identity"></select></div>
<div><label for="object_identity">1b. Does the passage mention the intended object?</label><select id="object_identity"></select></div></div>
<label for="passage_evidence">2. What does this passage assert about the exact claim shown above?</label><select id="passage_evidence"></select>
<label for="kg_status">3. Is this exact KG claim supported, contradicted, malformed, or unresolved in the supplied references?</label><select id="kg_status"></select>
<label for="notes">Explanation, evidence quote, missing context, or an “other” case</label><textarea id="notes"></textarea>
<label for="reviewer">Reviewer identifier</label><input id="reviewer" autocomplete="off">
__JUDGMENT_PANEL__
<div class="bar"><button id="export">Export review JSON</button><button id="import">Import saved review</button><input id="file" type="file" accept=".json,application/json" hidden></div>
<p id="status" role="status"></p>
<p class="small">This page makes no network requests. It saves progress under a new v2 browser key.
Export a copy before closing. The v1 packet and its saved answers are unchanged.</p>
</main><script id="data" type="application/json">__DATA__</script><script>
"use strict";
const p=JSON.parse(document.getElementById("data").textContent),el=id=>document.getElementById(id);
const key="exposurelab-claim-review-v2:"+p.packet_sha256;
let position=0, answers={};
const blank=()=>({...Object.fromEntries(Object.keys(p.labels).map(k=>[k,""])),notes:"",reviewer:"",models_revealed:false});
const current=()=>answers[p.items[position].audit_id] ||= blank();
const status=t=>el("status").textContent=t;
function check(data){
 if(data.packet_sha256!==p.packet_sha256 || !data.answers || typeof data.answers!=="object")throw Error("Different review packet.");
 const ids=new Set(p.items.map(x=>x.audit_id));
 for(const [id,row]of Object.entries(data.answers)){
  if(!ids.has(id)||Object.keys(row).sort().join()!==Object.keys(blank()).sort().join())throw Error("Unknown item or fields.");
  for(const [k,labels]of Object.entries(p.labels))if(row[k]!==""&&!labels.includes(row[k]))throw Error("Invalid label.");
  if(typeof row.notes!=="string"||typeof row.reviewer!=="string"||typeof row.models_revealed!=="boolean")throw Error("Invalid review fields.");
 }
 return data.answers;
}
const exportData=()=>({schema_version:"claim-review-v2",packet_sha256:p.packet_sha256,
 model_response_visibility:p.model_response_visibility,
 legacy_reveal_indicator:"A previously expanded panel does not establish that its contents were read.",
 answers});
function persist(){try{localStorage.setItem(key,JSON.stringify(exportData()));}catch(e){status("Storage unavailable; export your review.");}}
function save(){const row=current();for(const k of [...Object.keys(p.labels),"notes","reviewer"])row[k]=el(k).value;persist();}
function pre(parent,text){const node=document.createElement("pre");node.textContent=text;parent.append(node);}
function show(){
 const item=p.items[position],row=current();
 el("title").textContent=item.audit_id+" · "+item.relation;
 el("claim").textContent=item.claim;
 el("triple").textContent="Subject: "+item.triple.subject+"\nPredicate(s): "+item.triple.predicates.join(", ")+"\nObject: "+item.triple.object;
 el("position").textContent=(position+1)+" / "+p.items.length;
 el("previous").disabled=position===0;el("next").disabled=position===p.items.length-1;
 el("passage").textContent=item.sources.find(s=>s.source_id==="passage").text;
 el("limits").textContent=item.context_limits.join("\n");
 el("context").replaceChildren();
 for(const [title,value]of [
  ["Entity cards (candidate metadata)",item.entity_cards],
  ["KG statements to check (not corroboration)",item.candidate_statements_to_check_not_corroboration]
 ]){
  if(!value)continue;
  const d=document.createElement("details"),s=document.createElement("summary");
  s.textContent=title;d.append(s);pre(d,JSON.stringify(value,null,2));el("context").append(d);
 }
 for(const source of item.sources.filter(s=>s.source_id!=="passage")){
  const d=document.createElement("details"),s=document.createElement("summary");
  s.textContent=source.source_id+(source.timestamp?" · "+source.timestamp:"");d.append(s);
  if(source.url&&source.url.startsWith("https://en.wikipedia.org/")){
   const a=document.createElement("a");a.href=source.url;a.textContent="Open frozen Wikipedia revision";a.target="_blank";a.rel="noopener noreferrer";d.append(a);
  }
  pre(d,source.text);el("context").append(d);
 }
 for(const k of [...Object.keys(p.labels),"notes","reviewer"])el(k).value=row[k];
 __JUDGMENT_RENDER__
}
for(const [k,labels]of Object.entries(p.labels)){
 const first=document.createElement("option");first.value="";first.textContent="Choose a label";el(k).append(first);
 for(const label of labels){const o=document.createElement("option");o.value=label;o.textContent=label.replaceAll("_"," ");el(k).append(o);}
 el(k).onchange=save;
}
for(const k of ["notes","reviewer"])el(k).oninput=save;
el("protocol").textContent=p.protocol;
try{const saved=localStorage.getItem(key);if(saved)answers=check(JSON.parse(saved));}catch(e){status("Saved progress could not be loaded; import a saved export.");}
el("previous").onclick=()=>{save();position--;show();};
el("next").onclick=()=>{save();position++;show();};
__JUDGMENT_HANDLER__
el("export").onclick=()=>{
 save();const url=URL.createObjectURL(new Blob([JSON.stringify(exportData(),null,2)],{type:"application/json"}));
 const a=document.createElement("a");a.href=url;a.download="claim-review-v2.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
el("import").onclick=()=>el("file").click();
el("file").onchange=async event=>{
 const file=event.target.files[0];if(!file)return;
 try{const data=check(JSON.parse(await file.text()));answers=data;persist();show();status("Review imported.");}
 catch(e){status("Import rejected: "+e.message);}event.target.value="";
};
show();
</script></body></html>
"""


def render(items, packet_sha256, judges=None, *, include_judgments=False):
    """Omit model responses entirely by default, including embedded JSON.

    The packet identity and answer schema stay unchanged so existing browser
    annotations and exports remain usable. Legacy reveal flags are preserved,
    but opening a details element (including via browser Find) is not evidence
    that a reviewer read it.
    """
    data = {"items": items, "packet_sha256": packet_sha256,
            "protocol": PROTOCOL, "labels": LABELS,
            "model_response_visibility": "included" if include_judgments else "absent"}
    replacements = {
        "__REVIEW_INSTRUCTIONS__": "Model judgments are not included in this page. "
        "Your saved answers and earlier review metadata are preserved.",
        "__JUDGMENT_PANEL__": "",
        "__JUDGMENT_RENDER__": "",
        "__JUDGMENT_HANDLER__": "",
    }
    if include_judgments:
        data["judges"] = judges or {}
        replacements.update({
            "__REVIEW_INSTRUCTIONS__": "This inspection page includes model responses. "
            "Use a page without model responses for independent annotation.",
            "__JUDGMENT_PANEL__": '<details id="judgeDetails"><summary>Inspect model responses '
            '(panel openings are recorded)</summary><div id="judges"></div></details>',
            "__JUDGMENT_RENDER__": """
 el("judgeDetails").open=false;el("judges").replaceChildren();
 for(const [model,records]of Object.entries(p.judges)){
  const h=document.createElement("h3");h.textContent=model;el("judges").append(h);
  const result=records[item.audit_id];pre(el("judges"),JSON.stringify(result||{status:"pending"},null,2));
 }""",
            "__JUDGMENT_HANDLER__": 'el("judgeDetails").ontoggle=()=>{if(el("judgeDetails").open)'
            '{current().models_revealed=true;persist();}};',
        })
    html = HTML
    for marker, replacement in replacements.items():
        html = html.replace(marker, replacement)
    encoded = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e")
    return html.replace("__DATA__", encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--judgments", type=Path)
    parser.add_argument("--include-judgments", action="store_true",
                        help="Explicit inspection-only page; omit for human annotation.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(args.packet / "manifest.json")
    if file_digest(args.packet / "items.jsonl") != manifest["items_sha256"]:
        raise ValueError("Packet identity changed.")
    items = list(read_jsonl(args.packet / "items.jsonl"))
    judges = {}
    if args.include_judgments and not args.judgments:
        parser.error("--include-judgments requires --judgments")
    if args.include_judgments:
        for directory in sorted(args.judgments.iterdir()):
            if directory.is_dir():
                judges[directory.name] = {}
                for item in items:
                    path = directory / (item["audit_id"] + ".json")
                    if path.exists():
                        record = read_json(path)
                        judges[directory.name][item["audit_id"]] = record.get(
                            "judgment", {"status": record["status"], "error": record.get("error")})
    args.output.write_text(render(items, manifest["items_sha256"], judges,
                                  include_judgments=args.include_judgments))


if __name__ == "__main__":
    main()
