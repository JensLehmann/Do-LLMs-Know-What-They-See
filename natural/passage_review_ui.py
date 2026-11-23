"""Offline preview of passage annotation using Wikidata identity metadata only."""

from copy import deepcopy
import html
import json

from exposurelab.io import digest

VERSION = "passage-review-preview-v1"
MENTIONS = {
    "mentioned": ("Mentioned", "An expression in the passage refers to the intended entity."),
    "not_mentioned": ("Not mentioned", "No expression in the passage refers to the intended entity."),
    "uncertain": ("Uncertain", "A possible reference exists, but its identity cannot be resolved from the supplied context."),
    "other": ("Other", "None of these descriptions fits; explain why."),
}
EVIDENCE = {
    "asserted": ("Asserted", "The passage presents the claim as a fact, directly or through an equivalent paraphrase."),
    "denied": ("Denied", "The passage states that the claim is false."),
    "attributed_only": ("Attributed only", "The passage reports someone else's claim without endorsing it."),
    "question_only": ("Question only", "The passage asks whether the claim holds without answering it."),
    "different_relation": ("Different relation", "The passage asserts another relation between the two candidate entities, with no assertion, denial, attribution, question or unresolved conflict about the candidate claim."),
    "no_assertion": ("No assertion", "The passage makes none of the above statements about the candidate claim or relation between the entities."),
    "conflicting": ("Conflicting", "The passage contains incompatible assertions about the claim without resolving them."),
    "uncertain": ("Uncertain", "The passage's meaning cannot be determined from the supplied context."),
    "other": ("Other", "A relevant construction is not covered above; explain it."),
}
LABELS = {"subject_identity": MENTIONS, "object_identity": MENTIONS, "passage_evidence": EVIDENCE}


def _table(definitions):
    return "<table><thead><tr><th>Label</th><th>Meaning</th></tr></thead><tbody>" + "".join(
        "<tr><td>" + html.escape(label) + "</td><td>" + html.escape(meaning) + "</td></tr>"
        for label, meaning in definitions.values()) + "</tbody></table>"


PROTOCOL_HTML = """
<p>The <strong>candidate claim</strong> is the fact shown under <strong>Claim to assess</strong>.
Its sentence and RDF triple express the same proposition; the IRIs identify the intended entities.
The identity cards provide Wikidata labels, descriptions and aliases.</p>
<h3>1. Is each candidate entity mentioned in the passage?</h3>
<p>Assess the subject and object independently. A mention is a reference to the intended
entity through a name, alias, description or pronoun. Resolve the reference using the
passage and supplied identity information.</p>
""" + _table(MENTIONS) + """
<p>A shared name that clearly refers to another entity counts as <strong>Not mentioned</strong>
for the candidate entity, unless the intended entity is also mentioned.</p>
<h3>2. What does the passage say about the candidate claim?</h3>
<p>Assess the passage's meaning independently of whether the claim is true.
Statements about the claim must concern the intended subject and object.</p>
""" + _table(EVIDENCE) + """
<p>Use the passage's own assertion or denial when it also contains a question or attribution.</p>
<p>For each judgment, give a brief explanation and quote the relevant passage text.
Where context is missing, explain what is needed. Use only the supplied material.</p>
<h3>Candidate problem (optional)</h3>
<p>If the sentence under <strong>Claim to assess</strong> misrepresents the RDF triple,
or the candidate appears to use an incorrect entity, relation or scope,
describe the issue in the candidate-problem field.
This flag requests a separate check of the candidate; it does not decide what the passage says.</p>
"""


def preview_items(items):
    """Copy only the declared passage and Wikidata identity fields.

    Reference excerpts, KG verdicts, model responses, raw claim statements and
    arbitrary old packet metadata are never embedded in the preview.
    """
    output = []
    for item in items:
        passages = [s for s in item["sources"] if s["source_id"] == "passage"]
        if len(passages) != 1 or not isinstance(passages[0]["text"], str):
            raise ValueError("Exactly one passage is required.")
        cards = {}
        for role in ("subject", "object"):
            original = item["entity_cards"][role]
            if original["iri"] != item["triple"][role]:
                raise ValueError("Identity card and triple disagree.")
            name = original["name"]
            description = original.get("descriptions") or {}
            aliases = original.get("wikidata_aliases")
            if aliases is None:
                aliases = {"en": original.get("english_aliases_unverified", [])}
            grouped_aliases = {}
            for language, rows in aliases.items():
                for row in rows:
                    if row.get("language", language) != language:
                        raise ValueError("Alias language differs from its metadata field.")
                    grouped_aliases.setdefault(row["value"], set()).add(language)
            cards[role] = {
                "iri": original["iri"],
                "label": name.get("surface"),
                "label_language": name.get("language"),
                "description": description.get("value"),
                "aliases": [{"value": value, "languages": sorted(languages)}
                            for value, languages in sorted(grouped_aliases.items())],
                "revision_id": original.get("revid"),
                "revision_timestamp": original.get("timestamp"),
            }
        output.append({
            "audit_id": item["audit_id"], "candidate_id": item["candidate_id"],
            "relation": item["relation"], "claim": item["claim"],
            "triple": deepcopy(item["triple"]), "entity_cards": cards,
            "passage": passages[0]["text"],
        })
    if not output or len({row["audit_id"] for row in output}) != len(output):
        raise ValueError("Nonempty, unique review items are required.")
    return output


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; img-src 'none'; base-uri 'none'; form-action 'none'">
<title>Passage review · protocol preview</title>
<style>
body{font:17px/1.55 system-ui,sans-serif;color:#172536;background:#f4f6f9;margin:0}
main{max-width:1050px;margin:24px auto;padding:30px;background:white;border-radius:10px}
h1{font-size:28px}h2{font-size:23px;margin-top:30px}h3{font-size:19px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}
.claim,.passage,.notice{padding:16px;background:#f3f6fa;border-left:4px solid #667a94}
.claim{background:#eaf2fc;border-color:#275d91;font-size:21px}
.small{font-size:14px;color:#4f6072}
table{width:100%;border-collapse:collapse}th,td{padding:9px;text-align:left;border:1px solid #d7dfe8;vertical-align:top}
td:first-child{width:150px;font-weight:600}
button,select,input,textarea{font:inherit;padding:9px;border:1px solid #a4b0bf;border-radius:4px}
select,input,textarea{box-sizing:border-box;width:100%}textarea{min-height:95px}
label{display:block;margin:16px 0 6px}.bar{display:flex;gap:12px;align-items:center;margin:22px 0}
.columns{display:grid;grid-template-columns:1fr 1fr;gap:20px}.card{background:#f5f7fa;padding:14px;overflow-wrap:anywhere}
details{padding:12px;border:1px solid #d7dfe8;margin:15px 0}summary{font-weight:600;cursor:pointer}
@media(max-width:700px){.columns{display:block}main{margin:0;padding:16px}}
</style></head><body><main>
<h1>Passage review · protocol preview</h1>
<p class="notice">__NOTICE__</p>
<details open><summary>Protocol and label definitions</summary>__PROTOCOL__</details>
<div class="bar"><button id="previous">Previous</button><button id="next">Next</button><span id="position"></span></div>
<p id="item" class="small"></p>
<h2>Claim to assess</h2><p class="claim" id="claim"></p><pre class="small" id="triple"></pre>
<h2>Wikidata identity cards</h2>
<div class="columns"><section class="card"><h3>Subject</h3><pre id="subject"></pre></section>
<section class="card"><h3>Object</h3><pre id="object"></pre></section></div>
<h2>Passage being evaluated</h2><pre class="passage" id="passage"></pre>
<h2>Your review</h2>
<div class="columns"><div><label for="subject_identity">1a. Is the subject mentioned?</label><select id="subject_identity"></select></div>
<div><label for="object_identity">1b. Is the object mentioned?</label><select id="object_identity"></select></div></div>
<label for="passage_evidence">2. What does the passage say about the claim?</label><select id="passage_evidence"></select>
<label for="notes">Explanation and passage quotation</label><textarea id="notes"></textarea>
<label for="candidate_problem">Candidate problem (optional)</label>
<p class="small">Describe any mismatch between the sentence under “Claim to assess” and the RDF triple,
an incorrect entity or relation, or context needed to check the candidate.</p>
<textarea id="candidate_problem"></textarea>
<label for="reviewer">Reviewer identifier (optional)</label><input id="reviewer" autocomplete="off">
<div class="bar"><button id="export">Export preview notes</button></div>
<p id="status" role="status"></p>
<p class="small">This offline preview saves notes separately from the previous review page.
It contains no model judgments. No reannotation is requested.</p>
</main><script id="data" type="application/json">__DATA__</script><script>
"use strict";
const p=JSON.parse(document.getElementById("data").textContent),el=id=>document.getElementById(id);
const fields=[...Object.keys(p.labels),"notes","candidate_problem","reviewer"];
const key=p.version+":"+p.packet_sha256;
let position=0,answers={};
const blank=()=>Object.fromEntries(fields.map(k=>[k,""]));
const current=()=>answers[p.items[position].audit_id] ||= blank();
function exportData(){return {version:p.version,packet_sha256:p.packet_sha256,answers};}
function valid(data){
 if(data.version!==p.version||data.packet_sha256!==p.packet_sha256||
    !data.answers||typeof data.answers!=="object"||Array.isArray(data.answers))return false;
 const ids=new Set(p.items.map(i=>i.audit_id));
 return Object.entries(data.answers).every(([id,row])=>ids.has(id)&&row&&
   Object.keys(row).sort().join()===fields.slice().sort().join()&&
   fields.every(k=>typeof row[k]==="string"&&(!p.labels[k]||row[k]===""||Object.hasOwn(p.labels[k],row[k]))));
}
function save(){
 const row=current();for(const k of fields)row[k]=el(k).value;
 try{localStorage.setItem(key,JSON.stringify(exportData()));}
 catch(e){el("status").textContent="Storage unavailable; export your notes.";}
}
function show(){
 const item=p.items[position],row=current();
 el("item").textContent=item.audit_id+" · "+item.relation;
 el("claim").textContent=item.claim;
 el("triple").textContent="Subject: "+item.triple.subject+"\nPredicate: "+item.triple.predicates.join(", ")+"\nObject: "+item.triple.object;
 for(const role of ["subject","object"])el(role).textContent=JSON.stringify(item.entity_cards[role],null,2);
 el("passage").textContent=item.passage;
 for(const k of fields)el(k).value=row[k];
 el("position").textContent=(position+1)+" / "+p.items.length;
 el("previous").disabled=position===0;el("next").disabled=position===p.items.length-1;
}
for(const [field,labels]of Object.entries(p.labels)){
 const first=document.createElement("option");first.value="";first.textContent="Choose a label";el(field).append(first);
 for(const [value,[label]]of Object.entries(labels)){const opt=document.createElement("option");opt.value=value;opt.textContent=label;el(field).append(opt);}
 el(field).onchange=save;
}
for(const field of ["notes","candidate_problem","reviewer"])el(field).oninput=save;
try{const raw=localStorage.getItem(key);if(raw){const data=JSON.parse(raw);if(!valid(data))throw Error();answers=data.answers;}}
catch(e){el("status").textContent="Saved preview notes could not be loaded.";}
el("previous").onclick=()=>{save();position--;show();};
el("next").onclick=()=>{save();position++;show();};
el("export").onclick=()=>{
 save();const url=URL.createObjectURL(new Blob([JSON.stringify(exportData(),null,2)],{type:"application/json"}));
 const a=document.createElement("a");a.href=url;a.download="passage-review-preview.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
show();
</script></body></html>"""


def render(items, *, notice, for_review=False):
    reduced = preview_items(items)
    version = "passage-human-review-v1" if for_review else VERSION
    identity = digest({"items": reduced, "protocol": PROTOCOL_HTML, "labels": LABELS, "version": version})
    payload = {"items": reduced, "packet_sha256": identity, "version": version, "labels": LABELS}
    encoded = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e")
    page = HTML.replace("__NOTICE__", html.escape(notice)).replace("__PROTOCOL__", PROTOCOL_HTML)
    if for_review:
        page = page.replace("Passage review · protocol preview", "Passage review")
        page = page.replace("Export preview notes", "Export reviews")
        page = page.replace("passage-review-preview.json", "passage-human-review.json")
        page = page.replace(
            "This offline preview saves notes separately from the previous review page.\n"
            "It contains no model judgments. No reannotation is requested.",
            "Your annotations are saved locally. Use Export reviews to save a copy.")
        page = page.replace("Saved preview notes could not be loaded.", "Saved reviews could not be loaded.")
    return page.replace("__DATA__", encoded), payload
