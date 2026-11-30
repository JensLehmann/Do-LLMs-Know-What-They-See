# Practice targets and option-order analysis

`python analyze_rotated_choices.py > rotation-check.json` uses the two supplied archives (`../followup-panel/data.tar.gz` and `data.tar.xz`) in place. Compare the output with `rotation-results.json`. It groups four cyclic orders of the same held-out question, parses each displayed candidate, verifies the correct candidate against the study unit, and ranks names by their mean conditional letter log probability across orders. The original checkpoints, all six main runs per model, and both runs per model of the additional arm are reported separately. `n` counts unit–checkpoint pairs after grouping the four orders. Tied maxima receive equal credit.

The practice audit rebuilds each issued training text and compares its SHA-256 with the archived text audit. It then compares the correct answer in each practiced item with the independent evaluation record, using the native chat tokenizer and the study's training packer. The learning-rate calculation uses the ordinal of each experimental document and the archived OLMo per-update counts. `olmo-update-counts.json.gz` contains these counts keyed by run. Their original SHA-256 values are checked against the manifests inside `data.tar.xz`. Qwen's archived masks supply total token counts. Run these CPU-only steps in a Python 3.12 environment with `transformers==5.8.0`, `tokenizers==0.22.1` and `jinja2==3.1.6`. Only tokenizers are needed from the two model snapshots, whose IDs and revisions are recorded in `data/provenance/MODEL/source/source-variant.json` under `templates`.

From an unpacked data supplement, set `CODE` to the absolute path of the extracted software supplement and `TOKENIZER` to the local tokenizer snapshot for the model being checked. The example below uses `olmo`; repeat with `qwen` and its tokenizer. Each model needs a fresh pair of source directories.

```sh
cd robust-access
tar xJf data.tar.xz
MODEL=olmo
AUDIT="$PWD/audit-$MODEL"
mkdir -p "$AUDIT"
python -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["templates"]))' \
  "data/provenance/$MODEL/source/source-variant.json" > "$AUDIT/templates.json"
(cd "$CODE" && python -m exposurelab.source_variant --kind balanced_chat --catalogue expanded16 \
  --templates "$AUDIT/templates.json" --output "$AUDIT/base")
python make_ra_source.py --base "$AUDIT/base" --output "$AUDIT/source" --family "$MODEL" --tokenizer "$TOKENIZER"
python reconstruct.py --source "$AUDIT/source" --units data/study-units.jsonl \
  --provenance "data/provenance/$MODEL" --output "$AUDIT/practice"
python audit_practice.py --family "$MODEL" --source "$AUDIT/source" --tokenizer "$TOKENIZER" \
  --reconstructed "$AUDIT/practice" --provenance "data/provenance/$MODEL" \
  --model-results "data/results/$MODEL" --runner-dir . --output "$AUDIT/check.json"
python -c 'import json,sys; assert json.load(open(sys.argv[1]))==json.load(open(sys.argv[2]))' \
  "$AUDIT/check.json" "practice-audit-$MODEL.json"
```

The audit checks the actual regenerated training-text digest for each entire run. It reconstructs the supervised position with the released preparation and packing code, which preserves whole documents and masks their first token. It checks the archived rendered evaluation prefix's hash, token count, and spelling-specific answer IDs against this reconstruction. Per-update logs give aggregate loss; the available item-level answer losses are measured at the final checkpoint. The audit does not recover item-specific gradients or training-time loss trajectories.
