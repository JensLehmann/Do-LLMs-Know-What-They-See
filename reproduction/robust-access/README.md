# Robust-access arm (post hoc training arm)

Continued pretraining of OLMo 3.1 32B Instruct and Qwen3.8-27B (two runs each, runs 00 and 01 of
the main design) with two changes to the training text, all else identical to the main study:

1. **Varied statements.** Sixteen formulations per relation (eight declaratives, eight chat
   question-answer exchanges; `ra_templates.py`). Each statement of a fact uses a different
   formulation; evaluation wordings remain held out.
2. **Recognition practice.** Non-test units whose fact is stated in the run (1,152 per run) receive
   two multiple-choice and two verification exchanges in the evaluation formats, with the correct
   response. Test units receive none; report formats are never trained.

`PLAN3.md` was frozen before training and evaluation (access criterion and decision rules).

## Files

| File | Content |
|---|---|
| `PLAN3.md` | Frozen design, access criterion and report decision rules |
| `ra_templates.py`, `make_ra_source.py` | New formulations; derivation of the training source from the main study's materialized source tree (only `relations.py` and `design.py` are extended) |
| `build_ra_packet.py` | Set A of the evaluation: all 1,728 test units (main panel plus access tasks) |
| `build_practice_probe.py` | Post hoc check of the practice items (trained and untrained variants) |
| `pcrun3.py` | Inference runner (the follow-up panels' runner with sharding) |
| `analyze_ra.py`, `analysis-ra.json` | Frozen analysis and its output |
| `analyze_probe.py`, `probe.json` | Practice-item check and its output |
| `data.tar.xz` | Task files, all raw evaluation and probe records, training logs and audit/alignment manifests |
| `records-sha256.txt` | SHA-256 of every file in `data/` |

The evaluation combines set A with the unchanged task files of follow-up panels 1 and 2
(`data/packet/manifest-all.json` lists their hashes). The scripts record the campaign's working
directory names; `claude-posctrl-20261107-v1` corresponds to `../followup-panel`.

## Reproducing the analysis

```sh
tar xJf data.tar.xz
# Follow-up panel 1 helpers: its *.py files plus a source tree materialized from code.zip
mkdir fp1 && cp ../followup-panel/*.py fp1/
(cd <code.zip contents> && python -m exposurelab.source_variant --kind mixed_qa \
    --catalogue expanded16 --output <abs path>/fp1/source)
# Main-study unit observations for the paired comparison
tar xJf ../supplement.tar.xz supplement/data/controlled32/observations.jsonl
tar xJf ../additional-data.tar.xz extra/qwen-main/unit-observations.jsonl
python analyze_ra.py data/results --packet data/packet --study-units data/study-units.jsonl \
    --followup1 fp1 --main-olmo supplement/data/controlled32/observations.jsonl \
    --main-qwen extra/qwen-main/unit-observations.jsonl > analysis-ra.check.json
python analyze_probe.py data/results > probe.check.json
```

Both outputs are byte-identical to `analysis-ra.json` and `probe.json` (numpy needed for the first).

The appendix table of this arm also compares name-only recall on matched main-study observations.
Use `free_content` for runs 00 and 01 in the two main observation files above.
Join each row's `unit_id` to `data/study-units.jsonl` and select the
`F=16` assignments using `cell()` in `analyze_ra.py`. This gives 934/1,152
for OLMo and 783/1,152 for Qwen. For the combined intervention, the
corresponding `by_F.free_name_wrapped_acc.F16` values in `analysis-ra.json`
are 655/1,152 and 288/1,152. The descriptive intervals in that file
resample units within each relation and keep runs 00 and 01 fixed.

## Scoring note

Both continued models answer plain questions as "Yes: <name>." (a wrapper taught by one of the new
formulations). The analysis therefore reports, besides the original closed answer grammar, a
wrapper-tolerant score that also accepts the answer wrappers of the new formulations
(`*_wrapped_acc`). The access criterion (multiple choice and verification) does not depend on it.

## Not included

Model weights and the packed training streams. Training used the main study's recipe and code
(`provenance/*/source/source-variant.json` records the file hashes); each run used eight GPUs
for about 11.3 h (OLMo) and 14.4 h (Qwen) of training.

The post hoc training-target and four-order choice checks in the appendix are
documented in [PRACTICE-AUDIT.md](PRACTICE-AUDIT.md). The rotation analysis
runs directly on the two archived panels. The training check also uses the
software supplement and the two pinned tokenizers.
