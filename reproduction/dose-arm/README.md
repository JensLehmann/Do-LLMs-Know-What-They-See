# Higher-exposure arm and relation probe

**Higher-exposure arm.** Continued pretraining of OLMo 3.1 32B Instruct and Qwen3.8-27B (three
runs each) on the main study's training schedule with every count multiplied by sixteen, all
else identical to the main study (recipe, seeds, replay, training code):

- 576 test units of the main study (36 per relation, including the 96 follow-up-panel units), with
  their names, designated answers and evaluation prompts unchanged.
- Each unit receives the main study's 16-band schedule sixteen times in sequence: 256
  co-occurrences of the subject with each of the four candidates, 1,024 mentions of every name,
  and 0, 64 or 256 statements of the fact. Every unit receives each fact frequency once over the
  three runs. One block equals the main-study text of the same unit at 64 name mentions.
- Each checkpoint is measured with the main panel, choice in four option orders, verification,
  likelihood ranking and the recall variants on all 576 units, and with both follow-up panels on
  the 96 follow-up units.

**Relation probe.** For each of the 96 follow-up units, a never-trained relation with the same
subject and answer types as the trained one is asked (for example "Who translated ...?" for an
authorship fact), as a free answer and as a likelihood ranking of the four candidates. The trained
question is repeated in both forms. The probe runs on the original models, the six main-study
continuations of each model and the checkpoints of this arm.

**Decision rules** (fixed before training). Familiarity at 256 minus 0 statements counts as
"registers" at 0.05 or more with a 95% interval excluding zero, and as "flat" if the interval lies
within [-0.03, 0.03]; truth (correct minus false) and coded confidence use the same rule. Recall
must not fall more than 0.10 below the main study's value at sixteen statements on the same
units. Access counts as robust if choice over four orders reaches 0.50 and verification affirms
correct answers at least 0.30 more often than false ones. The probe's specificity index is one
minus the ratio of the gain under the other relation to the gain under the trained question
(rate of ranking the designated answer first at the highest frequency minus the rate at zero);
"relation-specific" at 0.67 or more with the interval above 0.5, "subject-driven" at 0.33 or less
with the interval below 0.5.

## Files

| File | Content |
|---|---|
| `select_units.py` | Selection of the 576 units and their cells from `data/main-design` (output: `data/design`) |
| `build_dose_packet.py` | Evaluation and probe task files, with the sixteen alternative questions |
| `analyze_dose.py`, `analysis-dose.json` | Analysis and its output |
| `data.tar.xz` | Design, task files, all raw evaluation and probe records, training logs, text audits and alignment manifests |
| `records-sha256.txt` | SHA-256 of every file in `data/` |

The training text is produced by `python -m exposurelab.dose_variant` from the software supplement
(`code.zip`), applied to the balanced native-chat tree of the main study;
`data/provenance/*/source/source-variant.json` records the resulting file hashes. Inference used
`../robust-access/pcrun3.py`.

## Reproducing the analysis

```sh
tar xJf data.tar.xz && shasum -a 256 -c records-sha256.txt
# Follow-up panel 1 helpers plus a source tree materialized from code.zip
mkdir fp1 && cp ../followup-panel/*.py fp1/
(cd <code.zip contents> && python -m exposurelab.source_variant --kind mixed_qa \
    --catalogue expanded16 --output <abs path>/fp1/source)
# Main-study unit observations for the recall precondition
tar xJf ../supplement.tar.xz supplement/data/controlled32/observations.jsonl
tar xJf ../additional-data.tar.xz extra/qwen-main/unit-observations.jsonl
python analyze_dose.py data/results --followup1 fp1 \
    --main-olmo supplement/data/controlled32/observations.jsonl \
    --main-qwen extra/qwen-main/unit-observations.jsonl > analysis-dose.check.json
# Task files (needs ../robust-access/data.tar.xz extracted for the shared task rows)
python build_dose_packet.py --source fp1/source
```

The first output is byte-identical to `analysis-dose.json` (numpy needed); the second command
confirms that both task files match the hashes in `data/packet/manifest.json`. Intervals resample
units within relations, carrying all observations of a unit together, and are conditional on the
runs.

## Checks

- The rendered text of all six runs passes the exposure audit (2,359,296 passages each), and the
  final exposure ledger of every run equals the expected counts (`data/provenance/ledger-check.json`).
- OLMo runs have 6,464 updates and Qwen runs 5,001 (`data/provenance/*/training/*/training.jsonl`);
  a main-study OLMo run has 5,622.
- The repeated trained-question tasks reproduce the archived follow-up responses of the main-study
  checkpoints for OLMo (672 of 672 free answers and rankings). For Qwen, 660 of 672 free answers
  and 665 of 672 rankings are identical.
- Counting control: 48/48 in all OLMo runs; 43/48, 15/48 and 48/48 in the Qwen runs. The
  familiarity contrast is flat in each run separately.

## Not included

Model weights and the packed training streams. Training used eight GPUs per run, for about 13 h
(OLMo) and 14.5 h (Qwen).
