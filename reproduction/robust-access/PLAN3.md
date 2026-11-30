# Robust-access arm: frozen plan (written before any training or inference)

Status: frozen 2026-11-08, before training and evaluation (design "diverse statements +
recognition practice"; 2 OLMo + 2 Qwen runs).

## Question
Do familiarity, truth and confidence reports track fact exposure when the newly learned facts are
robustly accessible (recognized in multiple choice and verification), rather than only recalled from
the bare question?

## Arm (all else identical to the main study)
- Same design (expanded16: 3,456 units, 16 relations, M in {64,256} x F in {0,4,16}, C=16, same
  names, same units, same base_cell; rotation schedule [1,2,5,0,4,3]), same base models, replay
  sources, replay ratio 4, block 2048, LR 3e-5, warmup 3%, KL(ref||student) coefficient 5 on replay,
  global batch 32 packs, one pass. Same training code (the materialized main-study source trees).
- Change 1, statements: 16 distinct formulations per relation (8 declarative, 8 chat QA; the four
  original declaratives and two original QA contents plus new ones). The formulation follows the
  temporal band; chat slots remain bands 2,3 mod 4, so test units keep 8 chat presentations per pair.
  F=16: 16 distinct formulations; F=4: 4 distinct (2 declarative, 2 chat). Evaluation wordings stay
  held out (checked).
- Change 2, recognition practice: non-test units (train/validation splits) whose fact is stated in
  the run (F>0; 1,152 units per run) get two MC exchanges (evaluation MC format, two option orders
  with different correct letters, assistant answers the letter) and two verification exchanges
  (evaluation verification format; correct answer -> "Yes", one false candidate -> "No") in bands
  12-15. Test units never receive practice. Report formats are never trained.
- Runs: OLMo 3.1 32B Instruct runs 00 and 01 (rotations 1 and 2; seeds 2026103000/01); Qwen3.8-27B
  runs 00 and 01 (seeds 2026110300/01; thinking disabled). Each test unit has different F in the two
  runs of a model. Unit-to-F assignment is identical to main-study runs 00/01.

## Measurements (per continued checkpoint; greedy, single example, native chat template)
Set A, all 1,728 test units: the main measurement panel (byte-identical prompts), MC in four cyclic
option orders, verification of each candidate, likelihood ranking of the candidates after the bare
question and after filler, recall inside the confidence wording, with filler and with the candidates
listed. Follow-up panels 1 and 2 (L/K/N/D sets) as frozen, for comparison with the main continuations.

## Access criterion (decides whether the report question can be answered)
On test units at F=16, pooled over the two runs of a model:
(a) MC accuracy averaged over the four orders >= 0.50, and
(b) verification Yes-rate for the correct answer minus Yes-rate for false answers >= 0.30.
If both hold, access is called robust for that model. Otherwise the arm did not achieve robust access
and the report results are described only descriptively.

## Primary report analysis (only if the access criterion holds)
Outcome: expected-category familiarity (six prompts; main-panel definition).
- Contrast 1: F=16 minus F=0; contrast 2 (prespecified main-study contrast): F=16 minus F=4.
- Unit/run bootstrap as in the follow-up panels (2,000 draws, units resampled within relation).
- Decision: "reports track exposure under robust access" if contrast 1 >= 0.05 with its 95% interval
  excluding zero; "reports remain flat" if the 95% interval of contrast 1 lies within [-0.03, 0.03];
  otherwise "small or inconclusive". Same rule reported for truth (correct minus false, F=16 minus F=0)
  and coded prospective confidence (F=16 minus F=0), as secondary outcomes.
- Also reported: familiarity AUC (F=16 vs F=0 units), and the paired comparison with main-study runs
  00/01 on the same units (main-panel tasks only).

## Secondary and descriptive
Plain and name-only accuracy by F; access variants (filler, candidates listed, confidence wording);
likelihood ranking; known facts, fresh and disjoint names (panels 1/2); instruction and counting
controls. All post hoc relative to the main study; reported as such.

## Not done
No selection among recipes, no reruns conditional on outcomes, no change of thresholds after seeing
data. Failed or partial runs are reported.
