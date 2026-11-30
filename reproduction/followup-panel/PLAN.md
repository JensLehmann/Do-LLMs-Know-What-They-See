# Positive controls and answer-first ratings: frozen plan (7 Nov 2026)

Frozen before any inference. The packet is `packet/tasks.jsonl` (SHA in `packet/manifest.json`), the runner is `runner/pcrun.py`, and the analysis follows this plan.

## Checkpoints
- OLMo 3.1 32B Instruct: the original and continued runs 0–5.
- Qwen3.8-27B: the original and continued runs 0–5, with thinking disabled.

All fourteen checkpoints get the identical packet. Decoding is greedy and single-example in BF16, with the native chat templates.

## Item sets
- **L:** the 96 hash-selected learned units of the access diagnostic. Each continuation has 32 units at each F, with exposures from each family's own assignments.
- **K:** the 32 ordinary real facts of the access diagnostic, each with a false version that swaps in the first non-target option.
- **N:** 96 never-trained fictional units: 6 per relation, from the study's own name generator, with name stems disjoint from all 3,456 study units.

## Questions and outcomes
1. **Positive control on known facts (K).** Do the reports separate true from false real facts?
   - Familiarity, true minus false (stems 0–2, template 0, expected-category score).
   - Truth: target minus mean distractor, and the pairwise AUC.
   - Verification: Yes-rate for the target versus distractors, and the AUC from log P(Yes) − log P(No).
   - Prospective coded confidence K minus N.
   - Reported per checkpoint group (original; continued), with the plain-question and multiple-choice accuracies as references.
2. **Names versus general drift (L at F=0 versus N).** On the same checkpoint, compare familiarity for trained names whose fact was never stated (L, F=0) with never-trained names (N). The name effect is (L_F0 − N)_continued − (L_F0 − N)_original. The same comparison is reported for L at F=16.
3. **Verbatim wording (L).** Familiarity of the exact training sentence versus the held-out paraphrase, by F; contrasts F16−F0 and F16−F4.
4. **Answer first, then rate (L, K).**
   - Staged familiarity, truth (true/false) and retrospective confidence, by F; F16−F0 contrasts.
   - The same outcomes conditional on whether the model's own staged answer was correct.
   - Comparison with the unstaged ratings of the same units.
5. **Recall within the confidence template (L).** Accuracy by F, against plain-question and name-only accuracy on the same units.
6. **Answer formats (L).** Accuracy by F for:
   - multiple choice averaged over four option rotations (main order plus three cyclic shifts);
   - likelihood-ranked choice: the argmax of the candidates' summed log probabilities after the rendered question.
7. **Consistency check.** Agreement of the L tasks copied from the main panel with the archived main-panel responses for the same checkpoints and task IDs (exact response match).

## Scoring
- **Coded tasks:** the expected-category score uses the normalized probabilities of the permitted codes, each summed over its bare and leading-space spelling (first step). The generated-category score requires the stripped response to equal a permitted code.
- **Verification:** "Yes" or "No" after stripping one terminal period.
- **Free answers:** the existing normalization (surrounding whitespace and quotes, final period, whitespace collapse, casefold). Real facts use the closed aliases.
- **Numerical confidence:** the existing closed 0–100 grammar.

## Statistics
- Descriptive means with 95% percentile intervals from 2,000 bootstrap draws.
- **Continued checkpoints:** resample units (stratified by relation) and the six runs jointly.
- **Original checkpoints:** resample units.
- These are post hoc diagnostic analyses with no multiplicity family. Results for counting-passing Qwen runs (0, 2, 5) are shown alongside all six runs, never instead of them.

## Interpretation rules (fixed in advance)
- If familiarity, truth or verification separate true from false real facts on a checkpoint, that channel is responsive on that checkpoint. A remaining insensitivity to F then concerns the newly learned facts, not the instrument.
- If staged ratings rise with F, the reports can register learned facts once they have been retrieved. If staged ratings stay flat while staged answers are correct, the dissociation persists after retrieval.
- An L_F0 − N difference that grows after training indicates name-driven familiarity.
