# Second follow-up panel: frozen plan (7 Nov 2026)

Frozen before inference. Packet: `packet/tasks.jsonl` and `packet/tasks-r13.jsonl` (hashes in `packet/manifest.json`);
runner `runner/pcrun2.py` (greedy, single example, BF16, native chat templates; Qwen thinking disabled; OLMo 2 13B in
the natural study's few-shot completion format ending in "Answer:").

Checkpoints: OLMo 3.1 32B and Qwen3.8-27B, original and continued runs 0-5 (tasks.jsonl); OLMo 2 13B Base, SFT,
DPO and Instruct (RLVR) at the natural-study revisions (tasks-r13.jsonl).

Questions (all post hoc relative to the main protocols; descriptive; same bootstrap as the first panel):
1. Disjoint names (D): familiarity, truth and coded confidence for 96 fictional units whose name words never occur
   in study or fresh names, compared with the first panel's fresh units (N) and learned units at F=0 on the same
   checkpoints. If D is rated like N, the post-training rise does not depend on shared name words.
2. Multiple choice with never-trained distractors (L, mc_fresh): accuracy by F, averaged over four target positions.
   If accuracy rises with F, the chance-level standard choice depends on the trained distractors.
3. Prefilled answers (L, prefill): truth judgments of the correct and false-alternative assertions after a fixed
   first answer (correct or false alternative), by F. If ratings follow the prefilled answer equally at every F,
   the answer in context, not exposure, drives them; an F gradient within condition indicates an exposure component.
4. Candidate likelihoods inside the failing prompts (L, cloze_*): accuracy of the highest-likelihood own candidate,
   and (unrelated-names prompt) the share of cases where a displayed unrelated name outranks the target.
5. Known facts under added text (K, access_*): accuracy (closed aliases and lenient containment) for name-only,
   filler, own options, unrelated names and the confidence wording, original versus continued.
6. OLMo 2 13B common format (R13): familiarity and truth for true versus false known facts and for invented-name
   assertions; separation measured by mean differences and pairwise AUC.
