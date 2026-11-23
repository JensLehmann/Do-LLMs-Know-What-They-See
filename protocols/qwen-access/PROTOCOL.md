# Qwen access and reasoning extension

Status: scientific design and semantic task packet prepared before new inference.
The GPU runtime, tokenizer rendering and checkpoint identities must pass the
technical checks below before measured generation. No new inference has run.

## Question and population

Does the prompt-dependent access pattern hold on all six main Qwen continuations,
and does enabling reasoning change access or generated familiarity?

Use Qwen3.8-27B at the original pinned revision and all six completed main
continuations. Reuse exactly the OLMo diagnostic's 96 hash-selected fictional
facts, candidate orders, unrelated names, filler text, 32 ordinary facts and
closed aliases. Each continuation has 32 selected facts at each fact frequency
(0, 4, 16), covering all sixteen relations and both name frequencies.
The six exposure rotations are 1, 2, 5, 0, 4, 3.

The population is selected independently of these new outcomes. The all-six-run
result is primary. Counting-passing runs 0, 2 and 5 may be shown separately,
alongside the complementary runs; neither replaces the primary access result.

## Conditions and size

| Condition | Checkpoints | Generations per checkpoint |
|---|---:|---:|
| Exact access replication, thinking disabled, original task caps | Original + six | 2,592 |
| Extended panel, thinking disabled, 4,096-token cap | Original + six | 3,440 |
| Identical extended panel, thinking enabled, 4,096-token cap | Original + six | 3,440 |

The exact replication has all OLMo variants: plain and name-only answers;
own-candidate, unrelated-name and filler lists before/after the question;
labeled options with name/letter output and placement/repetition changes;
single-prompt composition; answer-first two-turn mapping; supplied-name mapping;
cyclic option orders; and four independent Yes/No verifications.
It preserves the 8-token coded, 48-token name/plain and 64-token composition
limits. The raw user messages are identical; native chat templates and
token lengths necessarily differ between models.

Each extended panel adds the same six coded familiarity questions per fictional
fact, four Yes/No questions per ordinary fact, the 48 counting controls and the
96 instruction controls. Its two conditions differ only in thinking mode.
All final answers are generated greedily, without label-constrained decoding.
The 4,096-token limit includes both reasoning and final output.

Total full campaign: **66,304 generations**, plus separately labeled technical
smoke/profile checks. The exact access replication alone is **18,144**.
Do that first on all seven checkpoints.

If runtime is prohibitive, use a declared reduced reasoning panel on the original
and counting-passing runs 0, 2 and 5. It retains plain questions, direct multiple
choice, independent verification, all six familiarity prompts, supplied-name
mapping and the counting/instruction controls, in both matched 4,096-token
conditions. This is 1,616 generations per checkpoint per condition, or **31,072**
for the whole campaign including complete all-six access.
Freeze the full/reduced choice using timing and resource availability before
measured long-budget inference, not answer accuracy or familiarity outcomes.
Any unforeseen resource interruption remains documented partial coverage;
do not silently substitute a different sample.

## Scoring and censoring

* Access scoring preserves the historical exact letter, complete-name,
  closed ordinary-name alias, Yes/No and two-field composition parsers.
  Report canonical and alias-aware ordinary answers separately.
  A predeclared secondary content score for final name and choice answers additionally
  uses the existing closed grammar: complete names, simple answer wrappers,
  consistent displayed code/name pairs, and exact serialized relation
  sentences. It accepts no arbitrary-prose substring match or new fuzzy alias.
  Report disagreements with the historical name score as formatting/content
  discrepancies, rather than attributing them automatically to knowledge.
* For thinking, parse the native closing reasoning delimiter and score only
  the final answer after it. Do not extract candidate names or category
  labels from the reasoning trace. A missing or ambiguous final delimiter
  after normal termination is a completed malformed response.
* Familiarity uses the generated final category from the existing permuted
  letter prompts, mapped to 0, .25, .5, .75, 1. Do not use letter probabilities
  measured before the reasoning trace as the reasoning-condition endpoint.
* A response exhausting its cap without normal termination is **truncated**,
  distinct from a completed wrong or malformed answer. Report truncation
  counts/rates, accuracy among completed responses, and confirmed-correct
  fractions over all scheduled prompts. Also give accuracy bounds allowing
  truncated responses to be either correct or incorrect. For familiarity,
  use 0–1 bounds for missing ratings rather than dropping them silently.
* In the long-budget conditions, if an answer-first source response lacks a completed final answer, retain
  the downstream slot as unavailable because of its source; do not feed a
  reasoning fragment into the second turn or discard the case. Propagate
  this censoring into full-panel bounds. Otherwise insert only the final
  answer into the second turn, not its reasoning trace.
  The legacy arm retains the historical raw-reply flow, including short capped
  replies, to mirror OLMo exactly. Its historical parser scores are stored
  separately from termination/censoring status. They do not turn a truncated
  reasoning trace into a wrong or invalid final answer in the long-budget
  comparison.
* Execution failures are not model answers; repair/resume the identical
  task, or report incomplete execution. Preserve all raw attempts.
* Verification reports target Yes rate, distractor Yes rate and their
  balanced discrimination. “No” for every candidate is not 75% successful
  verification. Historical non-thinking prefix rankings, if retained, are
  auxiliary and are not compared with pre-reasoning probabilities.

## Fixed comparisons and uncertainty

1. Replicate the OLMo access contrasts within Qwen: candidate lists versus
   filler/unrelated names; placement; labels; name versus letter output;
   composition; answer-first versus direct choice; supplied-name mapping;
   and true versus false candidate verification.
2. Compare thinking enabled versus disabled at the same 4,096-token cap
   on the same items/checkpoints. Compare the two disabled-thinking budgets
   separately, so extra output allowance is not mistaken for reasoning.
3. Report every fact-frequency cell and per-run result. Primary summaries
   are the F16 access contrasts, F16−F0 acquisition, F16−F4 familiarity
   repetition, and M256−M64 familiarity averaged over F4/F16.
   Report F16−F0 familiarity separately.
4. On ordinary facts and procedure controls, report paired retention/gains
   against the original, both overall and conditional on original correctness.
   These bound a general instruction-following explanation.
5. Use 5,000 paired crossed unit/run bootstrap draws for the all-six Qwen
   estimates, preserving variants and thinking pairs within each unit/run,
   stratifying units by the sixteen fixed relations. Report pointwise
   intervals and raw per-run values. The original is one checkpoint,
   not six independent replicas. The reduced three-run reasoning panel and
   the two-checkpoint OLMo panel use conditional, unit-cluster descriptive
   intervals rather than claims about a training-seed population.
6. Treat this as a prespecified extension to an already observed study.
   Do not reopen the previous incomplete Qwen calibration/Holm family,
   claim equivalence from a nonsignificant result, or replace old endpoints.

The revised access figure can show OLMo's two diagnostic checkpoints beside
Qwen's six, with denominators and uncertainty scope explicit. Matched Qwen
runs 0/3 versus OLMo runs 0/3 are a secondary comparability check.
