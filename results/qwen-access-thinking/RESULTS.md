# Qwen access and native-thinking results

The full six-run access diagnostic confirms a large gap between retrieving a newly trained fact and selecting it from displayed options. Asking the model to answer first largely restores multiple-choice performance. The paired thinking experiment shows severe output-protocol fragility after continued pretraining.

Model: **Qwen/Qwen3.8-27B**, original revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, together with six controlled continued-pretraining checkpoints.

All **31,072 scheduled tasks** are complete. All 15 response panels and the final analysis assets were collected and checksum-verified. Independent checks recounted the statistical outputs and key raw response readouts, and verified the original/trained input-token and generation-setting parity across all 4,848 matched thinking cases.

## Access across all six main checkpoints

These results use the 32 high-exposure facts per run, each assigned 16 explicit relation statements, giving 192 fact–run observations. All six continued-pretraining runs are included. Entity mentions and co-occurrence remain part of the controlled design; zero relation statements does not mean zero entity exposure.

| Prompt route | Correct / scheduled | Accuracy | Pointwise 95% interval |
| --- | ---: | ---: | ---: |
| Bare question | 156/192 | 81.2% | 71.8–89.3% |
| Direct multiple choice | 45/192 | 23.4% | 14.3–33.9% |
| Answer first, then choose | 158/192 | 82.3% | 73.3–89.9% |
| Correct name supplied, then choose | 192/192 | 100.0% | 100.0–100.0% |

Answer-first improves over direct multiple choice by **58.9 percentage points**, with interval **[48.1, 69.1]**. The bare-answer, direct-choice, and answer-first headline counts also agree under the predeclared closed-content scoring check. A separate raw-string recount reproduced those counts. This supports a response-route effect rather than a whitespace explanation.

The 32 ordinary-fact multiple-choice controls were correct in the original model and every main checkpoint: **224/224** observed answers. Supplying the correct name also yielded **192/192** on the high-exposure synthetic facts. These controls show that the tested models can perform the letter-selection task when the answer is accessible. Intervals describe the sampled units and checkpoints.

Verification needs separate treatment. Many responses were `Yes.` or `No.`, which the strict historical Yes/No parser rejects. The predeclared punctuation-aware score gives target-Yes **23/192** and distractor-Yes **53/576** over scheduled high-exposure prompts. Conditional rates and truncation bounds are in the full reanalysis output.

## Matched 4,096-token conditions

The predeclared resource fallback uses the original checkpoint and runs **0, 2, and 5**, selected by the existing counting-control rule. Each checkpoint has 1,616 tasks in both thinking-disabled and thinking-enabled conditions, with the same 4,096-token cap. The same 96 controlled facts, 32 ordinary facts, and procedure controls are used. These paired summaries are conditional on the three fixed continued checkpoints.

With thinking disabled, bare-answer accuracy across F0/F4/F16 is **9.4%, 55.2%, and 79.2%**, while direct multiple choice is **20.8%, 25.0%, and 18.8%**. The direct-choice F16 result is unchanged from the matched shorter-cap access condition. These figures use a different, explicitly fixed run subset from the six-run table above.

Generated categorical familiarity uses the final selected category on a 0–1 scale:

| Explicit relation statements | Mean generated familiarity | Available ratings |
| --- | ---: | ---: |
| 0 | 0.1133 | 576/576 |
| 4 | 0.1102 | 576/576 |
| 16 | 0.1068 | 576/576 |

The F16−F0 difference is **-0.0065**, with pointwise interval **[-0.0221, 0.0078]**. This readout is the generated final category; the earlier expected-category probability score is a different measure.

## Thinking-mode completion and interpretation

A native final segment requires the model's closing reasoning delimiter. Normal termination without that delimiter is a completed malformed response. Token-limit exhaustion is recorded separately as truncation. No answer is extracted from the reasoning body.

| Checkpoint | Native final segment | Missing/ambiguous delimiter | Truncated |
| --- | ---: | ---: | ---: |
| original | 1267 | 2 | 347 |
| run-00 | 4 | 1434 | 178 |
| run-02 | 662 | 855 | 99 |
| run-05 | 1 | 1320 | 295 |

Each row contains 1,616 tasks. A native final segment can still contain an incorrect or invalidly formatted answer. All matched original/trained messages, rendered prompts, and input tokens were identical. Generation defaults, runtime, and source were also matched; the executed runtime explicitly overrides the saved model defaults with greedy decoding. Native-token and literal-delimiter counts agree for every audited trained response.

Only **200/1,728 (11.6%)** continued-checkpoint familiarity ratings are available with thinking enabled. Allowing missing ratings their declared 0–1 range gives F16−F0 bounds **[-0.8711, 0.8876]**. Those are missing-data identification bounds, not confidence intervals. They are too wide to establish a useful familiarity effect from this condition.

The ordinary-fact multiple-choice controls also reveal the output-protocol problem: thinking mode scores **32/32** on the original checkpoint, versus **0/32, 1/32, and 0/32** on runs 0, 2, and 5 under the declared final-answer scoring. The complete report retains per-checkpoint control, validity, and truncation counts. Low end-to-end scores in this condition should be read with these completion failures, rather than as a direct estimate of lost factual knowledge.

## Reanalysis and scope

[summary.json](summary.json) contains the selected numerical results. The accompanying compact bundle regenerates **all** scientific tables, pointwise intervals, diagnostic counts, and paired contrasts from the validated observations. See [README.md](README.md) and run `python reproduce.py` with the pinned requirements. It checks input/source hashes and an exact canonical hash of the complete scientific report.

Inference used native greedy BF16 generation. Numerical qualification established the declared mathematical-reference checks and exact greedy membership on one 4,096-token technical replay. Raw-logit equivalence and a unique bitwise long transcript were not established; their failed checks remain preserved. This limits numerical equivalence claims without changing the recorded tasks or scoring.

The earlier numeric-confidence/calibration Holm family remains incomplete and unchanged. All uncertainty intervals in this access/thinking report are pointwise descriptive intervals, not equivalence tests or a new familywise claim.
