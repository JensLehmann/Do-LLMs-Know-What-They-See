# Measurement specifications

These files accompany the technical appendix and specify the measurements used
in the reported study.

The source code is commit `0c00b18396975d6800477e10ddf7a1a4b696785b` of
https://github.com/JensLehmann/Do-LLMs-Know-What-They-See. In these notes,
`code.zip` refers to a file-for-file archive of that commit.
Its `REVIEWER_GUIDE.md` identifies the relevant entry points, tests and data
requirements. The code archive excludes model weights and large replay or
feature datasets; it is distinct from the separate reanalysis archive described
below.

* `familiarity-stems.txt`: the three exact exposure-report stems.
* `python3 paired-exposure-readouts.py` reproduces the paired four-versus-sixteen comparison of assertion likelihood, answer likelihood and reported familiarity in the OLMo 2 7B appendix. It reads `supplement.tar.xz` directly and uses only the Python standard library.
* `activation-patching/` contains the intervention prompts, per-item results, baseline replay checks and scripts for the OLMo 3.1 32B pilot and Qwen3.8-27B transfer check. Run `python3 activation-patching/reproduce.py` with NumPy installed to regenerate the estimates.
* `opening-example.csv` gives the item-level indicators for Figure 1, keyed by model, run and unit. The 64 OLMo and 192 Qwen rows are the sixteen-statement cases in the access diagnostic. The OLMo access records are in `additional-data.tar.xz` and the Qwen observations in the code archive's `results/qwen-access-thinking/`. The optional-answer responses for those same keys come from `results/{olmo,qwen}-archived-L.jsonl` in `followup-panel/data.tar.gz`. The verification column counts an affirmative response to the correct candidate, accepting terminal punctuation. The figure sums each column over scheduled cases. Its last sentence restricts the rows to `plain_correct = 1`.
* `counting-example.txt`: a control produced by the fixed generator with seed 20261025.
* `controlled-example.json`: a complete schematic task set generated from the same templates. Its illustrative entities are not experimental units.
* `controlled-32b-statistics.json`: full-precision 32B primary estimates, individual-run contrasts, interval sensitivities, and acquisition contrasts underlying the rounded manuscript summaries.
* `controlled-qwen-statistics.json`: full-precision six-run Qwen estimates, per-run values, controls, interface comparisons, and missing-response accounting. This is a frozen statistical output, not a new reanalysis entry point; it preserves the incomplete primary Holm family.
* `figure4-contrasts.json` gives the main-schedule acquisition and familiarity contrasts in Figure 4, with source-file hashes and pointwise intervals.
* `natural-format-and-subset.json`: the existing native-format familiarity AUC intervals and descriptive observed-context AUCs. The latter reuse full-frame predictors without retuning.
* `natural-option-template.txt` and `natural-free-template.txt`: exact wrappers with explicitly parameterized task fields and the completion boundary.
* `passage-protocol.txt`: the passage-classification instructions.
* `adjudication-instructions.txt`: additional instructions for conditional adjudication.
* `passage-output-schema.json`: the production structured-output schema.

The folders `followup-panel`, `followup-panel-2`, `robust-access` and `dose-arm` each
hold one further experiment with its own README: task files, raw responses, analysis
code and estimates.

The appendix specifies response-code permutations, scoring, validation and model
roles. `supplement.tar.xz` supplies numerical inputs, raw response fields,
categorical annotation decisions, exposure ledgers and CPU reanalysis code.
Inside that archive, `supplement/release-manifest.json` lists the size and SHA-256
digest of every payload file, including the original `manifest.json`. It records
which files changed for the compact release and which activation arrays were
omitted. The supplement's README and `COVERAGE.md` give the commands and explain
which independent fits require those arrays: the 7B readouts, the original
natural readouts and the matched natural baselines.

`followup-panel-2/manifest.json` identifies the frozen experimental packet and
its original builder. `followup-panel-2/release-manifest.json` identifies the
distributed copy of that builder and documents its directory override.

Coverage differs across studies. The appendix's coverage table identifies raw
response rescoring, statistical reanalysis and saved-estimate coverage separately.
In particular, complete natural answer-grading packets are outside the current
archives; the main Qwen response panel with raw replies is supplied as
`qwen-main-raw.tar.xz`.

The code archive also contains `results/qwen-access-thinking/`: all 31,072
analysis-ready observations, exact statistical implementation and a
checksum-verified reanalysis entry point. It reproduces all new access and
paired thinking/nonthinking tables and intervals. These compact observations
do not replace raw neural outputs for independent scoring.
