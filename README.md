# Do LLMs Know What They Have Seen?

Research software for testing whether language-model familiarity reports track exposure to entities, entity pairs, or asserted facts.

The implementation has two parts:

* A controlled experiment adds counted synthetic exposures to an existing model, then measures factual answers, familiarity reports, likelihoods and activation readouts.
* A natural-fact experiment samples Wikidata-derived candidates and retrieves evidence from indexed training corpora. Blinded audits judge entity mentions and assertions about an explicit candidate triple. DBpedia sampling remains available for development and source comparisons.

The software supports inference on released checkpoints and additional continued training. Corpus occurrences are evidence proxies; only the controlled arm records the additional presentations actually consumed by the optimizer.

## Layout

| Directory | Purpose |
|---|---|
| `exposurelab/` | Synthetic design, prompts, packing, training, exposure ledger, evaluation and readouts |
| `natural/` | Wikidata/DBpedia sampling, corpus retrieval, historical references and annotation handling |
| `analysis/` | Measurement diagnostics, statistical utilities and bounded pilot workflows |
| `configs/` | Design configurations; confirmatory settings require study-specific validation |
| `tests/` | Unit and regression checks |
| `reproduction/` | Measurement specifications, raw responses and reanalysis scripts for the paper; see its `README.md` |

Selected statistical outputs and the compact access/thinking reanalysis data are included under `results/`. Model weights and corpus dumps are not included. Code is licensed under Apache-2.0 (`LICENSE`); data and documentation under CC BY 4.0 (`reproduction/DATA_LICENSE.md`).

## Generate and audit a design

Python 3.11 or later is sufficient for the dependency-free design tools:

```sh
python -m pip install -e .
python -m exposurelab design --config configs/pilot.json --output outputs/pilot
python -m exposurelab render --design outputs/pilot --run 0
python -m exposurelab prompts --design outputs/pilot --split validation
```

Every unit has a subject and four candidate objects. The generator controls marginal entity frequencies, balances subject–object pair frequencies, and separately varies explicit assertions of the target relation. Rendered text is audited against those assignments.

Use new output directories for revised designs. A rendered-text audit does not establish optimizer consumption: training maintains a separate ledger committed with model, optimizer, data-position and random-number state.

Training-text variants are explicit separate source trees. `exposurelab.source_variant`
supports plain question/answer, native chat, and balanced native-chat formats
without changing the default generator. See [training-format reproduction](docs/training-variants.md)
for template pinning, scope and validation requirements.

`exposurelab.dose_variant` derives a further tree from a balanced native-chat tree. In it, a
design whose name ends in `-dose16` delivers the validated schedule sixteen times in sequence:
256 co-occurrences per candidate, 1,024 mentions per name and 0, 64 or 256 statements of the
fact, over three runs.

## Training and measurement

GPU dependencies are pinned in `requirements-gpu.txt`. Use Python 3.12 and an appropriate installed PyTorch/CUDA build; that file intentionally does not replace PyTorch. Natural-reference parsing additionally uses `requirements-natural.txt`.

Optional control-text filtering uses `requirements-donor.txt` and separately pinned JSON tagger resources. These heuristic filters still require inspection of sampled sentences in their original context.

The main commands are available with `--help`:

```sh
python -m exposurelab.sources --help
python -m exposurelab.prepare --help
python -m exposurelab.alignment --help
python -m exposurelab.train --help
python -m exposurelab.train_reference --help
python -m exposurelab.evaluate --help
python -m exposurelab.extract --help
python -m exposurelab.readout --help
python -m analysis.measurement_export --help
```

Pin model and dataset revisions, preserve the emitted source checksums, align actual token/loss/update budgets, and validate attention isolation and checkpoint resumption before training. The controlled studies use OLMo 2, OLMo 3.1 and Qwen3.8. Qwen uses a separate pinned dependency profile and native-kernel qualification; see requirements-qwen.txt.

`--microbatch-packs` groups the packs already assigned to each rank; the default is one. Changing it requires runtime validation and a fresh run. It preserves update size and token weighting but can change floating-point rounding and dropout draws.

Evaluation records generated responses and label validity. It does not silently convert malformed responses into valid reports. Probe fitting and verbal calibration use separate training/validation/test units; repeated prompt rows are not independent experimental units.

Option scoring has an explicit `--option-surface-policy`: historical `bare`, `single_space`, or `bare_or_space`. The combined policy sums disjoint token-prefix probabilities and records each spelling separately; identical tokenizations are counted once and overlapping prefixes are rejected. Prefix mass is distinct from the probability of producing a complete valid response. Select the policy from format controls before inspecting substantive effects.

The reference-retention training variant adds a fixed-original-model KL loss on marked replay targets. Experimental passages retain their next-token training objective. Its source, coefficient, replay masks and token normalization must be pinned and validated separately from ordinary continued training.

Several `analysis/` modules preserve developmental pilot procedures and require their recorded policy/input files. They are not a one-command confirmatory protocol. The historical `--background-only` training path re-cuts pooled replay text. The newer `analysis.matched_entity_control` instead substitutes unrelated fictional names while preserving passage templates and repetition, checks complete retokenized passages, and keeps original replay and packed loss boundaries. `analysis.matched_name_pool` provides a bounded indexed search for rare token-length profiles. These input checks do not establish model-level control validity.

`analysis.measurement_export` uses the pilot's likelihood and activation conventions with disk-backed feature buffers. Confirmatory inputs require an exact code/input binding in a frozen analysis protocol. `analysis.refit_auc` includes supervised fitting and validation selection within each resample; its interval procedures require coverage and power assessment for the study design.

The exporter casts the runtime-loaded weights to float32 and disables TF32
for scoring, while storing activation features as float16. This computation
setting is part of the protocol binding. Historical pilot exports retain
their recorded bfloat16 computation and are not silently regenerated.

## Natural data and passage audit

```sh
python -m natural.wikidata_entities --help
python -m natural.endpoint_corpus --help
python -m natural.corpus_execution --help
python -m natural.annotation_exchange --help
```

Retrieval preserves query parameters, approximation flags, document references and missing evidence. An undetected match does not establish that a model never encountered a fact. Current Wikidata labels, descriptions and language-tagged aliases identify entities; raw API responses and revision identities support reproduction without requiring an old Wikipedia-derived identity dataset.

The production protocol is `natural.passage_protocol_v4`, with the request-bound
interface in `natural.passage_output`. Two independent initial judgments are
followed by source-grounded adjudication for categorical disagreements or
incomplete panels, plus separate agreement audits. RDF entities and predicate
direction remain fixed; paraphrases and minimal inference must preserve the
relation. Individual judgments, refusals and uncertainty remain available.
Model agreement is not an independently established accuracy estimate.

The study does not require human dataset annotation or external-source support
for inclusion. Historical Wikidata reference values can include former values;
a reference nonmatch is not automatically a false answer. Earlier quotation-based
and combined/reference-stage protocols, including optional human-review tools,
remain available to reproduce development rounds. See
[natural-data tools](natural/README.md) for details.

`natural.passage_review_ui.render` creates standalone review pages that work offline and retain progress in browser storage when available. Model judgments, selection reasons and corpus frequencies stay outside the blinded passage-review payload, so browser search cannot reveal them. Sampling probabilities are retained separately for subsequent analysis.

## Verification

With the pinned numerical-analysis and reference-parsing dependencies installed:

```sh
python -m unittest discover -s tests -v
```

Unit tests do not replace model/runtime checks, acquisition and retention measurements, annotation-protocol checks, or statistical calibration. Paper claims must reflect the observed validity limits. The executed natural study uses LLM-annotated evidence and sensitivity analyses without independently certified annotation precision.

Upstream models and datasets are downloaded separately and retain their own terms and attribution.

## Reviewer entry points

The manuscript appendix specifies the study. `protocols/qwen-access/` contains
the exact semantic items for the access/reasoning extension, including the
original 96-fictional-fact and 32-ordinary-fact diagnostic panel. Its manifest
distinguishes the full workload from the predefined smaller reasoning panel.
The completed access/thinking statistics and 31,072 analysis-ready observations are included in `results/qwen-access-thinking/`. From that directory, `python reproduce.py` regenerates every scientific table and interval and verifies its full report hash (Python 3.12, NumPy 2.2.6).

* `analysis/qwen_access_extension.py`: task construction and final-answer parsing.
* `analysis/qwen_access_runtime.py`: native Qwen generation, two-turn dependencies,
  final-output scoring and explicit truncation accounting.
* `analysis/choice_mechanism_probe.py`: original OLMo prompt interventions and scoring.
* `analysis/qwen_replication_analysis.py`: six-run controlled analysis.
* `natural/passage_output.py`: blinded annotation prompts, schema and output binding.
* `natural/annotation_exchange.py`: provider-independent annotation exchange.

Client code for the judge-model APIs is not included. Annotation prompts, schemas, validation, adjudication
logic and scoring remain available. Model weights and large hidden-state arrays
are separate research inputs; installing this code alone does not reproduce
neural inference or refit analyses without those inputs.
