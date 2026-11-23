# Reviewer guide

The manuscript and its appendix are the specification of the reported studies.
This checkout contains source, tests, exact access-diagnostic items and selected
full-precision statistical outputs. It contains no model weights.

| Paper component | Start here |
|---|---|
| Independent name/fact exposure | `exposurelab/design.py`, `analysis/expanded_design.py`, `exposurelab/source_variant.py` |
| Sixteen-fold exposure schedule | `exposurelab/dose_variant.py`, `tests/test_dose_variant.py` |
| Controlled training and consumption | `exposurelab/train_reference.py`, `exposurelab/qwen_train_reference.py`, `exposurelab/qwen_packing.py` |
| OLMo controlled analysis | `analysis/expanded_report.py`, `analysis/expanded_statistics.py`, `analysis/expanded_scoring.py` |
| Six-run Qwen replication | `analysis/qwen_replication_analysis.py`, `analysis/qwen_behavior.py`, `results/controlled-qwen-statistics.json` |
| Completed access/thinking reanalysis | `results/qwen-access-thinking/README.md`, `results/qwen-access-thinking/reproduce.py` |
| Access interventions and reasoning | `analysis/qwen_access_extension.py`, `analysis/qwen_access_runtime.py`, `analysis/qwen_access_content.py`, `protocols/qwen-access/` |
| Original OLMo access diagnostic | `analysis/choice_mechanism_probe.py`, `analysis/choice_mechanism_report.py`, `protocols/olmo-access-v2.json` |
| Natural corpus evidence and annotation | `natural/passage_protocol_v4.py`, `natural/passage_output.py`, `natural/passage_jury.py` |
| Natural representations and baselines | `analysis/natural_models.py`, `analysis/cross_natural_report.py`, `analysis/review_natural_baselines.py` |

## What can be checked from this checkout?

The test suite checks design invariants, parsing, scoring, missing-response
handling, statistical utilities and artifact contracts. The exact diagnostic
prompts and the predefined analysis protocol are included. The files under
`results/` are frozen statistical outputs, not substitutes for raw data or
independent neural-model evaluation. They preserve incomplete tests and
missing-response counts.

Full statistical reanalysis needs the corresponding recorded observations and,
for independent probe refits, hidden-state features. Training and inference
additionally need the pinned models and replay datasets. Those large inputs
are separate from this code checkout; the accompanying coverage information
must identify which ones are supplied. Do not treat a missing data file as a
completed reproduction. The complete access/thinking statistical reanalysis is included in
`results/qwen-access-thinking/`, with 31,072 validated observations, exact
statistical code and input/output checksum verification. It does not regenerate
neural outputs or independently rescore raw reasoning transcripts.

## Environment

Use Python 3.12. `requirements-analysis.txt` supplies numerical analysis packages;
`requirements-natural.txt` adds the optional wikitext parser. The OLMo and Qwen
GPU environments are distinct: see `requirements-gpu.txt` and
`requirements-qwen.txt`. Qwen's fixed native-kernel policy also requires its
recorded runtime and device qualification. Tests needing absent optional
dependencies report explicit skips.

```sh
python -m pip install -e . -r requirements-analysis.txt -r requirements-natural.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

The current passage-annotation protocol is the request-bound v4 interface.
`natural/annotation_exchange.py` exports its prompts and schema and imports
responses from a chosen inference client. Earlier utility modules are not
alternative specifications of the paper's final method.
