# Qwen access and native-thinking results

Read [RESULTS.md](RESULTS.md) for the findings and [summary.json](summary.json) for the selected numerical results.

This compact bundle reproduces every scientific table, pointwise interval, diagnostic count, and paired contrast in the completed statistical report from 31,072 validated observations. It contains case identifiers and randomized exposure assignments, analysis-ready observations, the exact statistical implementation, and checksum manifests. Model training and response generation belong to the study's separate experimental code and protocol.

Tested environment: Python 3.12 with NumPy 2.2.6.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

To save all regenerated tables:

```bash
python reproduce.py --output recomputed-report.json
```

The check requires an exact canonical-JSON match to the complete scientific report, including all 5,000-draw intervals. It validates each input/source checksum before computation. `cases.json` retains precisely the case fields used by the statistical implementation; response content and operational metadata are unnecessary for this reanalysis.

The tested local reanalysis produced an exact report match while emitting NumPy matrix-multiplication runtime warnings. [verification.json](verification.json) records those warnings and the matching checksum. No difference in the scientific output was observed, and the exact report-hash check remains mandatory.

The shorter access diagnostic includes the original model and all six continued-pretraining runs. The matched 4,096-token conditions include the original model and the three prespecified counting-passing runs (0, 2, 5). Their intervals are conditional on those fixed checkpoints. See **RESULTS.md** for the distinction between malformed completed responses and token-limit truncation.
