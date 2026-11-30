# Follow-up panel: known facts, fresh names and answer-first ratings

The follow-up appendix of the paper. The plan (`PLAN.md`), task packet builder (`build_packet.py`, run against the
expanded-design source tree) and runner (`pcrun.py`) were frozen before inference; the packet hash is in
`manifest.json` (`tasks_sha256`).

* `pcrun.py`: greedy single-example BF16 inference with native chat templates (Qwen: thinking disabled);
  records first-step log probabilities of permitted codes, staged follow-ups and candidate log probabilities.
* `analyze.py`: scoring (closed answer grammar, expected-category scores, verification log odds) and loading;
  `analyze_np.py`: the reported statistics (2,000 shared bootstrap draws; runs and units resampled jointly).
* `analysis.json`: all estimates for both model families; `make_tables.py` renders the appendix tables and
  `report.py` a markdown summary.
* `records-sha256.txt`: SHA-256 of the fourteen per-checkpoint response files (5,536 records each).
* `data.tar.gz`: the task packet (`packet/tasks.jsonl`, units, cases, the main-panel tasks it copies) and all fourteen response files
  (`results/{olmo,qwen}/{original,run-00..run-05}/records.jsonl`), plus the archived main-panel responses of the
  96 units (`results/{olmo,qwen}-archived-L.jsonl`) for the consistency check.

Usage (verified): extract `code.zip`, materialize the 16-relation source tree with
`python -m exposurelab.source_variant --kind mixed_qa --catalogue expanded16 --output <dir>/source`
(run inside the extracted code). Put `source/` next to the scripts in this directory, unpack
`data.tar.gz` here, and run `python analyze_np.py results/ > analysis.check.json` (requires NumPy).
Compare it with the supplied result using `cmp analysis.check.json analysis.json`. `build_packet.py` rebuilds `packet/tasks.jsonl` from `packet/main-panel-tasks.jsonl`,
`packet/study-units.jsonl` and `protocols/olmo-access-v2.json` of `code.zip` (copy it to `packet/`).
