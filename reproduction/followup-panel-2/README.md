# Second follow-up panel

`PLAN2.md` and the experimental packet were frozen before inference. `manifest.json`
preserves the hashes of the original builder and its task files. The distributed
`build_packet2.py` adds a `FOLLOWUP1_DIR` override for locating the first panel.
`release-manifest.json` records the release builder's hash, the frozen builder's
hash, and the hashes of the task files in `data.tar.gz`. `pcrun2.py` adds prefilled
first turns and the OLMo 2 13B few-shot completion format to the first panel's runner.

* `data.tar.gz`: `packet/tasks.jsonl` (2,464 tasks for each OLMo 3.1 32B and Qwen3.8-27B checkpoint),
  `packet/tasks-r13.jsonl` (384 tasks for each OLMo 2 13B stage), `packet/disjoint-units.jsonl`, and all raw responses
  (`results/{olmo,qwen}/{original,run-00..run-05}/`, `results/r13/{base,sft,dpo,rlvr}/`); hashes in `records-sha256.txt`.
* `analyze2.py`: scoring and statistics (2,000-draw bootstrap over runs and units); `analysis2.json`: all estimates;
  `make_tables2.py`: the appendix tables.

Usage (verified): set up the first panel as described in `../followup-panel/README.md` (scripts, `source/`, unpacked
data), unpack `data.tar.gz` here, and run
`FOLLOWUP1_DIR=<first-panel directory> python analyze2.py results/ > analysis2.check.json`.
Compare it with the supplied result using `cmp analysis2.check.json analysis2.json`.
