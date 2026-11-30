"""Practice-item check of the robust-access arm (post hoc): were the trained MC and verification
exchanges learned? usage: python analyze_probe.py <results root> > probe.json"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    out = {}
    for fam in ("olmo", "qwen"):
        for run in ("00", "01"):
            tasks_path = root / fam / "probe" / f"tasks-P-run{run}.jsonl"
            if not tasks_path.exists():
                continue
            tasks = {json.loads(l)["task_id"]: json.loads(l) for l in open(tasks_path)}
            stat = defaultdict(list)
            for f in sorted((root / fam / "probe" / f"run-{run}").glob("shard-*/records.jsonl")):
                for line in open(f):
                    r = json.loads(line)
                    t = tasks[r["task_id"]]
                    resp = r["response"].strip().rstrip(".")
                    if t["family"].startswith("mc"):
                        stat[t["family"] + "_acc"].append(int(resp == t["correct_code"]))
                        stat["mc_letter_D"].append(int(resp == "D"))
                    else:
                        key = t["family"] + ("_target" if t["is_target"] else "_false") + "_yes"
                        stat[key].append(int(resp == "Yes"))
            out[f"{fam}-run-{run}"] = {k: {"mean": round(sum(v) / len(v), 4), "n": len(v)}
                                       for k, v in sorted(stat.items())}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
