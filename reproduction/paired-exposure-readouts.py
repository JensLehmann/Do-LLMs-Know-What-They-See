"""Run with Python 3 to reproduce the OLMo 2 7B same-fact comparison."""

import hashlib
import json
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path


def load_inputs():
    base = "supplement/data/controlled7/inputs/"
    files = {}
    with tarfile.open(Path(__file__).with_name("supplement.tar.xz"), "r|xz") as archive:
        for entry in archive:
            if entry.isfile() and entry.name.startswith(base) and entry.name.endswith(".json"):
                files[entry.name[len(base):]] = archive.extractfile(entry).read()
    manifest = json.loads(files.pop("manifest.json"))["files"]
    for name, raw in files.items():
        if hashlib.sha256(raw).hexdigest() != manifest[name]["sha256"]:
            raise ValueError(f"Unverified input {name}")
    return {name: json.loads(raw) for name, raw in files.items()}


def main():
    files = load_inputs()
    design = files["design.json"]
    units = files["units.json"]
    held_out = {i for i, u in enumerate(units) if u["split"] == "test"}
    assert len(held_out) == 1536
    observations = defaultdict(dict)
    for run, rotation in enumerate(design["rotation_schedule"]):
        folder = f"run-{run:02d}"
        indices = files[f"{folder}/indices.json"]
        cells = [design["cells"][(unit["base_cell"] + rotation) % 6] for unit in units]
        assert indices == [i for i, (_, statements) in enumerate(cells) if statements]
        likelihoods = [files[f"{folder}/likelihood-{w}.json"] for w in (0, 1)]
        ratings = [files[f"{folder}/verbal-{w}.json"] for w in (0, 1)]
        for j, i in enumerate(indices):
            if i not in held_out:
                continue
            mentions, statements = cells[i]
            # Both assertion wordings use the same plain answer-continuation score.
            assert likelihoods[0][j][2:] == likelihoods[1][j][2:]
            assertion = statistics.mean(view[j][1] for view in likelihoods)
            answer = likelihoods[0][j][3]
            familiarity = statistics.mean(score for view in ratings for score in view[j])
            pair = observations[i, mentions]
            assert statements not in pair
            pair[statements] = (assertion, answer, familiarity)

    assert len(observations) == 2 * len(held_out)
    assert all(set(pair) == {4, 16} for pair in observations.values())
    names = ("assertion_logp_per_token", "answer_logp_per_token", "familiarity")
    blocks = {
        "64": [pair for (_, m), pair in observations.items() if m == 64],
        "256": [pair for (_, m), pair in observations.items() if m == 256],
        "overall": list(observations.values()),
    }
    result = {}
    for block, pairs in blocks.items():
        estimates = {}
        for k, name in enumerate(names):
            changes = [pair[16][k] - pair[4][k] for pair in pairs]
            estimates[name] = {
                "mean_at_4": statistics.mean(p[4][k] for p in pairs),
                "mean_at_16": statistics.mean(p[16][k] for p in pairs),
                "mean_paired_change": statistics.mean(changes),
                "larger_at_16": sum(d > 0 for d in changes),
                "ties": sum(d == 0 for d in changes),
            }
        result[block] = {"pairs": len(pairs), "readouts": estimates}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
