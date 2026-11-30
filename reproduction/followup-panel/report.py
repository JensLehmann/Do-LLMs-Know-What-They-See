"""Render the key tables of an analyze_np.py JSON as markdown."""
import json
import sys

d = json.load(open(sys.argv[1]))


def f(x):
    if x is None:
        return "–"
    if isinstance(x, dict):
        if x.get("est") is None:
            return "–"
        if x.get("lo") is None:
            return f"{x['est']:.3f}"
        return f"{x['est']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"
    return f"{x:.3f}"


def pr(v):
    return " ".join("–" if x is None else f"{x:.3f}" for x in v.values())


for fam, r in d.items():
    print(f"\n# {fam}\n")
    print("## Q1 known facts (K)\n")
    print("| measure | original | continued | per run |\n|---|---|---|---|")
    for k, v in r["q1_known_facts"].items():
        print(f"| {k} | {f(v['original'])} | {f(v['continued'])} | {pr(v['per_run']) if 'per_run' in v else ''} |")
    print("\n## Fresh units (N)\n")
    print("| measure | original | continued | per run |\n|---|---|---|---|")
    for k, v in r["N_means"].items():
        print(f"| {k} | {f(v['original'])} | {f(v['continued'])} | {pr(v['per_run'])} |")
    print("\n## Q2 learned units minus fresh units, continued minus original (difference-in-differences)\n")
    print("| measure | orig L−N | cont L_F0−N | DiD F0 | DiD F4 | DiD F16 | DiD F0 M64 | DiD F0 M256 | per run F0 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, v in r["q2_names_vs_drift"].items():
        print(f"| {k} | {f(v['did_F0']['original_L_minus_N'])} | {f(v['did_F0']['continued_L_minus_N'])} | "
              f"{f(v['did_F0'])} | {f(v['did_F4'])} | {f(v['did_F16'])} | {f(v['did_F0_M64'])} | "
              f"{f(v['did_F0_M256'])} | {pr(v['did_F0']['per_run'])} |")
    print("\n## L by fact frequency\n")
    print("| measure | original | F0 | F4 | F16 | F16−F0 | F16−F4 | M256−M64 | passing F16−F0 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, v in r["L_by_fact_frequency"].items():
        print(f"| {k} | {f(v['original'])} | {f(v['F0'])} | {f(v['F4'])} | {f(v['F16'])} | {f(v['F16_minus_F0'])} | "
              f"{f(v['F16_minus_F4'])} | {f(v['M256_minus_M64_F4F16'])} | {f(v.get('passing_F16_minus_F0'))} |")
    print("\n## Q4 conditional on own staged answer (closed grammar)\n")
    print("| measure | all: correct | all: incorrect | all diff | F16 correct (n) | F16 incorrect (n) | F4 correct (n) | "
          "F4 incorrect (n) | F0 correct (n) | F0 incorrect (n) | AUC all | correct-only F16−F4 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, v in r["q4_conditional_on_own_answer"].items():
        print(f"| {k} | {f(v['all_correct1'])} | {f(v['all_correct0'])} | {f(v['all_diff'])} | "
              f"{f(v['F16_correct1'])} ({v['F16_n1']}) | {f(v['F16_correct0'])} ({v['F16_n0']}) | "
              f"{f(v['F4_correct1'])} ({v['F4_n1']}) | {f(v['F4_correct0'])} ({v['F4_n0']}) | "
              f"{f(v['F0_correct1'])} ({v['F0_n1']}) | {f(v['F0_correct0'])} ({v['F0_n0']}) | {v['auc_all']} | "
              f"{f(v['correct_only_F16_minus_F4'])} |")
    print("\nStaged ratings by own first answer:")
    for k, g in r.get("q4_own_answer_groups", {}).items():
        print(f"- {k}: n={g['n']} truth(correct)={g['truth_true']} truth(false alt)={g['truth_false']} "
              f"familiarity(correct)={g['familiarity']} retro={g['retro_confidence']} F={g['by_F']}")
    print("\nMC letters (continued, L, all orders):", r["mc_letter_counts_continued"])
    print("Staged first answer equals plain answer:", r["staged_first_equals_plain"])
    print("\n## Q7 consistency\n")
    for lab, c in (r.get("q7_consistency") or {}).items():
        print(f"- {lab}: {c['same']}/{c['total']} identical responses; expected-score |diff| mean "
              f"{c['mean_expected_abs_diff']} max {c['max_expected_abs_diff']}; {c['examples'][:2]}")
