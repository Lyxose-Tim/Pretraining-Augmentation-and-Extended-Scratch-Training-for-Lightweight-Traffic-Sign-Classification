"""Compute the planned stage D contrasts from copied prediction results."""

import argparse
from collections import defaultdict
import itertools
from pathlib import Path

import numpy as np

from .revision2_analysis import ALL, FORMAL, OUTPUT, REPO, clean_index, common, run_id, summarize, write_rows
from .revision2_robust import SUITES


ORIGINAL = "results_v2/aggregate/robustness.csv"
REVISION = "results_v2/revision2/robustness_revision2.csv"
PRETRAINED = ("V100", "V101", "V110", "V111")
SCRATCH = ("V000", "V001", "V010", "V011")


def indexed():
    robust = {}
    for path in (ORIGINAL, REVISION):
        for line, row in enumerate(common.read_csv(REPO / path), 2):
            key = row["run_id"], row["condition"]
            if key in robust:
                raise ValueError(f"Duplicate robustness result: {key}")
            robust[key] = float(row["macro_f1"]), f"{path}:{line}"
    return robust


def suite_family(suite, condition):
    family, level, *_ = condition.removeprefix("in_").split("_")
    if suite == "protocol" and family in ("brightness", "contrast"):
        return "photo_in" if float(level) in (0.8, 1.2) else "photo_out"
    return family


def conditions_by_family(suite):
    groups = defaultdict(list)
    for condition in SUITES[suite]:
        groups[suite_family(suite, condition)].append(condition)
    return groups


def level_average(robust, rid, conditions):
    levels = defaultdict(list)
    sources = []
    for condition in conditions:
        family, level, *_ = condition.removeprefix("in_").split("_")
        score, source = robust[rid, condition]
        levels[family, float(level)].append(score)
        sources.append(source)
    value = float(np.mean([np.mean(scores) for scores in levels.values()]))
    return value, ";".join(sources)


def condition_stats(robust):
    scores, factorial = [], []
    for suite, conditions in SUITES.items():
        for condition in conditions:
            arms = {}
            for variant in PRETRAINED + SCRATCH:
                seeds = ALL if variant in PRETRAINED else FORMAL
                arms[variant] = {}
                for seed in seeds:
                    rid = run_id("E2_mnv3s_" + variant, seed)
                    if (rid, condition) not in robust:
                        continue
                    corrupted, corrupted_source = robust[rid, condition]
                    clean, clean_source = clean_index()[rid]
                    rd = 1 - corrupted / float(clean["macro_f1"])
                    arms[variant][seed] = (corrupted, rd, f"{corrupted_source};{clean_source}")
                observed = list(arms[variant].values())
                if not observed:
                    continue
                for idx, metric in enumerate(("macro_f1", "rd")):
                    values = np.array([item[idx] for item in observed])
                    scores.append(dict(suite=suite, condition=condition, variant=variant, metric=metric, n=len(values),
                                       seeds=";".join(map(str, arms[variant])), mean=values.mean(),
                                       sd=values.std(ddof=1) if len(values) > 1 else "",
                                       source=";".join(item[2] for item in observed)))
            paired = [seed for seed in ALL if all(seed in arms[variant] for variant in PRETRAINED)]
            if len(paired) < 2:
                continue
            for idx, metric in enumerate(("macro_f1", "rd")):
                v00, v01, v10, v11 = (np.array([arms[variant][seed][idx] for seed in paired]) for variant in PRETRAINED)
                stats = {"g": (v10 + v11 - v00 - v01) / 2,
                         "b": (v01 + v11 - v00 - v10) / 2,
                         "g_by_b": v11 + v00 - v10 - v01}
                source = ";".join(arms[variant][seed][2] for variant in PRETRAINED for seed in paired)
                for effect, differences in stats.items():
                    factorial.append(dict(suite=suite, condition=condition, effect=effect, metric=metric,
                                          **summarize(differences, paired), family="descriptive", source=source))
    write_rows("robust_suites_summary.csv", scores)
    write_rows("robust_suites_factorial.csv", factorial)


def pretraining_effect(robust):
    output = []
    for suite in SUITES:
        for family, conditions in conditions_by_family(suite).items():
            for pretrained, scratch in (("V100", "V000"), ("V111", "V011")):
                diffs = defaultdict(list)
                seeds, sources = [], []
                for seed in FORMAL:
                    a, b = (run_id("E2_mnv3s_" + variant, seed) for variant in (pretrained, scratch))
                    if not all((run, condition) in robust for run, condition in itertools.product((a, b), conditions)):
                        continue
                    a_score, a_source = level_average(robust, a, conditions)
                    b_score, b_source = level_average(robust, b, conditions)
                    a_row, a_clean_source = clean_index()[a]
                    b_row, b_clean_source = clean_index()[b]
                    ac, bc = float(a_row["macro_f1"]), float(b_row["macro_f1"])
                    diffs["macro_f1"].append(a_score - b_score)
                    diffs["clean_macro_f1"].append(ac - bc)
                    diffs["rd"].append(b_score / bc - a_score / ac)
                    seeds.append(seed)
                    sources.extend([a_source, b_source, a_clean_source, b_clean_source])
                for metric, values in diffs.items():
                    if len(values) >= 2:
                        output.append(dict(suite=suite, family=family, contrast=f"{pretrained}-{scratch}",
                                           metric=metric, **summarize(values, seeds), source=";".join(sources)))
    write_rows("robust_pretrain_effect.csv", output)


def input_vs_native(robust):
    image_groups = {row["sample_id"]: row["group"] for row in common.read_csv(OUTPUT / "test_image_sizes.csv")}
    rows = []
    for condition in SUITES["input_space"]:
        native = condition.removeprefix("in_")
        for variant in PRETRAINED + SCRATCH:
            seeds = ALL if variant in PRETRAINED else FORMAL
            by_seed, used_seeds, sources = defaultdict(list), [], []
            for seed in seeds:
                rid = run_id(f"E2_mnv3s_{variant}", seed)
                if not all((rid, key) in robust for key in (condition, native)):
                    continue
                first_score, first_source = robust[rid, condition]
                last_score, last_source = robust[rid, native]
                by_seed["all"].append(first_score - last_score)
                paths = (OUTPUT / "robust_preds" / f"{rid}__{condition}.npz",
                         (REPO / "results_v2/robust_preds" if variant in PRETRAINED else OUTPUT / "robust_preds")
                         / f"{rid}__{native}.npz")
                saved = []
                for path in paths:
                    with np.load(path) as data:
                        order = np.argsort(data["sample_id"])
                        saved.append((data["sample_id"][order], data["y_true"][order], data["y_pred"][order]))
                iid, iy, ip = saved[0]
                nid, ny, n_pred = saved[1]
                if not np.array_equal(iid, nid) or not np.array_equal(iy, ny) or set(iid) != set(image_groups):
                    raise ValueError(f"Unaligned original/native predictions for {rid}: {condition}")
                groups = np.array([image_groups[sid] for sid in iid])
                correctness = (ip == iy).astype(int) - (n_pred == ny)
                for group in ("small", "medium", "large"):
                    by_seed[group].append(float(correctness[groups == group].mean()))
                sources.extend([first_source, last_source, *(path.relative_to(REPO).as_posix() for path in paths)])
                used_seeds.append(seed)
            for group, values in by_seed.items():
                if len(used_seeds) >= 2:
                    rows.append(dict(condition=condition, native_condition=native, variant=variant,
                                     contrast="input minus native", group=group,
                                     metric="macro_f1" if group == "all" else "accuracy",
                                     **summarize(values, used_seeds), source=";".join(sources)))
    write_rows("robust_input_vs_native.csv", rows)


def cross_arch(robust):
    output = []
    groups = conditions_by_family("protocol")
    groups["H7_type"] = [condition for family in ("photo_out", "blur", "noise") for condition in groups[family]]
    for arch, (family, conditions) in itertools.product(("resnet18", "mobilenet_v2"), groups.items()):
        differences, seeds, sources = [], [], []
        for seed in FORMAL:
            a, b = f"E4_{arch}_V111_s{seed}", f"E11_{arch}_V100_s{seed}"
            if not all((run, condition) in robust for run, condition in itertools.product((a, b), conditions)):
                continue
            one, first = level_average(robust, a, conditions)
            two, last = level_average(robust, b, conditions)
            differences.append(one - two)
            seeds.append(seed)
            sources.extend([first, last])
        if len(seeds) >= 2:
            output.append(dict(arch=arch, family=family, contrast="V111-V100", metric="macro_f1",
                               **summarize(differences, seeds), source=";".join(sources)))
    write_rows("robust_cross_arch.csv", output)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    robust = indexed()
    condition_stats(robust)
    pretraining_effect(robust)
    input_vs_native(robust)
    cross_arch(robust)


if __name__ == "__main__":
    main()
