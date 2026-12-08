"""Read-only statistical analyses of saved predictions for post hoc revision 2."""

import argparse
import csv
from collections import defaultdict
from functools import cache
from itertools import product
import json
import os
from pathlib import Path
import sys
import types

import numpy as np
from scipy import optimize, stats as scipy_stats
from sklearn.metrics import f1_score

# The registered metric module imports the Linux lock module transitively.
# Windows can use its pure analysis functions, but cannot use the lock.
if os.name == "nt":
    sys.modules["fcntl"] = types.ModuleType("fcntl")
try:
    from . import aggregate, common, stats
finally:
    if os.name == "nt":
        del sys.modules["fcntl"]


REPO = common.ROOT
OUTPUT = REPO / "results_v2/revision2"
FORMAL = common.FORMAL_SEEDS
EXTRA = common.EXTRA_SEEDS
ALL = FORMAL + EXTRA
LABELS = list(range(43))
MAIN_RESULTS = "results_v2/aggregate/test_results.csv"
FU_RESULTS = "results_v2/followup/test_results_followup.csv"
ROBUST_SUMMARY = "results_v2/aggregate/robustness_summary.csv"
ROBUSTNESS = "results_v2/aggregate/robustness.csv"
LEVELS = ("photo_in", "photo_out", "blur", "noise")


def write_output(name, content):
    path = OUTPUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = content.encode("utf-8")
    if path.exists() and path.read_bytes() == payload:
        return
    with path.open("xb") as stream:
        stream.write(payload)


def write_rows(name, rows):
    import io

    buffer = io.StringIO(newline="")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_output(name, buffer.getvalue())


def indexed(path, key="run_id", view=None):
    entries = common.read_csv(REPO / path)
    return {
        row[key]: (row, f"{path}:{line}")
        for line, row in enumerate(entries, 2)
        if view is None or row["view"] == view
    }


@cache
def clean_index():
    return indexed(MAIN_RESULTS, view="official_full") | indexed(FU_RESULTS, view="official_full")


@cache
def predictions(run, split):
    if split == "val":
        previous = "results_v2/followup/runs" if run.startswith(("E19_", "E20_")) else "results_v2/runs"
        path = REPO / previous / run / "val_pred.npz"
    else:
        previous = "results_v2/followup/preds" if run.startswith(("E19_", "E20_")) else "results_v2/preds"
        path = REPO / previous / f"{run}__test_clean.npz"
    with np.load(path) as data:
        order = np.argsort(data["sample_id"])
        arrays = {key: data[key][order] for key in ("y_true", "y_pred", "sample_id")}
    expected = 6600 if split == "val" else 12630
    if len(arrays["sample_id"]) != expected or len(np.unique(arrays["sample_id"])) != expected:
        raise ValueError(f"Expected {expected} unique sample IDs: {path}")
    return arrays, path.relative_to(REPO).as_posix()


def selfcheck():
    rows = []
    for run in ("E2_mnv3s_V111_s42", "E19_mnv3s_V111x3_s42"):
        values, path = predictions(run, "test")
        _, actual = aggregate.metrics(values["y_true"], values["y_pred"], LABELS)
        expected_row, source = clean_index()[run]
        expected = float(expected_row["macro_f1"])
        if abs(actual - expected) > 1e-12:
            raise RuntimeError(f"Revision 2 macro-F1 self-check failed: {run}: {actual} vs {expected}")
        rows.append(dict(run_id=run, computed=actual, recorded=expected, abs_delta=abs(actual - expected),
                         prediction_source=path, recorded_source=source))
    write_rows("stage_A_selfcheck.csv", rows)
    print("Revision 2 stage A macro-F1 self-check passed for both runs", flush=True)


def run_id(arm, seed):
    if seed in EXTRA and arm.startswith("E2_"):
        exp = "E16" if arm.endswith(("V100", "V101", "V110", "V111")) else "E21"
        arm = arm.replace("E2", exp, 1)
    if seed in EXTRA and arm == "E3_mnv3s_V011x3":
        arm = arm.replace("E3", "E20", 1)
    return f"{arm}_s{seed}"


def contrast_specs():
    out = {name: (weights, FORMAL if name in ("H1", "H2") else ALL, metric)
           for name, _, _, weights, metric in stats.definitions()}
    out.update({
        "FU1": ({"E19_mnv3s_V100x3": 1, "E3_mnv3s_V000x3": -1}, FORMAL, "macro_f1"),
        "FU2": ({"E19_mnv3s_V111x3": 1, "E3_mnv3s_V011x3": -1}, FORMAL, "macro_f1"),
        "FU3": ({"E19_mnv3s_V100x3": 1, "E3_mnv3s_V000x3": -1,
                 "E19_mnv3s_V111x3": -1, "E3_mnv3s_V011x3": 1}, FORMAL, "macro_f1"),
        "FU4": ({"E2_mnv3s_V111": 1, "E3_mnv3s_V011x3": -1}, ALL, "macro_f1"),
    })
    return out


def factorial_specs():
    specs = {}
    variants = ["".join(bits) for bits in product("01", repeat=3)]
    factors = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
    for axes in factors:
        name = "\u00d7".join("pgb"[axis] for axis in axes)
        specs[name] = {
            f"E2_mnv3s_V{variant}": np.prod([1 if variant[axis] == "1" else -1 for axis in axes])
            / 2 ** (3 - len(axes))
            for variant in variants
        }
    for layer in "01":
        for axes, name in [((1,), "g"), ((2,), "b"), ((1, 2), "g\u00d7b")]:
            specs[f"{name}|p={layer}"] = {
                arm: weight * 2 for arm, weight in specs[name].items() if arm[-3] == layer
            }
    return specs


@cache
def score(run, split, metric):
    if split == "test" and metric == "macro_f1":
        row, source = clean_index()[run]
        return float(row[metric]), source
    if split == "test" and metric == "mF1_out":
        row, source = robust_index()[run]
        return float(row[metric]), source
    values, source = predictions(run, split)
    _, macro_f1 = aggregate.metrics(values["y_true"], values["y_pred"], LABELS)
    return macro_f1, source


@cache
def robust_index():
    return indexed(ROBUST_SUMMARY)


def paired(spec, split="test"):
    weights, seeds, metric = spec
    positive, negative, sources = [], [], []
    for seed in seeds:
        terms = [(weight, *score(run_id(arm, seed), split, metric)) for arm, weight in weights.items()]
        positive.append(sum(weight * value for weight, value, _ in terms if weight > 0))
        negative.append(sum(-weight * value for weight, value, _ in terms if weight < 0))
        sources.extend(source for _, _, source in terms)
    return np.array(positive), np.array(negative), ";".join(dict.fromkeys(sources))


def summarize(values, seeds):
    result = stats.seed_test(values)
    return dict(n=result["n"], seeds=";".join(map(str, seeds)), per_seed_values=result["diffs"],
                df=result["df"], mean=result["mean_diff"], sd=result["sd_diff"],
                ci_low=result["ci_low"], ci_high=result["ci_high"], p_unadj=result["p_raw"],
                mean_pp=result["mean_diff"] * 100, ci_low_pp=result["ci_low"] * 100,
                ci_high_pp=result["ci_high"] * 100)


def factorial_and_validation():
    main = contrast_specs()
    factorial = factorial_specs()
    rows = []
    for name, weights in factorial.items():
        pos, neg, source = paired((weights, FORMAL, "macro_f1"))
        rows.append(dict(effect=name, **summarize(pos - neg, FORMAL), view="official_full",
                         metric="macro_f1", seed_basis="formal5", family="descriptive",
                         source=source))
    write_rows("factorial_effects.csv", rows)

    comparisons = {key: spec for key, spec in main.items() if key != "H7"}
    comparisons.update({key: (weights, FORMAL, "macro_f1") for key, weights in factorial.items() if "|" not in key})
    rows = []
    for name, spec in comparisons.items():
        val_pos, val_neg, val_source = paired(spec, "val")
        test_pos, test_neg, test_source = paired(spec)
        test_mean = float((test_pos - test_neg).mean())
        result = summarize(val_pos - val_neg, spec[1])
        rows.append(dict(contrast=name, **result, test_mean=test_mean, test_mean_pp=test_mean * 100,
                         direction_agrees=bool(np.sign(result["mean"]) == np.sign(test_mean)),
                         metric="macro_f1", val_source=val_source, test_source=test_source))
    for prefix in ("E3", "E19", "E20"):
        folder = REPO / ("results_v2/runs" if prefix == "E3" else "results_v2/followup/runs")
        for path in sorted(folder.glob(f"{prefix}_*/summary.json")):
            summary = json.loads(path.read_text(encoding="utf-8"))
            best = summary["best_val_epoch"]
            rows.append(dict(contrast="best_val_epoch", run_id=summary["run_id"], best_val_epoch=best,
                             final_epoch=summary["epochs_done"],
                             epochs_after_best=summary["epochs_done"] - best,
                             val_source=path.relative_to(REPO).as_posix()))
    write_rows("val_sensitivity.csv", rows)


def mde_for_sd(sd, n, target_power=0.8):
    def power(effect_in_sd):
        threshold = scipy_stats.t.ppf(0.975, n - 1)
        noncentrality = effect_in_sd * np.sqrt(n)
        return (scipy_stats.nct.sf(threshold, n - 1, -noncentrality)
                + scipy_stats.nct.sf(threshold, n - 1, noncentrality))

    return float(sd * optimize.brentq(lambda effect: power(effect) - target_power, 0, 50))


def seed_analyses():
    specs = contrast_specs()
    btsc = ({"E13_btsc_mnv3s_V111": 1, "E13_btsc_mnv3s_V100": -1}, FORMAL, "macro_f1")
    mde_rows, per_seed_rows, pairing_rows, exact_rows = [], [], [], []
    for name, spec in (specs | {"BT_AB": btsc}).items():
        pos, neg, source = paired(spec)
        seeds = spec[1]
        diffs = pos - neg
        sd = float(diffs.std(ddof=1))
        mde = mde_for_sd(sd, len(seeds))
        required_n = ""
        if name == "BT_AB":
            high_n = 2
            while mde_for_sd(sd, high_n) > 0.006:
                high_n *= 2
            low_n = 2
            while low_n < high_n:
                mid = (low_n + high_n) // 2
                if mde_for_sd(sd, mid) <= 0.006:
                    high_n = mid
                else:
                    low_n = mid + 1
            required_n = low_n
        mde_rows.append(dict(contrast=name, n=len(seeds), sd_diff=sd, mde=mde, mde_pp=100 * mde,
                             power=0.8, alpha=0.05, seeds_for_0_6pp=required_n, source=source))
        if name == "BT_AB":
            continue
        variance_sum = pos.var(ddof=1) + neg.var(ddof=1)
        corr = float(np.corrcoef(pos, neg)[0, 1]) if pos.std() and neg.std() else None
        pairing_rows.append(dict(contrast=name, n=len(seeds), seed_correlation=corr,
                                 paired_variance=sd**2, unpaired_variance=variance_sum,
                                 variance_ratio=sd**2 / variance_sum if variance_sum else None, source=source))
        signs = np.array(list(product((-1, 1), repeat=len(seeds))))
        observed = abs(diffs.sum())
        randomized = np.abs((signs * diffs).sum(axis=1))
        p_value = float(np.mean((randomized >= observed) | np.isclose(randomized, observed, rtol=0, atol=1e-15)))
        exact_rows.append(dict(contrast=name, n=len(seeds), flips=len(signs), p_sign_flip=p_value, source=source))
        if name.startswith("FU"):
            for seed, diff in zip(seeds, diffs):
                per_seed_rows.append(dict(contrast=name, scope="per_seed", seed=seed, difference=diff,
                                          difference_pp=100 * diff, source=paired((spec[0], (seed,), spec[2]))[2]))
            if name == "FU4":
                extra_pos, extra_neg, extra_source = paired((spec[0], EXTRA, spec[2]))
                per_seed_rows.append(dict(contrast=name, scope="extension_only",
                                          **summarize(extra_pos - extra_neg, EXTRA), source=extra_source))
    write_rows("mde.csv", mde_rows)
    write_rows("fu_per_seed.csv", per_seed_rows)
    write_rows("pairing_efficiency.csv", pairing_rows)
    return exact_rows


def bootstrap(exact):
    specs = {key: spec for key, spec in contrast_specs().items() if key != "H7"}
    reference, _ = predictions("E2_mnv3s_V111_s42", "test")
    runs = {}
    for weights, seeds, _ in specs.values():
        for arm, seed in product(weights, seeds):
            run = run_id(arm, seed)
            values, path = predictions(run, "test")
            if any(not np.array_equal(reference[key], values[key]) for key in ("sample_id", "y_true")):
                raise ValueError(f"Unaligned predictions: {path}")
            runs[run] = values
    replicates = {name: [] for name in specs}
    seed_sequence = np.random.SeedSequence(common.ANALYSIS_SEED)
    image_rng, seed_rng = map(np.random.default_rng, seed_sequence.spawn(2))
    draws = 10_000
    for start in range(0, draws, 100):
        n_draws = min(100, draws - start)
        # Use the same resampled seed positions for every equal-sized contrast.
        sampled_seeds = {n: seed_rng.integers(n, size=(n_draws, n)) for n in (5, 10)}
        image_indices = image_rng.integers(len(reference["y_true"]),
                                          size=(n_draws, len(reference["y_true"])), dtype=np.int32)
        by_run = {run: aggregate.bootstrap(values, LABELS, image_indices) for run, values in runs.items()}
        for name, (weights, seeds, _) in specs.items():
            scores = np.stack([sum(w * by_run[run_id(arm, seed)] for arm, w in weights.items())
                               for seed in seeds], axis=1)
            replicates[name].extend(np.take_along_axis(scores, sampled_seeds[len(seeds)], axis=1).mean(axis=1))
        if (start + n_draws) % 1000 == 0:
            print(f"Two-level bootstrap: {start + n_draws}/{draws}", flush=True)
    for row in exact:
        name = row["contrast"]
        if name not in replicates:
            continue
        low, high = np.quantile(replicates[name], [0.025, 0.975])
        weights, seeds, _ = specs[name]
        row.update(draws=draws, ci_low=low, ci_high=high, ci_low_pp=low*100, ci_high_pp=high*100,
                   resampling="paired seeds and aligned images; official test track IDs unavailable",
                   prediction_source=";".join(predictions(run_id(arm, seed), "test")[1]
                                              for arm, seed in product(weights, seeds)))
    write_rows("bootstrap_ci.csv", exact)


def robustness_decomposition():
    raw = defaultdict(list)
    for line, row in enumerate(common.read_csv(REPO / ROBUSTNESS), 2):
        family, level = row["family"], float(row["level"])
        group = family if family in ("blur", "noise") else ("photo_in" if row["in_range"] == "1" else "photo_out")
        raw[(row["run_id"], group, family, level)].append((float(row["macro_f1"]), line))
    by_level = {}
    by_family = defaultdict(list)
    for (run, group, family, level), values in raw.items():
        if len(values) != (2 if family == "noise" else 1):
            raise ValueError(f"Incomplete noise-seed/level values for {run}: {family} {level}")
        mean = float(np.mean([value for value, _ in values]))
        lines = [line for _, line in values]
        by_level[(run, group, f"{family}_{level}")] = (mean, lines)
        by_family[(run, group)].append((mean, lines))
    family_values = {(run, group, ""): (float(np.mean([v for v, _ in levels])),
                                       [line for _, lines in levels for line in lines])
                     for (run, group), levels in by_family.items()}

    def measure(run, group, level=""):
        clean, source = score(run, "test", "macro_f1")
        if group == "clean":
            return clean, None, source
        if group == "equal_weight_out":
            items = [family_values[run, item, ""] for item in ("photo_out", "blur", "noise")]
            value = float(np.mean([item[0] for item in items]))
            lines = [line for item in items for line in item[1]]
        else:
            value, lines = (by_level if level else family_values)[run, group, level]
        return value, 1 - value / clean, f"{source};{ROBUSTNESS}:{','.join(map(str, sorted(lines)))}"

    def paired_row(group, level=""):
        detail = [measure(run_id(f"E2_mnv3s_V{variant}", seed), group, level)
                  for seed in ALL for variant in ("111", "100")]
        source = ";".join(dict.fromkeys(row[2] for row in detail))
        for i, metric in enumerate(("macro_f1", "rd")):
            if detail[0][i] is not None:
                diffs = [a[i] - b[i] for a, b in zip(detail[::2], detail[1::2])]
                yield dict(family=group, level=level, contrast="V111-V100", metric=metric,
                           **summarize(diffs, ALL), source=source)

    run_rows = []
    for run, group, level in sorted(family_values.keys() | by_level.keys()):
        macro_f1, rd, source = measure(run, group, level)
        run_rows.append(dict(run_id=run, family=group, level=level, macro_f1=macro_f1, rd=rd, source=source))
    write_rows("robust_by_run.csv", run_rows)

    write_rows("robust_by_family.csv", [row for family in (*LEVELS, "clean", "equal_weight_out")
                                       for row in paired_row(family)])
    groups = sorted({(group, level) for _, group, level in by_level})
    write_rows("robust_by_level.csv", [row for group, level in groups for row in paired_row(group, level)])
    factorial_rows, regression_rows = [], []
    for group in LEVELS:
        factorial = factorial_specs()
        for effect in ("g", "b", "g\u00d7b"):
            weights = factorial[f"{effect}|p=1"]
            detail = [[(weight, *measure(run_id(arm, seed), group)) for arm, weight in weights.items()]
                      for seed in ALL]
            for pos, metric in [(1, "macro_f1"), (2, "rd")]:
                diffs = [sum(row[0] * row[pos] for row in terms) for terms in detail]
                source = ";".join(dict.fromkeys(row[3] for terms in detail for row in terms))
                factorial_rows.append(dict(family=group, effect=effect, metric=metric,
                                           **summarize(diffs, ALL), source=source))
        groups = defaultdict(list)
        for arm in ("V100", "V101", "V110", "V111"):
            for seed in ALL:
                run = run_id(f"E2_mnv3s_{arm}", seed)
                groups[arm].append((score(run, "test", "macro_f1")[0], *measure(run, group)))
        fitting = [item for rows in groups.values() for item in rows]
        slope, intercept = np.linalg.lstsq([[r[0], 1] for r in fitting], [r[1] for r in fitting], rcond=None)[0]
        fit_source = ";".join(dict.fromkeys(r[3] for r in fitting))
        for arch in ("resnet18", "mobilenet_v2", "efficientnet_b0", "shufflenet_v2_x1_0"):
            for seed in FORMAL:
                run = run_id(f"E4_{arch}_V111", seed)
                groups[arch].append((score(run, "test", "macro_f1")[0], *measure(run, group)))
        for arm, rows in groups.items():
            residual = np.array([row[1] - (slope * row[0] + intercept) for row in rows])
            regression_rows.append(dict(family=group, arm=arm, fit_member=arm.startswith("V"), n=len(rows),
                                        slope=slope, intercept=intercept, residual_mean=residual.mean(),
                                        residual_sd=residual.std(ddof=1), fit_source=fit_source,
                                        source=";".join(row[3] for row in rows)))
    write_rows("robust_factorial_by_family.csv", factorial_rows)
    write_rows("robust_regression.csv", regression_rows)


def corruption_errors():
    confusions, drops = [], []
    for condition in ("blur_1.5", "noise_0.05_seed11"):
        frequencies = defaultdict(int)
        images_by_pair = defaultdict(set)
        error_frequency = defaultdict(int)
        class_changes = []
        sources = []
        for seed in ALL:
            run = run_id("E2_mnv3s_V111", seed)
            clean, clean_source = predictions(run, "test")
            rel = f"results_v2/robust_preds/{run}__{condition}.npz"
            with np.load(REPO / rel) as data:
                order = np.argsort(data["sample_id"])
                ids, truth, labels = (data[column][order] for column in ("sample_id", "y_true", "y_pred"))
            if not np.array_equal(ids, clean["sample_id"]) or not np.array_equal(truth, clean["y_true"]):
                raise ValueError(f"Corruption prediction alignment mismatch: {rel}")
            sources.extend([clean_source, rel])
            correct_to_wrong = (truth == clean["y_pred"]) & (truth != labels)
            for image, actual, label in zip(ids[correct_to_wrong], truth[correct_to_wrong], labels[correct_to_wrong]):
                pair = (int(actual), int(label))
                frequencies[pair] += 1
                images_by_pair[pair].add(str(image))
                error_frequency[str(image)] += 1
            before = f1_score(truth, clean["y_pred"], labels=LABELS, average=None, zero_division=0)
            after = f1_score(truth, labels, labels=LABELS, average=None, zero_division=0)
            class_changes.append(before - after)
        source = ";".join(sources)
        for threshold in (1, 6):
            confusions.append(dict(condition=condition, statistic="distinct_images", min_failed_seeds=threshold,
                                   distinct_images=sum(count >= threshold for count in error_frequency.values()),
                                   source=source))
        ordered = sorted(frequencies, key=lambda pair: (-frequencies[pair], pair))
        for rank, pair in enumerate(ordered[:10], 1):
            confusions.append(dict(condition=condition, statistic="direction", rank=rank, true_class=pair[0],
                                   predicted_class=pair[1], seed_image_count=frequencies[pair],
                                   distinct_images=len(images_by_pair[pair]),
                                   also_top_clean_error=pair in {(3, 5), (22, 25), (11, 30)}, source=source))
        average = np.mean(class_changes, axis=0)
        for rank, label in enumerate(np.argsort(-average, kind="stable"), 1):
            drops.append(dict(condition=condition, rank=rank, class_id=label, f1_drop=average[label],
                              f1_drop_pp=100 * average[label], source=source))
    write_rows("corruption_confusions.csv", confusions)
    write_rows("corruption_class_drop.csv", drops)


def tsrd_common_classes():
    manifest_path = "data/manifests_v2/tsrd_test.csv"
    duplicate_path = "results_v2/followup/tsrd_dup_ids.txt"
    manifest = common.read_csv(REPO / manifest_path)
    duplicates = set((REPO / duplicate_path).read_text(encoding="utf-8").splitlines())
    labels = {row["sample_id"]: int(row["label"]) for row in manifest}
    if len(labels) != 1994 or len(duplicates) != 224 or not duplicates <= labels.keys():
        raise ValueError("TSRD manifest or exact duplicate set differs from the recorded dataset")
    common_classes = sorted({label for sid, label in labels.items() if sid not in duplicates})
    absent_classes = sorted(set(labels.values()) - set(common_classes))
    if len(common_classes) != 50 or len(absent_classes) != 4:
        raise ValueError("Expected 50 common and four full-only test classes")
    rows = [
        dict(record_type="full_only_class", class_id=label, class_name="",
             n=sum(value == label for value in labels.values()),
             source=f"{manifest_path};{duplicate_path}")
        for label in absent_classes
    ]
    scores = {}
    for arm in ("E17_tsrd_mnv3s_V100", "E17_tsrd_mnv3s_V111", "E17_tsrd_resnet18_V111"):
        for seed in FORMAL:
            run = run_id(arm, seed)
            rel = f"results_v2/preds/{run}__test_clean.npz"
            with np.load(REPO / rel) as data:
                ids, truth, labels_pred = (data[key] for key in ("sample_id", "y_true", "y_pred"))
            if dict(zip(ids, truth)) != labels:
                raise ValueError(f"TSRD manifest mismatch: {rel}")
            for view in ("official_full", "dedup"):
                keep = np.ones(len(ids), dtype=bool) if view == "official_full" else ~np.isin(ids, sorted(duplicates))
                _, score_value = aggregate.metrics(truth[keep], labels_pred[keep], common_classes)
                scores[arm, seed, view] = score_value
                rows.append(dict(record_type="run", arm=arm, seed=seed, view=view, n=int(keep.sum()),
                                 labels=";".join(map(str, common_classes)), macro_f1=score_value, source=rel))
    tests = (("T1", "E17_tsrd_mnv3s_V111", "E17_tsrd_mnv3s_V100"),
             ("T2", "E17_tsrd_resnet18_V111", "E17_tsrd_mnv3s_V111"))
    for test, first, second in tests:
        for view in ("official_full", "dedup"):
            changes = [scores[first, seed, view] - scores[second, seed, view] for seed in FORMAL]
            rows.append(dict(record_type="contrast", contrast=test, arm=f"{first} - {second}", view=view,
                             **summarize(changes, FORMAL), source="preceding run rows in tsrd_common_class.csv"))
    write_rows("tsrd_common_class.csv", rows)


def documentation():
    families = defaultdict(list)
    files = ["results_v2/aggregate/contrasts.csv", "results_v2/followup/contrasts_followup.csv"]
    for path in files:
        for line, row in enumerate(common.read_csv(REPO / path), 2):
            if row["view"] != "official_full" or row["metric"] not in ("macro_f1", "mF1_out"):
                continue
            if row["family"] == "exploratory":
                continue
            if row["contrast_id"].startswith("D") and row["family"] == "followup":
                key = "followup_descriptive"
            else:
                key = row["family"]
            families[key].append(dict(contrast=row["contrast_id"], definition=row["definition"],
                                      p_type="Holm" if row["p_holm"] else "unadjusted" if row["p_raw"] else "none",
                                      source=f"{path}:{line}"))
    rv = {
        "RV1": "g-by-b interaction with pretraining minus g-by-b interaction without pretraining",
        "RV2": "g-by-b interaction without pretraining",
        "RV3": "E19 V100x3 minus selected V000x3",
        "RV4": "E19 V111x3 minus selected V011x3",
        "RV5": "blur RD: V111 minus V100",
        "RV6": "noise RD: V111 minus V100",
    }
    families["RV"] = [dict(contrast=key, definition=value, p_type="Holm", source="docs/exp_plan/09_revision2_astra_prompt.md")
                      for key, value in rv.items()]
    rows = []
    for family, members in families.items():
        m = sum(member["p_type"] == "Holm" for member in members)
        rows.extend(dict(family=family, m=m, **member) for member in members)
    write_rows("holm_families.csv", rows)

    runs_path = "results_v2/aggregate/runs.csv"
    ledger = []
    counts = defaultdict(int)
    for line, row in enumerate(common.read_csv(REPO / runs_path), 2):
        if row["dataset"] != "gtsrb":
            continue
        include = row["status"] == "SUCCEEDED" and row["is_pilot"] == "0" and row["label_shuffle"] == "False"
        counts[row["exp_id"]] += include
        reason = "" if include else "pilot" if row["is_pilot"] == "1" else "label shuffle control or unsuccessful"
        ledger.append(dict(kind="run", exp_id=row["exp_id"], run_id=row["run_id"], status=row["status"],
                           counted=int(include), exclusion_reason=reason, source=f"{runs_path}:{line}"))
    for path in sorted((REPO / "results_v2/followup/runs").glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["config"]["dataset"] != "gtsrb":
            continue
        include = summary["status"] == "SUCCEEDED"
        counts[summary["exp_id"]] += include
        ledger.append(dict(kind="run", exp_id=summary["exp_id"], run_id=summary["run_id"], status=summary["status"],
                           counted=int(include), source=path.relative_to(REPO).as_posix()))
    ledger.extend(dict(kind="subtotal", exp_id=exp, counted=count) for exp, count in sorted(counts.items()))
    total = sum(counts.values())
    ledger.append(dict(kind="total", counted=total, expected=188, difference=total-188,
                       exclusion_reason="formal successfully trained GTSRB models; pilot and label-shuffle excluded"))
    write_rows("run_ledger.csv", ledger)
    write_output(
        "timing_boundary.md",
        """# Registered timing boundary

- The registered eager GPU input is allocated on CUDA before timing
  (`v2/efficiency.py:93`); CPU input is already a tensor. No resizing,
  normalization, host-to-device input transfer, or CPU output transfer is
  included in the eager timing.
- `latency()` performs 100 untimed forwards; each timed GPU forward synchronizes
  immediately before and after it (`v2/efficiency.py:38`).
  Throughput synchronizes around blocks of 50 forwards after untimed warmups
  (`v2/efficiency.py:53`).
- Follow-up creates the fixed device tensor before timing
  (`v2/followup.py:335`). CUDA ORT pre-binds device input/output buffers
  (`v2/followup.py:254`). Compile creation plus the first three forwards and
  synchronization are outside `latency()` (`v2/followup.py:350`); the
  subsequent 100 untimed warmup calls also exclude setup or graph capture
  occurring in those calls from the reported timing.
""",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("selfcheck", "core", "bootstrap", "additional"))
    step = parser.parse_args().step
    selfcheck()
    if step == "core":
        factorial_and_validation()
        seed_analyses()
        robustness_decomposition()
    elif step == "bootstrap":
        bootstrap(seed_analyses())
    elif step == "additional":
        corruption_errors()
        tsrd_common_classes()
        documentation()


if __name__ == "__main__":
    main()
