"""Reconcile copied phase outputs and build the revision 2 audit reports locally."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import statistics

from .revision2_analysis import ALL, FORMAL, OUTPUT, REPO, clean_index, common, factorial_specs, run_id, summarize, write_rows
from .revision2_robust import SUITES, get_run_ids
from . import stats


A_FILES = (
    "stage_A_selfcheck.csv", "factorial_effects.csv", "val_sensitivity.csv", "bootstrap_ci.csv",
    "mde.csv", "fu_per_seed.csv", "pairing_efficiency.csv", "robust_by_family.csv", "robust_by_level.csv", "robust_by_run.csv",
    "robust_factorial_by_family.csv", "robust_regression.csv", "test_image_sizes.csv", "robust_by_size.csv",
    "corruption_confusions.csv", "corruption_class_drop.csv", "qualitative/selection.csv", "tsrd_common_class.csv",
    "near_dup_audit.csv", "near_dup_rescored.csv", "holm_families.csv", "run_ledger.csv", "timing_boundary.md",
)
D_FILES = (
    "stage_D_selfcheck.csv", "robustness_revision2.csv", "robust_suites_summary.csv", "robust_suites_factorial.csv",
    "robust_pretrain_effect.csv", "robust_input_vs_native.csv", "robust_cross_arch.csv",
)
E_TABLES = {
    "runtime_profile.csv": 10, "runtime_batch_sweep.csv": 135, "runtime_cpu_threads.csv": 24,
    "runtime_sessions.csv": 60, "runtime_end2end.csv": 4, "runtime_fidelity.csv": 5,
    "runtime_resolution.csv": 12,
}


def stage_files(files):
    for file in files:
        if not (OUTPUT / file).is_file():
            raise FileNotFoundError(f"Stage output missing: {file}")
    return [f"results_v2/revision2/{file}" for file in files]


def read_json(file):
    return json.loads((OUTPUT / file).read_text(encoding="utf-8-sig"))


def runtime_sessions(rows):
    sessions = sorted({row["session_started_utc"] for row in rows})
    if len(sessions) != 3 or any((datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() < 7200
                                for a, b in zip(sessions, sessions[1:])):
        raise RuntimeError("E4 session separation not satisfied")
    groups = defaultdict(list)
    for line, row in enumerate(rows, 2):
        groups[row["arch"], row["variant"]].append((row, line))
    result = []
    for (arch, variant), values in groups.items():
        if len(values) != 3:
            raise RuntimeError(f"Missing E4 session: {arch} {variant}")
        batch = [float(row["batch_ms"]) for row, _ in values]
        snapshots = [json.loads(row["before"])["gpu"].split(",") for row, _ in values]
        clocks = [item[0].strip() for item in snapshots]
        states = [item[-1].strip() for item in snapshots]
        result.append(dict(arch=arch, variant=variant, median_ms=statistics.median(batch),
                           range_ms=max(batch) - min(batch), per_session_ms=";".join(map(repr, batch)),
                           sm_clocks_mhz=";".join(clocks), pstates=";".join(states),
                           drift_explained="unknown",
                           source="runtime_sessions.csv:" + ",".join(str(line) for _, line in values)))
    write_rows("runtime_session_summary.csv", result)
    return sessions


def p0_summary():
    freeze = read_json("REVISION2_PLAN_FROZEN.json")
    execution = read_json("execution_environment.json")
    inventory = common.read_csv(OUTPUT / "checkpoint_inventory.csv")
    missing = [row["run_id"] for row in inventory if row["status"] != "OK"]
    if len(inventory) != 70:
        raise RuntimeError("The phase D inventory is incomplete")
    a_files = stage_files(A_FILES)
    a_checks = common.read_csv(OUTPUT / "stage_A_selfcheck.csv")
    if len(a_checks) != 2 or any(float(row["abs_delta"]) > 1e-12 for row in a_checks):
        raise RuntimeError("A self-check did not pass")
    images = sorted((OUTPUT / "qualitative").glob("*.png"))
    if len(images) != 14:
        raise RuntimeError("A9 must include 7 conditions and two resolutions per condition")
    archive_examples = sorted((OUTPUT / "near_dup_examples").glob("*"))
    a_files.extend(file.relative_to(REPO).as_posix() for file in images + archive_examples)
    if len(common.read_csv(OUTPUT / "test_image_sizes.csv")) != 12630:
        raise RuntimeError("Stage A test image metadata is incomplete")
    d_files = stage_files(D_FILES)
    d_check = common.read_csv(OUTPUT / "stage_D_selfcheck.csv")
    if len(d_check) != 2 or any(row["status"] != "PASS" or float(row["abs_delta"]) > 1e-9 for row in d_check):
        raise RuntimeError("D0 self-check did not pass")
    d_rows = common.read_csv(OUTPUT / "robustness_revision2.csv")
    expected = {(run, suite, condition) for suite, conditions in SUITES.items()
                for run in get_run_ids(suite) if run not in missing for condition in conditions}
    observed = {(row["run_id"], row["suite"], row["condition"]) for row in d_rows if row["run_id"].startswith(("E2_", "E16_", "E11_"))}
    if expected != observed or any(int(row["n"]) != 12630 for row in d_rows):
        raise RuntimeError(f"D results missing={len(expected - observed)} extra={len(observed - expected)}")
    e_files = stage_files(E_TABLES)
    e_rows = {}
    for file, expected_count in E_TABLES.items():
        rows = common.read_csv(OUTPUT / file)
        if len(rows) != expected_count:
            raise RuntimeError(f"{file} must have {expected_count} measurements, observed {len(rows)}")
        for row in rows:
            if any(json.loads(row[key])["other_gpu_processes"] for key in ("before", "after")):
                raise RuntimeError(f"GPU exclusivity violation recorded in {file}")
        e_rows[file] = rows
    session_times = runtime_sessions(e_rows["runtime_sessions.csv"])
    e_files += stage_files(["runtime_session_summary.csv"])
    deviations = [
        "E1 was restarted after excluding Kineto's duplicate GPU projections from the host wall-time annotations. "
        "The failed attempt produced no measurements; the registered 50-forward profiling protocol was unchanged.",
        "E6 logs one separate eager FP32 pass for the logits reference because the archived NPZ does not contain logits.",
        "E7 uses the common five formal seeds across resolutions.",
        "Stage A image decoding and image analyses used the verified assets copied to the local controller.",
        "A10 example sampling uses sensitivity-threshold pairs to reach 20 examples where the primary pool is smaller than 20.",
    ]
    meta = freeze | {"hardware": execution["hardware"], "versions": execution["versions"],
                     "cloud_git_commit": execution["cloud_git_commit"], "finished_at_utc": None}
    return {
        "meta": meta, "checkpoint_inventory": {"required": len(inventory), "ok": len(inventory) - len(missing),
                                                "missing": missing},
        "stage_A": {"selfcheck_passed": True, "files": a_files},
        "stage_D": {"selfcheck_passed": True, "conditions": [condition for suite in SUITES.values() for condition in suite],
                    "models": len({run for run, _, _ in observed}), "files": d_files},
        "stage_E": {"files": e_files, "session_times_utc": session_times, "drift_explained": "unknown"},
        "stage_B": {"runs": [], "scratch_recipe_selected": {}, "skipped": []},
        "stage_C": {"files": []}, "RV_family": [], "deviations": deviations,
        "logs": {"local_path": "logs_v2/revision2", "remote_path": "logs_v2/revision2"},
    }


def contrast_output(summary):
    new_path = "results_v2/revision2/test_results_revision2.csv"
    newer = {row["run_id"]: (float(row["macro_f1"]), f"{new_path}:{line}")
             for line, row in enumerate(common.read_csv(REPO / new_path), 2) if row["view"] == "official_full"}
    scores = {run: (float(row["macro_f1"]), source) for run, (row, source) in clean_index().items()} | newer
    recipes = read_json("scratch_recipe_selection.json")["selected"]
    report, factor_rows = [], []

    def add_row(name, definition, diffs, sources, seeds, family, metric):
        row = dict(contrast_id=name, family=family, is_primary=0, claim="REVISION2", definition=definition,
                   metric=metric, dataset="gtsrb", view="official_full",
                   **stats.seed_test(diffs), n_positive=sum(value > 0 for value in diffs),
                   seed_basis="formal5+extension5" if seeds == ALL else "formal5",
                   source=";".join(dict.fromkeys(sources)), p_holm="")
        report.append(row)
        return diffs, row["source"]

    def continue_arm(arm, seed):
        if arm.startswith("E14_") and seed in (1337, 9001):
            return arm.replace("E14", "E23", 1)
        return arm

    def contrast(name, weights, seeds, family, metric="macro_f1"):
        diffs, sources = [], []
        for seed in seeds:
            terms = [(weight, *scores[run_id(continue_arm(arm, seed), seed)]) for arm, weight in weights.items()]
            diffs.append(sum(weight * value for weight, value, _ in terms))
            sources.extend(source for _, _, source in terms)
        definition = " + ".join(f"{value}*{arm}" for arm, value in weights.items())
        if any(arm.startswith("E14_") for arm in weights):
            definition += "; E14 uses the E23 extension for 1337 and 9001"
        return add_row(name, definition, diffs, sources, seeds, family, metric)

    factor = factorial_specs()
    for effect, weights in factor.items():
        name = {"p×g×b": "RV1", "g×b|p=0": "RV2"}.get(effect, effect)
        values, source = contrast(name, weights, ALL, "RV" if name in ("RV1", "RV2") else "descriptive")
        factor_rows.append(dict(effect=effect, **summarize(values, ALL), view="official_full", metric="macro_f1",
                                seed_basis="formal5+extension5", family="RV" if name.startswith("RV") else "descriptive",
                                source=source))
    for index, variant, original in [(3, "V000x3", "V100x3"), (4, "V011x3", "V111x3")]:
        scratch = f"E3_mnv3s_{variant}" if recipes[variant]["reuse_e3"] else f"E25_mnv3s_{variant}T"
        contrast(f"RV{index}", {f"E19_mnv3s_{original}": 1, scratch: -1}, FORMAL, "RV")

    def intensity_grid(family_code, cells):
        off0, on0 = cells["0"]
        for level, (off, on) in cells.items():
            contrast(f"B2_{family_code}{level}_other_switch", {on: 1, off: -1}, FORMAL, "descriptive")
            if level == "0":
                continue
            contrast(f"B2_{family_code}{level}_other_off", {off: 1, off0: -1}, FORMAL, "descriptive")
            contrast(f"B2_{family_code}{level}_other_on", {on: 1, on0: -1}, FORMAL, "descriptive")
            contrast(f"B2_{family_code}{level}_interaction", {on: 1, on0: -1, off: -1, off0: 1},
                     FORMAL, "descriptive")

    intensity_grid("G", {
        "0": ("E2_mnv3s_V100", "E2_mnv3s_V101"),
        "0.5": ("E22_mnv3s_G0.5B0", "E14_mnv3s_G0.5"),
        "1": ("E2_mnv3s_V110", "E2_mnv3s_V111"),
        "1.5": ("E22_mnv3s_G1.5B0", "E14_mnv3s_G1.5"),
    })
    intensity_grid("B", {
        "0": ("E2_mnv3s_V100", "E2_mnv3s_V110"),
        "0.5": ("E22_mnv3s_G0B0.5", "E14_mnv3s_B0.5"),
        "1": ("E2_mnv3s_V101", "E2_mnv3s_V111"),
        "1.5": ("E22_mnv3s_G0B1.5", "E14_mnv3s_B1.5"),
    })

    from .revision2_robust_analysis import conditions_by_family, indexed, level_average

    robust = indexed()
    for step, treatment in (("B5", "E26_mnv3s_TA"), ("B6", "E27_mnv3s_V111CB")):
        baseline = "E2_mnv3s_V111"
        contrast(f"{step}_clean", {treatment: 1, baseline: -1}, FORMAL, "descriptive")
        suites = ("protocol",) if step == "B5" else tuple(SUITES)
        for suite in suites:
            for category, conditions in conditions_by_family(suite).items():
                differences = defaultdict(list)
                sources = []
                for seed in FORMAL:
                    a, b = run_id(treatment, seed), run_id(baseline, seed)
                    one, source_a = level_average(robust, a, conditions)
                    two, source_b = level_average(robust, b, conditions)
                    a_clean, a_clean_source = scores[a]
                    b_clean, b_clean_source = scores[b]
                    differences["macro_f1"].append(one - two)
                    differences["rd"].append(two / b_clean - one / a_clean)
                    sources.extend([source_a, source_b, a_clean_source, b_clean_source])
                for metric, values in differences.items():
                    add_row(f"{step}_{suite}_{category}_{metric}", f"{treatment} - {baseline}: {suite}/{category}",
                            values, sources, FORMAL, "descriptive", metric)
    rob_file = OUTPUT / "robust_by_family.csv"
    for line, row in enumerate(common.read_csv(rob_file), 2):
        if row["family"] in ("blur", "noise") and row["metric"] == "rd":
            diffs = [float(value) for value in row["per_seed_values"].split(";")]
            report.append(dict(contrast_id="RV5" if row["family"] == "blur" else "RV6", family="RV",
                               is_primary=0, claim="REVISION2", definition=f'{row["family"]} RD: V111-V100',
                               metric="rd", dataset="gtsrb", view="official_full", **stats.seed_test(diffs),
                               n_positive=sum(value > 0 for value in diffs), seed_basis="formal5+extension5",
                               source=f"results_v2/revision2/robust_by_family.csv:{line}", p_holm=""))
    family = [row for row in report if row["family"] == "RV"]
    if {row["contrast_id"] for row in family} != {f"RV{i}" for i in range(1, 7)}:
        raise RuntimeError("The RV Holm family is incomplete")
    stats.holm(family)
    for row in report:
        for field in ("mean_diff", "ci_low", "ci_high"):
            row[f"{field}_pp"] = row[field] * 100
    factorial_path = OUTPUT / "factorial_effects.csv"
    previous = common.read_csv(factorial_path)
    if not any(row["seed_basis"] == "formal5+extension5" for row in previous):
        common.append_unique(factorial_path, list(previous[0]), factor_rows, ["effect", "seed_basis"])
    write_rows("contrasts_revision2.csv", report)
    summary["RV_family"] = [
        dict(id=row["contrast_id"], n=row["n"], mean_diff=row["mean_diff"],
             ci_low=row["ci_low"], ci_high=row["ci_high"], p_unadjusted=row["p_raw"],
             p_holm_rv=row["p_holm"], n_positive=row["n_positive"])
        for row in sorted(family, key=lambda item: item["contrast_id"])
    ]


def write_report(summary, final):
    inventory = summary["checkpoint_inventory"]
    lines = ["# 第二轮修稿实验执行记录", "",
             "事后补充（post hoc revision 2）；不属于 2026-11-18 预注册协议。", "",
             f"- 核验资产：{inventory['ok']}/{inventory['required']} 个既有 checkpoint 一致（来源：`checkpoint_inventory.csv`）。",
             f"- 阶段 A：本机完成原预测统计和图像审计；归档产物 {len(summary['stage_A']['files'])} 个。",
             f"- 阶段 D：两项 D0 检查通过，核验 {summary['stage_D']['models']} 个模型的登记扰动输出。",
             f"- 阶段 E：独立会话起点（UTC）：{'、'.join(summary['stage_E']['session_times_utc'])}。",
             f"- 阶段 B：{'全部训练及校验完毕' if final else '未启动；当前只交付 P0'}。",
             f"- 阶段 C/F：{'评估及汇总完毕' if final else '尚未执行'}。", "",
             "## 偏离与实施说明", "",
             *[f"- {item}" for item in summary["deviations"]]]
    if final:
        lines.extend(["", "## RV 检验", "", "| 编号 | n | 均值差 | 95% CI | Holm p |",
                      "| --- | ---: | ---: | --- | ---: |"])
        lines.extend(f"| {row['id']} | {row['n']} | {row['mean_diff']} | {row['ci_low']}, {row['ci_high']} | {row['p_holm_rv']} |"
                     for row in summary["RV_family"])
        lines.extend(["", "数值来源：`contrasts_revision2.csv`。"])
    files = {
        "revision2_results_summary.json": json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        "REVISION2_REPORT.md": "\n".join(lines) + "\n",
    }
    for name, contents in files.items():
        temp = OUTPUT / (name + ".tmp")
        temp.write_text(contents, encoding="utf-8")
        temp.replace(OUTPUT / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("p0", "final"))
    args = parser.parse_args()
    summary = p0_summary()
    if args.stage == "final":
        from .revision2 import training_rows

        rows = training_rows()
        verifications = OUTPUT / "training_verification"
        verified = {}
        for path in sorted(verifications.glob("*.json")):
            verified.update(json.loads(path.read_text(encoding="utf-8-sig"))["runs"])
        if set(verified) != {row["run_id"] for row in rows}:
            raise RuntimeError("Final summary requires verification of every registered training run")
        summary["stage_B"] = {"runs": list(verified.values()),
                              "scratch_recipe_selected": read_json("scratch_recipe_selection.json")["selected"],
                              "skipped": []}
        summary["stage_C"] = {"files": stage_files(["test_results_revision2.csv", "robustness_revision2.csv"])}
        summary["deviations"].extend(["B3 pilot seeds remained validation-only and were not included in C.",
                                      "B5/B6 augmentations were injected into the training-only transform without changing v2/data.py.",
                                      "Unseen perturbations are not available for B5: the frozen C schedule specifies D4 only."])
        contrast_output(summary)
        summary["meta"]["finished_at_utc"] = common.utc()
    write_report(summary, args.stage == "final")


if __name__ == "__main__":
    main()
