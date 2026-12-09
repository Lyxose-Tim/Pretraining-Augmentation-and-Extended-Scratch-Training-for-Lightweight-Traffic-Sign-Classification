"""Single post-training clean and perturbation evaluation of registered new runs."""

import argparse

import numpy as np

from . import common, data, evaluate, robust
from .revision2 import OUTPUT, REPO, TRAIN_OUTPUT, checked_run, require_p0, training_rows, verify_plan
from .revision2_robust import PreparedCondition, SUITES, predict, suite_row


def completed_models():
    require_p0()
    selection = common.read_json(OUTPUT / "scratch_recipe_selection.json")["selected"]
    rows = training_rows()
    b4_count = sum(row["step_id"] == "RV-B4" for row in rows)
    if b4_count != sum(not recipe["reuse_e3"] for recipe in selection.values()) * 5:
        raise RuntimeError("The registered B4 runs don't match the chosen recipes")
    models = {}
    for row in rows:
        summary = checked_run(row)
        if row["step_id"] != "RV-B3":
            # The recipe search remains validation-only; its pilot seeds do not
            # enter a test comparison after the chosen recipe is retrained.
            models[row["run_id"]] = (summary, TRAIN_OUTPUT / row["run_id"] / "checkpoints/final.pt")
    return models


def clean_evaluation(models):
    table = OUTPUT / "test_results_revision2.csv"
    previous = common.read_csv(table) if table.exists() else []
    finished = {(row["run_id"], row["view"]) for row in previous}
    manifest = REPO / "data/manifests_v2/test.csv"
    for run, (summary, checkpoint) in models.items():
        path = OUTPUT / "preds" / f"{run}__test_clean.npz"
        if {(run, "official_full"), (run, "nonoverlap")} <= finished:
            if not path.is_file():
                raise FileNotFoundError(path)
            continue
        if path.is_file():
            with np.load(path) as saved:
                values = {key: saved[key] for key in saved.files}
        else:
            evaluate.log_access(run, "revision2_eval")
            values = evaluate.infer(checkpoint, summary["config"], data.ImageDataset(manifest, summary["config"]))
            evaluate.save_npz(path, values)
        rows, _ = evaluate.result_rows(summary, values, common.utc())
        missing = [row for row in rows if (run, row["view"]) not in finished]
        common.append_unique(table, evaluate.COLUMNS, missing, ["run_id", "view"])
        print(f"C_CLEAN_DONE {run}", flush=True)


def robust_evaluation(models):
    table = OUTPUT / "robustness_revision2.csv"
    for suite, conditions in SUITES.items():
        subset = {run: model for run, model in models.items()
                  if suite == "protocol" or model[0]["step_id"] in ("RV-B1", "RV-B6")}
        if not subset:
            continue
        for condition in conditions:
            finished = {(row["run_id"], row["condition"]) for row in common.read_csv(table)} if table.exists() else set()
            dataset = None
            for run, model in subset.items():
                path = OUTPUT / "robust_preds" / f"{run}__{condition}.npz"
                if (run, condition) in finished:
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    continue
                if path.is_file():
                    with np.load(path) as saved:
                        values = {key: saved[key] for key in saved.files}
                else:
                    if dataset is None:
                        dataset = PreparedCondition(condition, model[0]["config"])
                    values = predict(run, model, dataset)
                    evaluate.save_npz(path, values)
                row = suite_row(run, model[0]["arm_id"], condition, suite, values)
                common.append_unique(table, robust.COLUMNS + ["suite"], [row], ["run_id", "condition"])
                print(f"C_ROBUST_DONE {run} {condition}", flush=True)
            del dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("clean", "robust"))
    step = parser.parse_args().step
    verify_plan()
    models = completed_models()
    with common.lock(REPO / "logs_v2/gpu_train.lock"), common.lock(REPO / "logs_v2/test_access.lock"):
        if step == "clean":
            clean_evaluation(models)
        else:
            rows = common.read_csv(OUTPUT / "test_results_revision2.csv")
            evaluated = {row["run_id"] for row in rows if row["view"] == "official_full"}
            if set(models) != evaluated:
                raise RuntimeError("Clean evaluation must complete before evaluating new perturbations")
            robust_evaluation(models)


if __name__ == "__main__":
    main()
