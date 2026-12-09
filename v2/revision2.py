"""Revision 2 frozen design, asset inventory, and isolated training runner."""

import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
from itertools import product
import json
import os
from pathlib import Path
import random

from .revision2_analysis import EXTRA, FORMAL, OUTPUT, REPO, common, run_id, write_rows
from . import matrix


ORIGINAL_MATRIX = REPO / "docs/exp_plan/02_run_matrix.csv"
REVISION_MATRIX = REPO / "docs/exp_plan/10_revision2_matrix.csv"
PROTOCOL = "base=configs/v2/protocol_v2.yaml"
BASE_RECIPE = (0.002, 0.0001)
SELECTION = OUTPUT / "scratch_recipe_selection.json"
TRAIN_OUTPUT = OUTPUT / "runs"


def verify_plan():
    freeze = common.read_json(OUTPUT / "REVISION2_PLAN_FROZEN.json")
    original = common.read_json(REPO / "results_v2/PROTOCOL_FROZEN.json")
    paths = {
        "plan_sha256": "docs/exp_plan/09_revision2_astra_prompt.md",
        "experiment_plan_sha256": "docs/exp_plan/08_revision2_experiment_plan.md",
        "protocol_sha256": "configs/v2/protocol_v2.yaml",
    }
    for axis, path in paths.items():
        if common.sha(REPO / path) != freeze[axis]:
            raise RuntimeError(f"Frozen file changed: {path}")
    if freeze["protocol_sha256"] != original["protocol_sha256"]:
        raise RuntimeError("Original protocol hash does not match revision 2")


def required_checkpoints():
    runs = {}
    for flags, seed in product(product("01", repeat=3), FORMAL):
        arm = f"E2_mnv3s_V{''.join(flags)}"
        suites = "D1;D2;D3" if flags[0] == "1" else "D1;D2;D3;D4"
        if flags == ("1", "1", "1") and seed == 42:
            suites += ";D0;E6"
        runs[run_id(arm, seed)] = suites
    for flags, seed in product(product("01", repeat=2), EXTRA):
        runs[run_id(f"E2_mnv3s_V1{''.join(flags)}", seed)] = "D1;D2;D3"
    for arch, seed in product(("resnet18", "mobilenet_v2"), FORMAL):
        runs[run_id(f"E11_{arch}_V100", seed)] = "D4"
    return runs


def checkpoint_inventory(local_only):
    rows = []
    for run, suites in sorted(required_checkpoints().items()):
        run_path = REPO / "results_v2/runs" / run
        summary = run_path / "summary.json"
        checkpoint = run_path / "checkpoints/final.pt"
        expected = common.read_json(summary).get("final_ckpt_sha256", "") if summary.is_file() else ""
        actual = common.sha(checkpoint) if checkpoint.is_file() else ""
        if not expected:
            status = "MISSING_SUMMARY_HASH"
        elif not actual:
            status = "MISSING_CHECKPOINT"
        else:
            status = "OK" if actual == expected else "HASH_MISMATCH"
        rows.append(dict(run_id=run, required_for=suites, status=status, expected_sha256=expected,
                         actual_sha256=actual, summary=summary.relative_to(REPO).as_posix(),
                         checkpoint=checkpoint.relative_to(REPO).as_posix(),
                         scope="local_only" if local_only else "execution_host"))
    name = "checkpoint_inventory_local.csv" if local_only else "checkpoint_inventory.csv"
    if local_only:
        write_rows(name, rows)
    else:
        # The execution host emits evidence; the local controller saves the inventory
        # and uses it to decide which runs advance without replacing missing weights.
        print(json.dumps(rows, ensure_ascii=False))
        return
    print("Local checkpoint inventory only:", dict(Counter(row["status"] for row in rows)), flush=True)


def initial_training_rows():
    originals = {row["run_id"]: row for row in common.read_csv(ORIGINAL_MATRIX)}
    rows = []

    def add(step, arm, seeds, config_diff, epochs, priority, depends):
        for seed in seeds:
            run = run_id(arm, seed)
            rows.append(dict(run_id=run, step_id=f"RV-{step}", claim="REVISION2",
                             purpose=f"post hoc revision 2: {step}", config_diff=config_diff, seeds=seed,
                             est_gpu_h=repr(25 * epochs / 3600), depends_on=depends,
                             output_path=f"results_v2/revision2/runs/{run}/", priority=priority,
                             exp_id=arm.split("_", 1)[0], kind="train"))

    def old(arm):
        return originals[run_id(arm, 42)]["config_diff"]

    for variant in ("V000", "V001", "V010", "V011"):
        add("B1", f"E21_mnv3s_{variant}", EXTRA, old(f"E2_mnv3s_{variant}"), 30, "P1", "P0")

    geometry = {"0.5": "rotation_degrees=4;translate_fraction=0.025",
                "1.5": "rotation_degrees=12;translate_fraction=0.075"}
    photo = {"0.5": "brightness_range=[0.9,1.1];contrast_range=[0.9,1.1]",
             "1.5": "brightness_range=[0.7,1.3];contrast_range=[0.7,1.3]"}
    for intensity, override in geometry.items():
        add("B2", f"E22_mnv3s_G{intensity}B0", FORMAL, f"{old('E2_mnv3s_V110')};{override}",
            30, "P1", "RV-B1")
    for intensity, override in photo.items():
        add("B2", f"E22_mnv3s_G0B{intensity}", FORMAL, f"{old('E2_mnv3s_V101')};{override}",
            30, "P1", "RV-B1")
    for variant in ("G0.5", "G1.5", "B0.5", "B1.5"):
        add("B2", f"E23_mnv3s_{variant}", (1337, 9001), old(f"E14_mnv3s_{variant}"), 30, "P1", "RV-B1")

    combinations = product(("V000x3", "V011x3"), ("0.002", "0.004", "0.008"),
                           (("1e-4", "0.0001"), ("1e-2", "0.01")))
    for variant, lr, (wd_label, wd) in combinations:
        add("B3", f"E24_mnv3s_{variant}_lr{lr}_wd{wd_label}", common.PILOT_SEEDS,
            f"{old(f'E3_mnv3s_{variant}')};lr={lr};weight_decay={wd}", 90, "P1", "RV-B2")

    # B4 has no declared rows until the frozen B3 selection rule is applied.
    add("B5", "E26_mnv3s_TA", FORMAL, old("E2_mnv3s_V100"), 30, "P2", "RV-B4")
    add("B6", "E27_mnv3s_V111CB", FORMAL, old("E2_mnv3s_V111"), 30, "P2", "RV-B5")
    return rows


def prepare_matrix():
    with ORIGINAL_MATRIX.open(newline="", encoding="utf-8-sig") as source:
        header = csv.DictReader(source).fieldnames
    rows = initial_training_rows()
    expected = {"RV-B1": 20, "RV-B2": 28, "RV-B3": 24, "RV-B5": 5, "RV-B6": 5}
    if Counter(row["step_id"] for row in rows) != expected or len({row["run_id"] for row in rows}) != len(rows):
        raise ValueError("Revision 2 run count or run ID uniqueness mismatch")
    for row in rows:
        config = matrix.resolve(row)
        if not row["config_diff"].startswith(PROTOCOL) or config["epochs"] != (90 if row["step_id"] == "RV-B3" else 30):
            raise ValueError(f"Unexpected resolved config for {row['run_id']}")
    with REVISION_MATRIX.open("x", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Revision 2 initial training matrix verified:", expected, flush=True)


def training_rows():
    common.MATRIX = REVISION_MATRIX
    return common.matrix_rows()


def checked_run(row):
    path = TRAIN_OUTPUT / row["run_id"]
    summary_path = path / "summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"Training summary missing: {row['run_id']}")
    summary = common.read_json(summary_path)
    config = matrix.resolve(row)
    checkpoint = path / "checkpoints/final.pt"
    if (summary["status"] != "SUCCEEDED" or summary["epochs_done"] != config["epochs"]
            or summary["config"] != config or common.load_config(path / "config.yaml") != config
            or common.sha(checkpoint) != summary["final_ckpt_sha256"]):
        raise RuntimeError(f"Training completion verification failed: {row['run_id']}")
    metrics = [json.loads(line) for line in (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if [item["epoch"] for item in metrics] != list(range(1, config["epochs"] + 1)):
        raise RuntimeError(f"Epoch history is incomplete: {row['run_id']}")
    return summary


def choose_recipe(rows, verified):
    candidates = []
    for row in rows:
        if row["step_id"] != "RV-B3":
            continue
        summary = verified[row["run_id"]]
        config = summary["config"]
        if (summary["status"] != "SUCCEEDED" or summary["epochs_done"] != 90
                or summary["seed"] != int(row["seeds"]) or config != matrix.resolve(row)):
            raise RuntimeError(f"B3 verification record does not match the matrix: {row['run_id']}")
        candidates.append(dict(run_id=row["run_id"], variant=row["run_id"].split("_")[2],
                               seed=int(row["seeds"]), lr=config["lr"], weight_decay=config["weight_decay"],
                               val_macro_f1=summary["final_val_macro_f1"], best_val_epoch=summary["best_val_epoch"],
                               final_train_acc=summary["final_train_acc"]))
    chosen = {}
    for variant in ("V000x3", "V011x3"):
        grouped = {}
        for candidate in candidates:
            if candidate["variant"] == variant:
                key = candidate["lr"], candidate["weight_decay"]
                grouped.setdefault(key, {})[candidate["seed"]] = candidate["val_macro_f1"]
        if len(grouped) != 6 or any(set(seeds) != set(common.PILOT_SEEDS) for seeds in grouped.values()):
            raise RuntimeError(f"B3 pilots are incomplete for {variant}")
        means = {recipe: sum(scores.values()) / 2 for recipe, scores in grouped.items()}
        best = max(means.values())
        lr, wd = min(recipe for recipe, mean in means.items() if best - mean < 0.001)
        chosen[variant] = dict(lr=lr, weight_decay=wd, mean_val_macro_f1=means[lr, wd],
                               reuse_e3=(lr, wd) == BASE_RECIPE)
    return dict(candidate_runs=candidates, selected=chosen, basis="final-epoch validation only")


def training_verification(step):
    rows = [row for row in training_rows() if row["step_id"] == f"RV-{step}"]
    if not rows:
        raise RuntimeError(f"No new runs registered for {step}")
    print(json.dumps(dict(step=step, matrix_sha256=common.sha(REVISION_MATRIX),
                          runs={row["run_id"]: checked_run(row) for row in rows})))


def record_recipe(verification):
    if SELECTION.exists():
        raise FileExistsError(SELECTION)
    verified = json.loads(verification.read_text(encoding="utf-8-sig"))
    if verified["step"] != "B3" or verified["matrix_sha256"] != common.sha(REVISION_MATRIX):
        raise RuntimeError("Cloud B3 verification was not made against this matrix")
    common.atomic_json(SELECTION, choose_recipe(training_rows(), verified["runs"]))


def add_selected_rows():
    selected = common.read_json(SELECTION)["selected"]
    original = {row["run_id"]: row for row in common.read_csv(ORIGINAL_MATRIX)}
    rows = training_rows()
    if any(row["step_id"] == "RV-B4" for row in rows):
        raise RuntimeError("B4 rows were already registered")
    additions = []
    for variant, recipe in selected.items():
        if recipe["reuse_e3"]:
            continue
        base = original[f"E3_mnv3s_{variant}_s42"]["config_diff"]
        for seed in FORMAL:
            run = f"E25_mnv3s_{variant}T_s{seed}"
            config = f"{base};lr={recipe['lr']};weight_decay={recipe['weight_decay']}"
            additions.append(dict(run_id=run, step_id="RV-B4", claim="REVISION2",
                                  purpose="post hoc revision 2: B4 (B3-selected recipe)",
                                  config_diff=config, seeds=seed, est_gpu_h=repr(25 * 90 / 3600),
                                  depends_on="RV-B3", output_path=f"results_v2/revision2/runs/{run}/",
                                  priority="P1", exp_id="E25", kind="train"))
    if additions:
        header = list(rows[0])
        for row in additions:
            if matrix.resolve(row)["epochs"] != 90:
                raise ValueError(f"Invalid B4 epoch budget: {row['run_id']}")
        temporary = REVISION_MATRIX.with_suffix(".csv.tmp")
        with temporary.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=header, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows + additions)
        temporary.replace(REVISION_MATRIX)
    print(f"B4 new runs={len(additions)}; reused base recipes are recorded in B3 selection", flush=True)


@contextmanager
def training_augmentation(step):
    from . import data

    previous = data.image_transform
    if step == "RV-B5":
        from torchvision.transforms import TrivialAugmentWide

        def transform(config, train=False):
            pipeline = previous(config, train)
            if train:
                pipeline.transforms.insert(1, TrivialAugmentWide(fill=128))
            return pipeline
    elif step == "RV-B6":
        import numpy as np
        from PIL import Image, ImageFilter

        def transform(config, train=False):
            pipeline = previous(config, train)
            if not train:
                return pipeline

            def corrupt(image):
                if random.random() < 0.5:
                    image = image.filter(ImageFilter.GaussianBlur(random.uniform(0, 1.5)))
                if random.random() < 0.5:
                    pixels = np.asarray(image, dtype=np.float32) / 255
                    noise = np.random.normal(0, random.uniform(0, 0.05), size=pixels.shape)
                    image = Image.fromarray((255 * np.clip(pixels + noise, 0, 1)).astype(np.uint8))
                return pipeline(image)

            return corrupt
    else:
        transform = previous
    data.image_transform = transform
    try:
        yield
    finally:
        data.image_transform = previous


def require_p0():
    summary = common.read_json(OUTPUT / "revision2_results_summary.json")
    if (not summary["stage_A"]["selfcheck_passed"] or not summary["stage_D"]["selfcheck_passed"]
            or not summary["stage_A"]["files"] or not summary["stage_D"]["files"]
            or len(summary["stage_E"]["session_times_utc"]) != 3):
        raise RuntimeError("The locally reconciled P0 summary does not show A, D and E complete")
    freeze = common.read_json(OUTPUT / "REVISION2_PLAN_FROZEN.json")
    if summary["meta"]["plan_sha256"] != freeze["plan_sha256"]:
        raise RuntimeError("P0 summary refers to a different analysis plan")


def train_step(step, max_minutes):
    from . import train

    require_p0()
    common.require_g0()
    common.code_clean()
    os.chdir(REPO)
    rows = training_rows()
    target = f"RV-{step}"
    selected = [row for row in rows if row["step_id"] == target]
    step_number = int(step[1])
    for prior in rows:
        if int(prior["step_id"][-1]) < step_number:
            checked_run(prior)
    if step_number >= 4:
        selection = common.read_json(SELECTION)["selected"]
        expected_b4 = 5 * sum(not recipe["reuse_e3"] for recipe in selection.values())
        if sum(row["step_id"] == "RV-B4" for row in rows) != expected_b4:
            raise RuntimeError("The B4 matrix does not reflect the frozen B3 selection")
        if step == "B4" and expected_b4 == 0:
            print("B4 not trained: both original recipes won on validation", flush=True)
            return 0
    if not selected:
        raise RuntimeError(f"No registered rows for {target}")
    log_dir = REPO / "logs_v2/revision2"
    log_dir.mkdir(parents=True, exist_ok=True)
    for row in selected:
        rid = row["run_id"]
        seed = int(row["seeds"])
        config = matrix.resolve(row)
        train.validate_config(config)
        metadata = common.run_metadata(rid, seed)
        destination = TRAIN_OUTPUT / rid
        summary = destination / "summary.json"
        if summary.is_file():
            status = common.read_json(summary)["status"]
            if status == "SUCCEEDED":
                checked_run(row)
                continue
            if status == "FAILED_DIVERGED":
                raise RuntimeError(f"No retry or replacement permitted for diverged seed {rid}")
        args = argparse.Namespace(run_id=rid, seed=seed, max_minutes=max_minutes, stop_after_epoch=None)
        print(f"REVISION2_TRAIN_START {rid} {common.utc()}", flush=True)
        with common.lock(REPO / "logs_v2/gpu_train.lock"), training_augmentation(target):
            destination.mkdir(parents=True, exist_ok=True)
            with (log_dir / f"{rid}.stdout.log").open("a") as stdout, \
                    (log_dir / f"{rid}.stderr.log").open("a") as stderr:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = train.train_locked(args, config, metadata, destination)
        if code == 75:
            print(f"RESUMABLE_EXIT_75 {rid}", flush=True)
            return 75
        if code != 0:
            raise RuntimeError(f"Run stopped with exit code {code}: {rid}")
        checked_run(row)
        print(f"REVISION2_TRAIN_VERIFIED {rid}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "matrix", "verify-training", "recipe", "register-b4", "train"))
    parser.add_argument("--local-only", action="store_true", help="Label checkpoint inventory as provisional")
    parser.add_argument("--step", choices=tuple(f"B{index}" for index in range(1, 7)))
    parser.add_argument("--max-minutes", type=float, default=180)
    parser.add_argument("--verification", type=Path)
    args = parser.parse_args()
    verify_plan()
    if args.command == "inventory":
        checkpoint_inventory(args.local_only)
    elif args.command == "matrix":
        prepare_matrix()
    elif args.command == "verify-training":
        if args.step is None:
            parser.error("verify-training requires --step")
        training_verification(args.step)
    elif args.command == "recipe":
        if args.verification is None:
            parser.error("recipe requires the downloaded B3 --verification JSON")
        record_recipe(args.verification)
    elif args.command == "register-b4":
        add_selected_rows()
    elif args.step is None or args.max_minutes <= 0:
        parser.error("train requires --step and a positive --max-minutes")
    else:
        return train_step(args.step, args.max_minutes)


if __name__ == "__main__":
    raise SystemExit(main())
