"""Condition-first GPU inference for the revision 2 corruption suites."""

import argparse
import hashlib
import io
from itertools import product
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from torchvision.transforms import functional as vision

from . import aggregate, common, data, evaluate, robust


ROOT = common.ROOT
OUT = ROOT / "results_v2/revision2"
MANIFEST = ROOT / "data/manifests_v2/test.csv"
CANARY = "E2_mnv3s_V111_s42"
CANARY_CONDITIONS = ("blur_1.0", "noise_0.03_seed11")
SUITES = {
    "geometric": ("rot_8", "rot_12", "rot_16", "rot_24", "trans_0.05", "trans_0.10", "trans_0.15",
                  "scale_0.8", "scale_1.25"),
    "unseen": ("motion_5", "motion_9", "jpeg_30", "jpeg_10", "lowres_0.5", "lowres_0.25"),
    "input_space": ("in_blur_0.5", "in_blur_1.0", "in_blur_1.5", "in_noise_0.01_seed11",
                    "in_noise_0.03_seed11", "in_noise_0.05_seed11"),
    "protocol": tuple(robust.CONDITIONS),
}
LABELS = list(range(43))


def get_run_ids(suite):
    if suite == "protocol":
        scratch = [f"E2_mnv3s_V0{g}{b}_s{seed}"
                   for g, b, seed in product("01", "01", common.FORMAL_SEEDS)]
        other = [f"E11_{arch}_V100_s{seed}"
                 for arch, seed in product(("resnet18", "mobilenet_v2"), common.FORMAL_SEEDS)]
        return scratch + other
    original = [f"E2_mnv3s_V{p}{g}{b}_s{seed}"
                for p, g, b, seed in product("01", "01", "01", common.FORMAL_SEEDS)]
    extended = [f"E16_mnv3s_V1{g}{b}_s{seed}"
                for g, b, seed in product("01", "01", common.EXTRA_SEEDS)]
    return original + extended


def motion_blur(image, length, rng):
    # Bilinear splatting of a line through the middle of the native-size kernel.
    angle = rng.uniform(0, math.pi)
    center = (length - 1) / 2
    offset = np.arange(length) - center
    y = center + np.sin(angle) * offset
    x = center + np.cos(angle) * offset
    lo_y, lo_x = y.astype(int), x.astype(int)
    fraction_y, fraction_x = y - lo_y, x - lo_x
    kernel = np.zeros((length, length))
    for dy, dx in product((0, 1), repeat=2):
        weight_y = fraction_y if dy else 1 - fraction_y
        weight_x = fraction_x if dx else 1 - fraction_x
        np.add.at(kernel, (np.minimum(lo_y + dy, length - 1), np.minimum(lo_x + dx, length - 1)),
                  weight_y * weight_x)
    blurred = ndimage.convolve(np.asarray(image, dtype=np.float32),
                               (kernel / kernel.sum())[:, :, None], mode="reflect")
    return Image.fromarray(np.rint(np.clip(blurred, 0, 255)).astype(np.uint8))


def transform_native(image, condition, seed):
    if condition in SUITES["protocol"]:
        return robust.corrupt(image, condition, seed)
    family, level_text = condition.split("_")
    level = float(level_text)
    rng = np.random.default_rng(seed)
    if family == "motion":
        return motion_blur(image, int(level), rng)
    if family == "jpeg":
        with io.BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=int(level))
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert("RGB")
    if family == "lowres":
        smaller = tuple(max(8, round(dimension * level)) for dimension in image.size)
        return image.resize(smaller, Image.Resampling.BILINEAR).resize(image.size, Image.Resampling.BILINEAR)
    angle, shift, scale = 0, [0, 0], 1.0
    if family == "rot":
        angle = level * int(rng.choice((-1, 1)))
    elif family == "trans":
        direction = rng.uniform(0, 2 * math.pi)
        shift = [round(image.width * level * math.cos(direction)), round(image.height * level * math.sin(direction))]
    elif family == "scale":
        scale = level
    else:
        raise ValueError(f"Unknown perturbation: {condition}")
    return vision.affine(image, angle=angle, translate=shift, scale=scale, shear=[0, 0], fill=(128, 128, 128))


class PreparedCondition:
    """Hold one condition's images in memory and reuse them across models."""

    def __init__(self, condition, config):
        self.rows = common.read_csv(MANIFEST)
        if len(self.rows) != 12630 or len({row["sample_id"] for row in self.rows}) != 12630:
            raise ValueError("Revision 2 inference requires the complete GTSRB test manifest")
        transform = data.image_transform(config, train=False)
        self.input_space = condition.startswith("in_")
        self.images = []
        for row in self.rows:
            seed = int(hashlib.sha256(f'{row["sample_id"]}|{condition}'.encode()).hexdigest()[:8], 16)
            with Image.open(row["path"]) as source:
                image = source.convert("RGB")
            if self.input_space:
                image = robust.corrupt(transform.transforms[0](image), condition.removeprefix("in_"), seed)
            else:
                image = transform_native(image, condition, seed)
            self.images.append(np.array(image))
        self.set_model(config)

    def set_model(self, config):
        transform = data.image_transform(config, train=False)
        if self.input_space:
            if config["input_size"] != 128:
                raise ValueError("The registered input-space perturbation requires 128x128 inputs")
            transform = type(transform)(transform.transforms[1:])
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.transform(Image.fromarray(self.images[index])), int(row["label"]), row["sample_id"]


def verified_models(run_ids):
    models = {}
    for run in run_ids:
        folder = common.RUNS / run
        path = folder / "summary.json"
        ckpt = folder / "checkpoints/final.pt"
        if not path.is_file() or not ckpt.is_file():
            print(f"CHECKPOINT_SKIPPED {run} missing", flush=True)
            continue
        summary = common.read_json(path)
        if summary["status"] != "SUCCEEDED" or common.sha(ckpt) != summary["final_ckpt_sha256"]:
            print(f"CHECKPOINT_SKIPPED {run} invalid", flush=True)
            continue
        models[run] = (summary, ckpt)
    return models


def predict(run, model, dataset):
    summary, ckpt = model
    dataset.set_model(summary["config"])
    evaluate.log_access(run, "revision2_eval")
    return evaluate.infer(ckpt, summary["config"], dataset)


def check_protocol(models):
    expected = {row["condition"]: row for row in common.read_csv(common.AGG / "robustness.csv")
                if row["run_id"] == CANARY and row["condition"] in CANARY_CONDITIONS}
    model = models[CANARY]
    rows = []
    source = common.AGG / "robustness.csv"
    for condition in CANARY_CONDITIONS:
        dataset = PreparedCondition(condition, model[0]["config"])
        values = predict(CANARY, model, dataset)
        _, actual = aggregate.metrics(values["y_true"], values["y_pred"], LABELS)
        original = float(expected[condition]["macro_f1"])
        delta = abs(actual - original)
        print(f"D0_SELFCHECK {CANARY} {condition} actual={actual} expected={original} abs_delta={delta}", flush=True)
        if delta > 1e-9:
            raise RuntimeError(f"D0 frozen macro-F1 mismatch: {condition}: {delta}")
        rows.append(dict(run_id=CANARY, condition=condition, computed=actual, recorded=original, abs_delta=delta,
                         status="PASS", source=source.relative_to(ROOT).as_posix()))
    result = OUT / "stage_D_selfcheck.csv"
    if result.exists():
        raise FileExistsError(result)
    common.atomic_csv(result, list(rows[0]), rows)


def suite_row(run, arm, condition, suite, values):
    accuracy, macro = aggregate.metrics(values["y_true"], values["y_pred"], LABELS)
    family, level, *noise = condition.removeprefix("in_").split("_")
    in_range = ((family in ("brightness", "contrast") and float(level) in (0.8, 1.2)) or
                condition in ("rot_8", "trans_0.05"))
    return dict(run_id=run, arm_id=arm, condition=condition, family=family, level=float(level),
                noise_seed=int(noise[0].removeprefix("seed")) if noise else "", in_range=int(in_range),
                n=len(values["y_true"]), accuracy=accuracy, macro_f1=macro, suite=suite)


def run_suite(suite):
    checked = OUT / "stage_D_selfcheck.csv"
    if not checked.exists() or {row["condition"] for row in common.read_csv(checked) if row["status"] == "PASS"} != set(CANARY_CONDITIONS):
        raise RuntimeError("Stage D cannot start before both D0 checks pass")
    models = verified_models(get_run_ids(suite))
    if not models:
        raise RuntimeError(f"No verified checkpoints for {suite}")
    column_names = robust.COLUMNS + ["suite"]
    table = OUT / "robustness_revision2.csv"
    for condition in SUITES[suite]:
        completed = {(row["run_id"], row["condition"]) for row in common.read_csv(table)} if table.exists() else set()
        dataset = None
        for run, model in models.items():
            path = OUT / "robust_preds" / f"{run}__{condition}.npz"
            if (run, condition) in completed:
                if not path.is_file():
                    raise RuntimeError(f"Missing predictions for existing result row: {path}")
                continue
            if path.is_file():
                # Recover an incomplete table append without a second test access.
                with np.load(path) as values:
                    row = suite_row(run, model[0]["arm_id"], condition, suite, values)
            else:
                if dataset is None:
                    dataset = PreparedCondition(condition, model[0]["config"])
                values = predict(run, model, dataset)
                evaluate.save_npz(path, values)
                row = suite_row(run, model[0]["arm_id"], condition, suite, values)
            common.append_unique(table, column_names, [row], ["run_id", "condition"])
            print(f"D_DONE suite={suite} condition={condition} run={run} macro_f1={row['macro_f1']}", flush=True)
        del dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["selfcheck", *SUITES.keys()])
    args = parser.parse_args()
    frozen = common.read_json(ROOT / "results_v2/PROTOCOL_FROZEN.json")
    if common.sha(ROOT / "configs/v2/protocol_v2.yaml") != frozen["protocol_sha256"]:
        raise RuntimeError("Original frozen protocol has changed")
    with common.lock(ROOT / "logs_v2/gpu_train.lock"), common.lock(ROOT / "logs_v2/test_access.lock"):
        if args.step == "selfcheck":
            check_protocol(verified_models([CANARY]))
        else:
            run_suite(args.step)


if __name__ == "__main__":
    main()
