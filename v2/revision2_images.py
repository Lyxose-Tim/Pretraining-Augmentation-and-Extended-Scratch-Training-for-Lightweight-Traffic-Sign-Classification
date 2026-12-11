"""Revision 2 image analysis on a byte-verified copy of the registered data."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn

from .revision2_analysis import ALL, FORMAL, LABELS, OUTPUT, REPO, predictions, run_id, summarize, write_rows
from . import aggregate, common, data, evaluate, robust


DATASET_DIRECTORIES = {"gtsrb", "tsrd", "btsc"}
MANIFESTS = REPO / "data/manifests_v2"


def manifest(name):
    return common.read_csv(MANIFESTS / (name + ".csv"))


def archive_member_name(manifest_path):
    parts = PurePosixPath(manifest_path.replace("\\", "/")).parts
    for index, part in enumerate(parts):
        if part in DATASET_DIRECTORIES and ".." not in parts[index:]:
            return PurePosixPath(*parts[index:]).as_posix()
    raise ValueError(f"Manifest path has no supported dataset directory: {manifest_path}")


def image_at(archive, row):
    name = archive_member_name(row["path"])
    with archive.extractfile(name) as stream:
        payload = stream.read()
    if hashlib.sha256(payload).hexdigest() != row["sha256"]:
        raise ValueError(f"Input image differs from the registered manifest: {name}")
    return Image.open(io.BytesIO(payload))


def aligned_predictions(clean, run, condition, include_prob=False):
    path = REPO / "results_v2/robust_preds" / f"{run}__{condition}.npz"
    columns = ("y_pred", "prob") if include_prob else ("y_pred",)
    with np.load(path) as values:
        order = np.argsort(values["sample_id"])
        if any(not np.array_equal(clean[key], values[key][order]) for key in ("sample_id", "y_true")):
            raise ValueError(f"Unaligned image predictions: {path}")
        return tuple(values[key][order] for key in columns)


def image_sizes(archive, rows):
    access_path = REPO / "results_v2/test_access_log.csv"
    logged = [row for row in common.read_csv(access_path) if row["mode"] == "revision2_metadata"]
    if not logged:
        evaluate.log_access("ALL", "revision2_metadata")
    elif len(logged) != 1 or logged[0]["run_id"] != "ALL":
        raise RuntimeError("Unexpected revision 2 metadata access history")
    records = []
    for row in rows:
        name = archive_member_name(row["path"])
        with archive.extractfile(name) as stream, Image.open(stream) as image:
            width, height = image.size
        records.append(dict(sample_id=row["sample_id"], width=width, height=height, short_edge=min(width, height),
                            source=f'data/manifests_v2/test.csv:{row["sample_id"]}'))
    cutpoints = np.quantile([row["short_edge"] for row in records], [1 / 3, 2 / 3])
    groups = ("small", "medium", "large")
    for row in records:
        group = groups[np.searchsorted(cutpoints, row["short_edge"], side="left")]
        row.update(group=group, cut_small_medium=cutpoints[0], cut_medium_large=cutpoints[1])
    write_rows("test_image_sizes.csv", records)
    return records


def grouped_robustness(sizes):
    groups = np.array([row["group"] for row in sizes])
    ids = [row["sample_id"] for row in sizes]
    expected = {
        "photo_out": [f"{family}_{level}" for family in ("brightness", "contrast") for level in (0.6, 1.4)],
        "blur": ["blur_0.5", "blur_1.0", "blur_1.5"],
        "noise": [f"noise_{level}_seed{seed}" for level in (0.01, 0.03, 0.05) for seed in (11, 23)],
    }
    rows, comparisons = [], {}
    for arm in ("V100", "V111"):
        for seed in ALL:
            run = run_id(f"E2_mnv3s_{arm}", seed)
            clean, source = predictions(run, "test")
            if clean["sample_id"].tolist() != ids:
                raise ValueError("Image sizes and predictions have a different test order")
            correctness = {"clean": clean["y_true"] == clean["y_pred"]}
            for group, conditions in expected.items():
                correctness[group] = np.mean([aligned_predictions(clean, run, condition)[0] == clean["y_true"]
                                              for condition in conditions], axis=0)
            for group in ("small", "medium", "large"):
                in_group = groups == group
                clean_acc = correctness["clean"][in_group].mean()
                for family, correct in correctness.items():
                    accuracy = correct[in_group].mean()
                    rd = 1 - accuracy / clean_acc
                    comparisons[arm, seed, group, family] = accuracy, rd
                    rows.append(dict(record_type="run", run_id=run, arm=arm, seed=seed, group=group, family=family,
                                     n_images=int(in_group.sum()), accuracy=accuracy, rd=rd, clean_source=source,
                                     condition_sources=";".join(f"results_v2/robust_preds/{run}__{condition}.npz"
                                                                for condition in expected.get(family, []))))
    for group in ("small", "medium", "large"):
        for family in ("clean", *expected):
            diffs = np.array([np.subtract(comparisons["V111", seed, group, family],
                                         comparisons["V100", seed, group, family]) for seed in ALL])
            for idx, metric in enumerate(("accuracy", "rd")):
                rows.append(dict(record_type="contrast", group=group, family=family, contrast="V111-V100",
                                 metric=metric, **summarize(diffs[:, idx], ALL)))
    write_rows("robust_by_size.csv", rows)


def qualitative(archive, rows, sizes):
    truth = np.array([int(row["label"]) for row in rows])
    all_clean = np.ones(len(rows), dtype=bool)
    blur_disagreements = np.zeros(len(rows), dtype=int)
    for seed in ALL:
        run = run_id("E2_mnv3s_V111", seed)
        clean, _ = predictions(run, "test")
        all_clean &= clean["y_pred"] == truth
        blur_disagreements += aligned_predictions(clean, run, "blur_1.5")[0] != truth
    candidates = np.flatnonzero(all_clean & (blur_disagreements >= 6))
    if not len(candidates):
        raise RuntimeError("No sample satisfies the fixed A9 qualitative selection rule")
    class_counts = Counter(truth[candidates])
    label = min(class_counts, key=lambda item: (-class_counts[item], item))
    matching = [int(i) for i in candidates if truth[i] == label]
    areas = [size["width"] * size["height"] for size in sizes]
    middle = float(np.median([areas[i] for i in matching]))
    chosen = min(matching, key=lambda i: (abs(areas[i] - middle), rows[i]["sample_id"]))
    row = rows[chosen]
    sample_id = row["sample_id"]
    conditions = ("clean", "blur_0.5", "blur_1.0", "blur_1.5", "noise_0.01_seed11", "noise_0.03_seed11", "noise_0.05_seed11")
    destination = OUTPUT / "qualitative"
    destination.mkdir(parents=True, exist_ok=True)
    with image_at(archive, row) as open_image:
        original = open_image.convert("RGB")
    resize = data.image_transform({"input_size": 128}, train=False).transforms[0]
    table = []
    for condition in conditions:
        seed = int(hashlib.sha256(f"{sample_id}|{condition}".encode()).hexdigest()[:8], 16)
        image = robust.corrupt(original, condition, seed)
        for view, pixels in (("native", image), ("input128", resize(image))):
            save_png(destination / f"{sample_id}__{condition}__{view}.png", pixels)
        for arm in ("V100", "V111"):
            probabilities, labels, sources = [], [], []
            for seed in ALL:
                run = run_id(f"E2_mnv3s_{arm}", seed)
                rel = (f"results_v2/preds/{run}__test_clean.npz" if condition == "clean"
                       else f"results_v2/robust_preds/{run}__{condition}.npz")
                with np.load(REPO / rel) as values:
                    index = np.flatnonzero(values["sample_id"] == sample_id)
                    if index.size != 1 or values["y_true"][index[0]] != label:
                        raise ValueError(f"Selected image missing or mislabeled: {rel}")
                    labels.append(values["y_pred"][index[0]])
                    probabilities.append(values["prob"][index[0]].astype(float))
                    sources.append(rel)
            probs = np.mean(probabilities, axis=0)
            wrong_class = max((i for i in LABELS if i != label), key=lambda i: probs[i])
            table.append(dict(sample_id=sample_id, true_class=label, condition=condition, arm=arm,
                              eligible_in_class=len(matching), area=areas[chosen], class_median_area=middle,
                              correct_seeds=sum(prediction == label for prediction in labels),
                              true_class_mean_probability=probs[label], top_other_class=wrong_class,
                              top_other_class_mean_probability=probs[wrong_class], sources=";".join(sources)))
    write_rows("qualitative/selection.csv", table)


def save_png(path, image):
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        payload = buffer.getvalue()
    if path.exists() and path.read_bytes() == payload:
        return
    with path.open("xb") as stream:
        stream.write(payload)


def perceptual_hash(archive, row):
    with image_at(archive, row) as image:
        grey = image.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
        transformed = dctn(np.asarray(grey, dtype=float), norm="ortho")[:8, :8].ravel()
    bits = transformed > np.median(transformed[1:])
    return int.from_bytes(np.packbits(bits).tobytes(), byteorder="big")


def near_duplicate_audit(archive):
    datasets = {"gtsrb": (manifest("test"), manifest("train_v2") + manifest("val")),
                "tsrd": (manifest("tsrd_test"), manifest("tsrd_train")),
                "btsc": (manifest("btsc_test"), manifest("btsc_train"))}
    audit, rescored = [], []
    rng = np.random.default_rng(common.ANALYSIS_SEED)
    for dataset, (test, train) in datasets.items():
        print(f"A10 computing perceptual hashes for {dataset}", flush=True)
        train_hash = np.array([perceptual_hash(archive, row) for row in train], dtype=np.uint64)
        test_hash = np.array([perceptual_hash(archive, row) for row in test], dtype=np.uint64)
        train_bytes = {row["sha256"] for row in train}
        current_byte_matches = np.array([row["sha256"] in train_bytes for row in test])
        if dataset == "gtsrb":
            byte_source = "results/overlap_allowlist.json"
            recorded = {item["test"]["sample_id"] for item in common.read_json(REPO / byte_source)["overlaps"]}
            byte_duplicate = np.array([row["sample_id"] in recorded for row in test])
        elif dataset == "tsrd":
            byte_source = "results_v2/followup/tsrd_dup_ids.txt"
            recorded = set((REPO / byte_source).read_text(encoding="utf-8").splitlines())
            byte_duplicate = np.array([row["sample_id"] in recorded for row in test])
            if not np.array_equal(current_byte_matches, byte_duplicate):
                raise ValueError("TSRD exact matches disagree with the archived overlap list")
        else:
            byte_source = "data/manifests_v2/btsc_meta.json"
            byte_duplicate = current_byte_matches
            if int(byte_duplicate.sum()) != common.read_json(REPO / byte_source)["train_test_overlap_after"]:
                raise ValueError("BelgiumTSC overlap check differs from the archived post-dedup count")
        distances = []
        example_pool = {4: [], 8: []}
        for start in range(0, len(test), 32):
            differences = np.bitwise_count(test_hash[start:start + 32, None] ^ train_hash)
            distances.extend(differences.min(axis=1).tolist())
            for i, j in np.argwhere(differences <= 8):
                test_index = start + int(i)
                if not byte_duplicate[test_index]:
                    distance = int(differences[i, j])
                    example_pool[4 if distance <= 4 else 8].append((test_index, int(j), distance))
        distances = np.array(distances)
        labels = np.array([int(row["label"]) for row in test])
        for label in (None, *sorted(set(labels))):
            mask = np.ones(len(test), dtype=bool) if label is None else labels == label
            audit.append(dict(dataset=dataset, class_id="all" if label is None else int(label), test_images=int(mask.sum()),
                              byte_duplicates=int((byte_duplicate & mask).sum()),
                              current_manifest_byte_matches=int((current_byte_matches & mask).sum()),
                              original_exact_match_source=byte_source,
                              hamming_le4=int(((distances <= 4) & mask).sum()),
                              hamming_le8=int(((distances <= 8) & mask).sum()),
                              additional_near_le4=int(((distances <= 4) & ~byte_duplicate & mask).sum()),
                              additional_near_le8=int(((distances <= 8) & ~byte_duplicate & mask).sum())))
        picked = []
        for threshold, pairs in example_pool.items():
            indices = rng.choice(len(pairs), size=min(20 - len(picked), len(pairs)), replace=False)
            picked.extend((*pairs[index], threshold) for index in indices)
        example_images(archive, dataset, test, train, picked)
        rescored.extend(rescore(dataset, test, labels, distances, byte_duplicate))
    write_rows("near_dup_audit.csv", audit)
    write_rows("near_dup_rescored.csv", rescored)


def example_images(archive, dataset, test, train, picked):
    folder = OUTPUT / "near_dup_examples"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, (test_index, train_index, distance, threshold) in enumerate(picked, 1):
        candidates = (test[test_index], train[train_index])
        canvas = Image.new("RGB", (360, 196), "white")
        for x, row in zip((0, 180), candidates):
            with image_at(archive, row) as image:
                canvas.paste(ImageOps.contain(image.convert("RGB"), (172, 160)), (x + 4, 4))
        ImageDraw.Draw(canvas).text((6, 176), f"{dataset}  |  Hamming distance {distance}", fill="black")
        filename = f"{dataset}_{number:02d}.png"
        save_png(folder / filename, canvas)
        rows.append(dict(figure=filename, test_id=candidates[0]["sample_id"], train_id=candidates[1]["sample_id"],
                         distance=distance, sampled_threshold=threshold))
    if rows:
        write_rows(f"near_dup_examples/{dataset}_index.csv", rows)


def rescore(dataset, rows, truth, distances, exact):
    specs = {
        "gtsrb": (("H6", "E2_mnv3s_V111", "E2_mnv3s_V100", ALL),),
        "tsrd": (("T1", "E17_tsrd_mnv3s_V111", "E17_tsrd_mnv3s_V100", FORMAL),
                 ("T2", "E17_tsrd_resnet18_V111", "E17_tsrd_mnv3s_V111", FORMAL)),
        "btsc": (("BT_AB", "E13_btsc_mnv3s_V111", "E13_btsc_mnv3s_V100", FORMAL),),
    }
    ids = np.array([row["sample_id"] for row in rows])
    labels = LABELS if dataset == "gtsrb" else sorted(set(truth.tolist()))
    views = {"official_full": np.ones(ids.size, dtype=bool), "byte_dedup_only": ~exact}
    for threshold in (4, 8):
        near = (distances <= threshold) & ~exact
        views[f"near_only_le{threshold}"] = ~near
        views[f"byte_and_near_le{threshold}"] = ~exact & ~near
    result = []
    for test, first, second, seeds in specs[dataset]:
        for view, keep in views.items():
            paired = []
            first_scores = []
            sources = []
            for seed in seeds:
                scores = []
                for arm in (first, second):
                    run = run_id(arm, seed)
                    rel = f"results_v2/preds/{run}__test_clean.npz"
                    with np.load(REPO / rel) as values:
                        ids_to_predictions = dict(zip(values["sample_id"], zip(values["y_true"], values["y_pred"])))
                    if set(ids_to_predictions) != set(ids):
                        raise ValueError(f"Unaligned prediction IDs: {rel}")
                    saved_truth, saved_pred = np.array([ids_to_predictions[sid] for sid in ids]).T
                    if not np.array_equal(saved_truth, truth):
                        raise ValueError(f"Unaligned true labels: {rel}")
                    scores.append(aggregate.metrics(truth[keep], saved_pred[keep], labels)[1])
                    sources.append(rel)
                first_scores.append(scores[0])
                paired.append(scores[0] - scores[1])
            source = ";".join(sources)
            result.append(dict(dataset=dataset, view=view, contrast=test, n_images=int(keep.sum()),
                               **summarize(paired, seeds), source=source))
            if test == "H6":
                result.append(dict(dataset=dataset, view=view, contrast="V111_absolute", n_images=int(keep.sum()),
                                   **summarize(first_scores, seeds), source=source))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("task", choices=("size-and-example", "near-duplicates"))
    args = parser.parse_args()
    with tarfile.open(args.archive, "r:") as archive:
        if args.task == "size-and-example":
            rows = sorted(manifest("test"), key=lambda row: row["sample_id"])
            sizes = image_sizes(archive, rows)
            grouped_robustness(sizes)
            qualitative(archive, rows, sizes)
        else:
            near_duplicate_audit(archive)


if __name__ == "__main__":
    main()
