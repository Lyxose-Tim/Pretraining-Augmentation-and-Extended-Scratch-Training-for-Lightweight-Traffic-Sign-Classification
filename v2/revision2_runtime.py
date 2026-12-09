"""Registered post hoc revision 2 profiling, timing, and fidelity measurements."""

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
from datetime import datetime
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import torch

from . import common, data, efficiency, evaluate, followup
from .aggregate import metrics
from .models import build_model, from_config


ROOT = common.ROOT
OUT = ROOT / "results_v2/revision2"
ARCHS = followup.RUNTIME_ARCHS
SMALL_ARCHS = ("mobilenet_v3_small", "resnet18")
GPU_VARIANTS = ("eager_fp32", "compile_fp32", "ort_cuda_fp32")
RUN = "E2_mnv3s_V111_s42"
LABELS = list(range(43))


def query_gpu(fields, compute=False):
    category = "compute-apps" if compute else "gpu"
    return subprocess.check_output(
        ["nvidia-smi", f"--query-{category}={fields}", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()


def snapshot():
    frequencies = []
    for filename in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
        frequencies.append(int(filename.read_text().strip()))
    own_pid = str(os.getpid())
    compute = query_gpu("pid,process_name,used_memory", compute=True)
    others = [line for line in compute.splitlines() if line.split(",", 1)[0].strip() != own_pid]
    snapshot = dict(utc=common.utc(), gpu=query_gpu("clocks.sm,clocks.mem,power.draw,temperature.gpu,pstate"),
                    gpu_fields="sm_clock_mhz,mem_clock_mhz,power_w,temperature_c,pstate",
                    cpu_mean_khz=float(np.mean(frequencies)) if frequencies else None,
                    other_gpu_processes=others)
    if others:
        raise RuntimeError(f"Other GPU processes present during the exclusive measurement: {others}")
    return json.dumps(snapshot, separators=(",", ":"))


def save(file, key, row):
    path = OUT / file
    common.append_unique(path, list(row), [row], key)
    identity = " ".join(f"{field}={row[field]}" for field in key)
    print(f"RUNTIME_DONE {file} {identity}", flush=True)


def measured(file, key, identity, operation):
    path = OUT / file
    ident = tuple(str(identity[k]) for k in key)
    if path.exists() and any(tuple(row[k] for k in key) == ident for row in common.read_csv(path)):
        return
    before = snapshot()
    values = operation()
    after = snapshot()
    save(file, key, {**identity, **values, "before": before, "after": after})


def synthetic(arch, batch, size, variant):
    is_gpu = variant not in ("ort_cpu_fp32", "cpu_eager_fp32")
    device = torch.device("cuda" if is_gpu else "cpu")
    torch.manual_seed(1)
    model = build_model(arch, False, 43).eval().to(device)
    torch.manual_seed(0)
    x = torch.randn(batch, 3, size, size, device=device)
    return model, x, is_gpu


@contextmanager
def candidate(model, x, variant, *, threads=1, graph_opt="ORT_ENABLE_ALL"):
    started = time.perf_counter()
    if variant.startswith("ort_"):
        import onnx
        import onnxruntime as ort

        gpu = variant == "ort_cuda_fp32"
        provider = "CUDAExecutionProvider" if gpu else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"{provider} is unavailable")
        with tempfile.TemporaryDirectory(prefix="revision2_onnx_") as tmp:
            source = Path(tmp) / "model.onnx"
            optimized = Path(tmp) / "optimized.onnx"
            cpu_model = copy.deepcopy(model).cpu().eval()
            torch.onnx.export(cpu_model, torch.zeros_like(x, device="cpu"), str(source), opset_version=17,
                              input_names=["input"], output_names=["logits"], dynamo=False)
            onnx.checker.check_model(str(source))
            options = ort.SessionOptions()
            options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, graph_opt)
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            if not gpu:
                options.optimized_model_filepath = str(optimized)
            session = ort.InferenceSession(str(source), sess_options=options, providers=[provider])
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"Requested {provider}, got {session.get_providers()}")
            runner = followup.OrtRunner(session, "input", "logits", x, gpu)
            elapsed = time.perf_counter() - started
            nodes = len(onnx.load(str(optimized)).graph.node) if optimized.is_file() else ""
            yield runner, elapsed, nodes
    elif variant.startswith("compile_"):
        mode = {"mode": "reduce-overhead"} if variant == "compile_fp32" else {}
        compiled = torch.compile(model, **mode)
        with torch.inference_mode():
            for _ in range(3):
                compiled(x)
            torch.cuda.synchronize()
        yield compiled, time.perf_counter() - started, ""
    else:
        yield model, "", ""


def time_variant(arch, batch, size, variant, threads=1, graph_opt="ORT_ENABLE_ALL", *, throughput=False):
    model, x, is_gpu = synthetic(arch, batch, size, variant)
    with candidate(model, x, variant, threads=threads, graph_opt=graph_opt) as (forward, setup, nodes):
        if throughput:
            rate = efficiency.throughput(forward, x)
            batch_ms, iqr = 1000 * batch / rate, ""
        else:
            batch_ms, iqr = efficiency.latency(forward, x, is_gpu)
            rate = ""
        return dict(batch_ms=batch_ms, image_ms=batch_ms / batch, iqr_ms=iqr, images_per_s=rate,
                    compile_or_export_s=setup, optimized_nodes=nodes)


def sweep():
    path = OUT / "runtime_batch_sweep.csv"
    for arch, variant, batch in product(ARCHS, GPU_VARIANTS, (1, 2, 4, 8, 16, 32, 64, 128, 256)):
        def run():
            result = time_variant(arch, batch, 128, variant, throughput=batch >= 16)
            if variant == "eager_fp32" and batch > 1:
                previous = [row for row in common.read_csv(path)
                            if row["arch"] == arch and row["variant"] == variant]
                baseline = float(next(row["batch_ms"] for row in previous if row["batch"] == "1"))
                first = (result["batch_ms"] > 1.5 * baseline and
                         not any(row["first_above_1_5x"] == "1" for row in previous))
            else:
                first = False
            return {**result, "first_above_1_5x": int(first)}

        measured(path.name, ["arch", "variant", "batch"],
                 dict(arch=arch, variant=variant, batch=batch), run)


def operator_category(name):
    name = name.lower()
    if "depthwise" in name or "dwconv" in name:
        return "depthwise_conv"
    if re.search(r"conv|cudnn|implicit_gemm", name):
        return "conv"
    if re.search(r"batch_norm|batchnorm|\bbn\b", name):
        return "bn"
    if re.search(r"relu|sigmoid|hardswish|silu|gelu|activation", name):
        return "activation"
    if "pool" in name or "squeeze" in name:
        return "se_pool"
    if re.search(r"linear|\bmm\b|sgemm|gemv|cublas", name):
        return "linear"
    return "other"


def profile_arch(arch, variant):
    model, x, _ = synthetic(arch, 1, 128, variant)
    with candidate(model, x, variant) as (forward, setup, _):
        with torch.inference_mode():
            for _ in range(100):
                forward(x)
            torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            with torch.inference_mode():
                for _ in range(50):
                    with torch.profiler.record_function("revision2_forward"):
                        forward(x)
                        torch.cuda.synchronize()
        with tempfile.TemporaryDirectory(prefix="revision2_profile_") as temporary:
            trace = Path(temporary) / "profile.json"
            profiler.export_chrome_trace(str(trace))
            events = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel" and event.get("ph") == "X"]
    # Kineto emits both a host annotation and a projected GPU annotation for
    # each record_function. Only the host annotation measures wall time.
    scopes = [
        event for event in events
        if event.get("name") == "revision2_forward"
        and event.get("cat") == "user_annotation"
        and event.get("ph") == "X"
    ]
    if not kernels or len(scopes) != 50:
        raise RuntimeError(
            f"Incomplete CUDA profiling trace for {arch} {variant}: "
            f"{len(scopes)}/50 host forward annotations and {len(kernels)} CUDA kernels"
        )
    kernel_us = sum(event["dur"] for event in kernels)
    wall_us = sum(event["dur"] for event in scopes)
    cpu_dispatch_us = sum(event.self_cpu_time_total for event in profiler.events()
                          if event.device_type == torch.autograd.DeviceType.CPU and event.name.startswith("aten::"))
    categories = Counter()
    # Use deepest ATen affiliation where present, or the kernel name for captured/fused launches.
    cpu_names = {event["args"]["External id"]: event["name"] for event in events
                 if event.get("cat") == "cpu_op" and "External id" in event.get("args", {})}
    for event in kernels:
        key = event.get("args", {}).get("External id")
        descriptor = f"{cpu_names.get(key, '')} {event['name']}"
        categories[operator_category(descriptor)] += event["dur"]
    return dict(forwards=50, kernels_per_forward=len(kernels) / 50, gpu_kernel_us=kernel_us / 50,
                cpu_operator_self_us=cpu_dispatch_us / 50, wall_us=wall_us / 50,
                gpu_idle_fraction=1 - kernel_us / wall_us, compile_s=setup,
                kernel_classification="linked ATen op or CUDA kernel name; unclassified kernels remain other",
                **{f"kernel_share_{key}": categories[key] / kernel_us
                   for key in ("conv", "depthwise_conv", "bn", "activation", "se_pool", "linear", "other")})


def profiling():
    for arch, variant in product(ARCHS, ("eager_fp32", "compile_fp32")):
        measured("runtime_profile.csv", ["arch", "variant"], dict(arch=arch, variant=variant),
                 lambda: profile_arch(arch, variant))


def cpu_threads():
    settings = (("cpu_eager_fp32", ""), ("ort_cpu_fp32", "ORT_DISABLE_ALL"),
                ("ort_cpu_fp32", "ORT_ENABLE_ALL"))
    for arch, threads, (variant, optimization) in product(SMALL_ARCHS, (1, 2, 4, 8), settings):
        def run():
            torch.set_num_threads(threads)
            result = time_variant(arch, 1, 128, variant, threads, optimization)
            ops = ""
            if variant == "cpu_eager_fp32":
                model, x, _ = synthetic(arch, 1, 128, variant)
                with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    model(x)
                ops = sum(evt.name.startswith("aten::") for evt in prof.events())
            return {**result, "eager_aten_operator_count": ops, "torch_threads": torch.get_num_threads(),
                    "ort_intra_op_threads": threads if variant == "ort_cpu_fp32" else "",
                    "ort_inter_op_threads": 1 if variant == "ort_cpu_fp32" else ""}

        measured("runtime_cpu_threads.csv", ["arch", "threads", "variant", "graph_optimization"],
                 dict(arch=arch, threads=threads, variant=variant, graph_optimization=optimization), run)


def sessions(number):
    path = OUT / "runtime_sessions.csv"
    entries = common.read_csv(path) if path.exists() else []
    current = [row for row in entries if int(row["session"]) == number]
    if current:
        raise RuntimeError(f"Session {number} already exists; do not merge independent session processes")
    started = common.utc()
    if number > 1:
        previous = [row["session_started_utc"] for row in entries if int(row["session"]) == number - 1]
        if not previous or (datetime.fromisoformat(started) - datetime.fromisoformat(previous[0])).total_seconds() < 7200:
            raise RuntimeError("E4 requires at least two hours between independent session starts")
    # Redirect the original efficiency entry point into a revision-only result folder.
    registered = OUT / "runtime_session_registered" / str(number)
    command = ("import sys; from pathlib import Path; from v2 import efficiency; "
               "efficiency.AGG = Path(sys.argv[1]); "
               "sys.argv = [sys.argv[0], '--archs', sys.argv[2], '--input-sizes', '128']; "
               "raise SystemExit(efficiency.main())")
    subprocess.run([sys.executable, "-B", "-c", command, str(registered), ",".join(ARCHS)],
                   cwd=ROOT, check=True)
    retest = {row["arch"]: row for row in common.read_csv(registered / "efficiency.csv")}
    previous_base = {row["arch"]: row for row in common.read_csv(common.AGG / "efficiency.csv")
                     if row["module"] == "M000" and row["input_size"] == "128"}
    with common.lock(ROOT / "logs_v2/gpu_train.lock"):
        for arch, variant in product(ARCHS, ("eager_fp32", "compile_fp32", "cpu_eager_fp32", "ort_cpu_fp32")):
            def run():
                original_field = "gpu_ms_b1_median" if variant in ("eager_fp32", "compile_fp32") else "cpu_ms_median"
                return {**time_variant(arch, 1, 128, variant), "session_started_utc": started,
                        "registered_retest_ms": retest[arch][original_field],
                        "registered_old_ms": previous_base[arch][original_field]}

            measured(path.name, ["session", "arch", "variant"],
                     dict(session=number, arch=arch, variant=variant), run)


def end_to_end(sample_id):
    manifest = common.read_csv(ROOT / "data/manifests_v2/test.csv")
    row = next(row for row in manifest if row["sample_id"] == sample_id)
    with Image.open(row["path"]) as source:
        image = source.convert("RGB")
    transform = data.image_transform({"input_size": 128})
    for arch, variant in product(SMALL_ARCHS, ("eager_fp32", "compile_fp32")):
        def run():
            model, x, _ = synthetic(arch, 1, 128, variant)
            with candidate(model, x, variant) as (model_call, setup, _):
                def forward(_):
                    image_tensor = transform(image).unsqueeze(0).to("cuda")
                    return model_call(image_tensor).argmax(dim=1).cpu()

                median, iqr = efficiency.latency(forward, x, True)
                return dict(median_ms=median, iqr_ms=iqr, compile_s=setup, width=image.width, height=image.height)

        measured("runtime_end2end.csv", ["arch", "variant", "sample_id"],
                 dict(arch=arch, variant=variant, sample_id=sample_id), run)


def fidelity(batch):
    summary = common.read_json(common.RUNS / RUN / "summary.json")
    path = common.RUNS / RUN / "checkpoints/final.pt"
    if common.sha(path) != summary["final_ckpt_sha256"]:
        raise RuntimeError("E6 checkpoint changed")
    model = from_config(summary["config"], pretrained=False).eval().cuda()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    dataset = data.ImageDataset(ROOT / summary["config"]["test_manifest"], summary["config"])
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=4)
    baseline_path = ROOT / "results_v2/preds" / f"{RUN}__test_clean.npz"
    with np.load(baseline_path) as baseline:
        recorded = dict(zip(baseline["sample_id"], zip(baseline["y_true"], baseline["y_pred"])))
    # The frozen NPZ contains probabilities but not logits. Record a single
    # independent eager forward pass for the logits-only reference.
    reference, reference_ids = [], []
    evaluate.log_access(RUN, "revision2_eval")
    with torch.inference_mode():
        for x, _, ids in loader:
            reference.append(model(x.cuda()).cpu().numpy())
            reference_ids.extend(ids)
    reference = np.concatenate(reference)
    if len(reference_ids) != 12630 or set(reference_ids) != set(recorded):
        raise RuntimeError("E6 eager reference does not align with the archived test predictions")
    truth, original = np.array([recorded[sid] for sid in reference_ids]).T
    original_macro = metrics(truth, original, LABELS)[1]
    fixed_cpu = torch.zeros(batch, 3, 128, 128, dtype=torch.float32)
    for variant in ("eager_fp16", "compile_fp32", "compile_fp32_default", "ort_cuda_fp32", "ort_cpu_fp32"):
        def run():
            gpu = variant != "ort_cpu_fp32"
            active_model = copy.deepcopy(model)
            fixed = fixed_cpu.to("cuda" if gpu else "cpu")
            if variant == "eager_fp16":
                active_model.half()
                fixed = fixed.half()
            evaluate.log_access(RUN, "revision2_eval")
            logits, observed_ids = [], []
            with candidate(active_model, fixed, variant) as (runner, _, _), torch.inference_mode():
                for x, _, ids in loader:
                    n = len(ids)
                    fixed[:n].copy_(x)
                    if n < batch:
                        fixed[n:].zero_()
                    values = runner.output_for_check() if variant.startswith("ort_") else runner(fixed).float().cpu().numpy()
                    logits.append(values[:n].copy())
                    observed_ids.extend(ids)
            values = np.concatenate(logits)
            if observed_ids != reference_ids or not np.isfinite(values).all():
                raise RuntimeError(f"E6 invalid or misaligned logits for {variant}")
            top1 = values.argmax(1)
            delta = metrics(truth, top1, LABELS)[1] - original_macro
            return dict(n=len(truth), top1_agreement=float(np.mean(top1 == original)),
                        disagreeing_images=int(np.count_nonzero(top1 != original)), macro_f1_difference=delta,
                        macro_f1_difference_pp=delta * 100, max_abs_logit_difference=float(np.abs(values-reference).max()),
                        rerun_eager_archive_top1_agreement=float(np.mean(reference.argmax(1) == original)),
                        logit_reference="audited separate eager_fp32 pass; archived NPZ contains no logits",
                        baseline_source=baseline_path.relative_to(ROOT).as_posix())

        measured("runtime_fidelity.csv", ["run_id", "variant", "batch"],
                 dict(run_id=RUN, variant=variant, batch=batch), run)


def resolution():
    path = common.AGG / "test_results.csv"
    rows = {row["run_id"]: row for row in common.read_csv(path) if row["view"] == "official_full"}
    for size, variant in product((96, 128, 160, 224), ("eager_fp32", "compile_fp32", "ort_cpu_fp32")):
        def run():
            arm = "E2_mnv3s_V111" if size == 128 else f"E12_mnv3s_V111_res{size}"
            run_ids = [f"{arm}_s{seed}" for seed in common.FORMAL_SEEDS]
            f1 = np.array([float(rows[run]["macro_f1"]) for run in run_ids])
            return {**time_variant("mobilenet_v3_small", 1, size, variant),
                    "macro_f1_mean": f1.mean(), "macro_f1_sd": f1.std(ddof=1),
                    "accuracy_source": f"{path.relative_to(ROOT).as_posix()}: " + ";".join(run_ids)}

        measured("runtime_resolution.csv", ["size", "variant"], dict(size=size, variant=variant), run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("E1", "E2", "E3", "E4", "E5", "E6", "E7"))
    parser.add_argument("--session", type=int, choices=(1, 2, 3))
    parser.add_argument("--sample-id")
    parser.add_argument("--batch", type=int, choices=(1, 64), default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.step == "E4":
        if args.session is None:
            parser.error("E4 requires --session")
        sessions(args.session)
        return
    if args.step == "E5" and args.sample_id is None:
        parser.error("E5 requires the locally selected --sample-id")
    tasks = {"E1": profiling, "E2": sweep, "E3": cpu_threads, "E5": lambda: end_to_end(args.sample_id),
             "E6": lambda: fidelity(args.batch), "E7": resolution}
    with common.lock(ROOT / "logs_v2/gpu_train.lock"):
        snapshot()
        if args.step == "E6":
            with common.lock(ROOT / "logs_v2/test_access.lock"):
                tasks[args.step]()
        else:
            tasks[args.step]()


if __name__ == "__main__":
    main()
