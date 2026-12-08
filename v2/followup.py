"""Runner for the frozen post hoc follow-up training matrix."""
import argparse
import copy
import csv
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
from scipy.stats import t as student_t, ttest_1samp

from . import aggregate, common, evaluate, matrix, train
from .common import ROOT, atomic_csv, atomic_json, read_csv, read_json, save_config, sha, utc
from .data import ImageDataset
from .models import build_model


MATRIX_PATH = ROOT / 'docs/exp_plan/06_followup_matrix.csv'
RUN_OUTPUTS = ROOT / 'results_v2/followup/runs'
LOG_OUTPUTS = ROOT / 'logs_v2/followup'
PRED_OUTPUTS = ROOT / 'results_v2/followup/preds'
TEST_CSV = ROOT / 'results_v2/followup/test_results_followup.csv'
CONTRAST_CSV = ROOT / 'results_v2/followup/contrasts_followup.csv'
RUNTIME_CSV = ROOT / 'results_v2/followup/runtime_latency.csv'
RUNTIME_SUMMARY = ROOT / 'results_v2/followup/runtime_latency_summary.json'
RUNTIME_ARCHS = ['mobilenet_v3_small', 'shufflenet_v2_x1_0', 'mobilenet_v2',
                 'efficientnet_b0', 'resnet18']
RUNTIME_COLUMNS = ['arch', 'device', 'variant', 'round', 'median_ms', 'iqr_ms', 'ips_b256',
                   'compile_s', 'max_abs_logit_diff', 'top1_agree', 'cpu_model', 'gpu_model',
                   'versions', 'measured_at_utc', 'shuffle_seed', 'status', 'error']


def prepare_run_link(run_id):
    """Route train.py's registered output root into the follow-up directory."""
    target = RUN_OUTPUTS / run_id
    link = common.RUNS / run_id
    target.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise RuntimeError(f'Run link points to an unexpected target: {link}')
    elif link.exists():
        raise RuntimeError(f'Refusing to use an existing run path: {link}')
    else:
        link.symlink_to(target, target_is_directory=True)
    return target


def run_one(row, max_minutes):
    run_id = row['run_id']
    seed = int(row['seeds'])
    cfg = matrix.resolve(row)
    out = prepare_run_link(run_id)
    config_path = out / 'followup_resolved_config.yaml'
    if config_path.exists():
        from .common import load_config
        if load_config(config_path) != cfg:
            raise RuntimeError(f'Resolved config changed for {run_id}')
    else:
        save_config(config_path, cfg)

    stdout_path = LOG_OUTPUTS / f'{run_id}.stdout.log'
    stderr_path = LOG_OUTPUTS / f'{run_id}.stderr.log'
    args = argparse.Namespace(config=str(config_path), run_id=run_id, seed=seed,
                              set=[], out_root='results_v2/runs',
                              max_minutes=max_minutes, stop_after_epoch=None)
    with stdout_path.open('a') as stdout_stream, stderr_path.open('a') as stderr_stream:
        with redirect_stdout(stdout_stream), redirect_stderr(stderr_stream):
            print(f'FOLLOWUP_TRAIN_START {run_id} {utc()}', flush=True)
            try:
                code = train.train(args)
            except Exception:
                traceback.print_exc(file=stderr_stream)
                stderr_stream.flush()
                raise
            print(f'FOLLOWUP_TRAIN_EXIT {run_id} code={code} {utc()}', flush=True)
    if code == 75:
        return 75
    summary_path = out / 'summary.json'
    if code != 0 or not summary_path.exists():
        raise RuntimeError(f'Training did not produce a successful summary for {run_id}')
    summary = read_json(summary_path)
    if summary.get('status') != 'SUCCEEDED' or summary.get('epochs_done') != 90:
        raise RuntimeError(f'Unexpected completion state for {run_id}')
    if sha(out / 'checkpoints/final.pt') != summary.get('final_ckpt_sha256'):
        raise RuntimeError(f'Final checkpoint hash mismatch for {run_id}')
    return 0


def validate_all_runs(rows):
    runs = []
    for row in rows:
        run_id = row['run_id']
        output = RUN_OUTPUTS / run_id
        summary = read_json(output / 'summary.json')
        if summary.get('status') != 'SUCCEEDED' or summary.get('epochs_done') != 90:
            raise RuntimeError(f'Run incomplete: {run_id}')
        checkpoint = output / 'checkpoints/final.pt'
        if sha(checkpoint) != summary.get('final_ckpt_sha256'):
            raise RuntimeError(f'Checkpoint mismatch: {run_id}')
        cfg = matrix.resolve(row)
        if summary.get('config') != cfg:
            raise RuntimeError(f'Resolved config mismatch: {run_id}')
        metrics = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
        if len(metrics) != 90 or metrics[-1]['epoch'] != 90:
            raise RuntimeError(f'Metric history incomplete: {run_id}')
        runs.append((row, summary, metrics))
    return runs


def selfcheck_e3():
    run_id = 'E3_mnv3s_V011x3_s42'
    prediction_path = ROOT / 'results_v2/preds' / f'{run_id}__test_clean.npz'
    with np.load(prediction_path) as saved:
        accuracy, macro_f1 = aggregate.metrics(saved['y_true'], saved['y_pred'], list(range(43)))
    row = next(row for row in read_csv(common.AGG / 'test_results.csv')
               if row['run_id'] == run_id and row['view'] == 'official_full')
    if abs(macro_f1 - float(row['macro_f1'])) > 1e-12:
        raise RuntimeError('E3 macro-F1 self-check failed.')
    return {'run_id': run_id, 'prediction_file': str(prediction_path.relative_to(ROOT)),
            'test_results_file': 'results_v2/aggregate/test_results.csv',
            'test_results_row': next(index for index, item in enumerate(read_csv(common.AGG / 'test_results.csv'), 2)
                                      if item['run_id'] == run_id and item['view'] == 'official_full'),
            'accuracy': accuracy, 'macro_f1': macro_f1, 'passed': True}


def evaluate_followup(rows):
    selfcheck = selfcheck_e3()
    if any(PRED_OUTPUTS.glob('*__test_clean.npz')) or TEST_CSV.exists():
        raise RuntimeError('Follow-up test output already exists, refusing overwrite.')
    PRED_OUTPUTS.mkdir(parents=True, exist_ok=True)
    result_rows = []
    for row in rows:
        run_id = row['run_id']
        summary = read_json(RUN_OUTPUTS / run_id / 'summary.json')
        checkpoint = RUN_OUTPUTS / run_id / 'checkpoints/final.pt'
        config = summary['config']
        dataset = ImageDataset(ROOT / 'data/manifests_v2/test.csv', config)
        evaluate.log_access(run_id, 'followup_eval')
        values = evaluate.infer(checkpoint, config, dataset)
        output = PRED_OUTPUTS / f'{run_id}__test_clean.npz'
        evaluate.save_npz(output, values)
        rows_for_run, _ = evaluate.result_rows(summary, values, utc())
        result_rows.extend(rows_for_run)
        print('FOLLOWUP_EVALUATED', run_id, flush=True)
    atomic_csv(TEST_CSV, evaluate.COLUMNS, result_rows)
    return selfcheck


def holm_adjust(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * float(pvalues[index]))
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def prediction_metrics(run_id, view):
    path = PRED_OUTPUTS / f'{run_id}__test_clean.npz'
    if not path.exists():
        path = ROOT / 'results_v2/preds' / f'{run_id}__test_clean.npz'
    with np.load(path) as saved:
        truth, prediction = saved['y_true'], saved['y_pred']
        if view == 'nonoverlap':
            excluded = {row['test']['sample_id'] for row in read_json(ROOT / 'results/overlap_allowlist.json')['overlaps']}
            mask = np.array([sid not in excluded for sid in saved['sample_id']])
            truth, prediction = truth[mask], prediction[mask]
        accuracy, macro_f1 = aggregate.metrics(truth, prediction, list(range(43)))
    return {'accuracy': accuracy, 'macro_f1': macro_f1}


def analyze_contrasts():
    seeds5 = [42, 2026, 3407, 1337, 9001]
    seeds10 = seeds5 + [314, 1618, 2718, 4242, 8086]
    specifications = {
        'FU1': ('E19_mnv3s_V100x3', 'E3_mnv3s_V000x3', seeds5),
        'FU2': ('E19_mnv3s_V111x3', 'E3_mnv3s_V011x3', seeds5),
        'D1': ('E19_mnv3s_V100x3', 'E2_mnv3s_V100', seeds5),
        'D2': ('E19_mnv3s_V111x3', 'E2_mnv3s_V111', seeds5),
    }
    views = ['official_full', 'nonoverlap']
    metrics = ['macro_f1', 'accuracy']
    definitions = {
        'FU1': 'E19 V100x3 minus E3 V000x3',
        'FU2': 'E19 V111x3 minus E3 V011x3',
        'FU3': '(E19 V100x3 minus E3 V000x3) minus (E19 V111x3 minus E3 V011x3)',
        'FU4': 'E2/E16 V111 minus E3/E20 V011x3, paired by seed',
        'D1': 'E19 V100x3 minus E2 V100',
        'D2': 'E19 V111x3 minus E2 V111',
        'D3': 'Original five-seed subset of FU4',
    }
    raw_rows = []
    for view in views:
        for metric in metrics:
            diffs_by_id = {}
            for contrast_id in ('FU1', 'FU2', 'D1', 'D2'):
                first, second, seeds = specifications[contrast_id]
                diffs_by_id[contrast_id] = [
                    prediction_metrics(f'{first}_s{seed}', view)[metric]
                    - prediction_metrics(f'{second}_s{seed}', view)[metric]
                    for seed in seeds]
            diffs_by_id['FU3'] = [a - b for a, b in zip(diffs_by_id['FU1'], diffs_by_id['FU2'])]
            diffs_by_id['FU4'] = [
                prediction_metrics(f'{"E2" if seed in seeds5 else "E16"}_mnv3s_V111_s{seed}', view)[metric]
                - prediction_metrics(f'{"E3" if seed in seeds5 else "E20"}_mnv3s_V011x3_s{seed}', view)[metric]
                for seed in seeds10]
            diffs_by_id['D3'] = diffs_by_id['FU4'][:5]
            adjusted = holm_adjust([float(ttest_1samp(diffs_by_id[key], 0).pvalue)
                                    for key in ('FU1', 'FU2', 'FU3', 'FU4')])
            holm = dict(zip(('FU1', 'FU2', 'FU3', 'FU4'), adjusted))
            for contrast_id, diffs in diffs_by_id.items():
                values = np.asarray(diffs, dtype=float)
                n = len(values)
                mean = float(values.mean())
                sd = float(values.std(ddof=1))
                half = float(student_t.ppf(.975, n - 1) * sd / np.sqrt(n))
                test = ttest_1samp(values, 0)
                raw_rows.append({'contrast_id': contrast_id, 'family': 'followup', 'definition': definitions[contrast_id],
                    'dataset': 'gtsrb', 'view': view, 'metric': metric, 'n': n,
                    'seeds': ';'.join(map(str, seeds10 if n == 10 else seeds5)),
                    'diffs': ';'.join(format(float(value), '.17g') for value in values),
                    'diffs_pp': ';'.join(format(float(value * 100), '.17g') for value in values),
                    'mean_diff': mean, 'mean_diff_pp': mean * 100, 'sd_diff': sd,
                    'ci_low': mean - half, 'ci_high': mean + half,
                    'ci_low_pp': (mean - half) * 100, 'ci_high_pp': (mean + half) * 100,
                    't': float(test.statistic), 'df': n - 1, 'p_raw': float(test.pvalue),
                    'p_holm': holm.get(contrast_id, ''), 'n_positive': int((values > 0).sum()),
                    'source_files': 'results_v2/followup/test_results_followup.csv;results_v2/aggregate/test_results.csv'})
    if CONTRAST_CSV.exists():
        raise RuntimeError('Refusing to overwrite contrasts_followup.csv.')
    columns = ['contrast_id', 'family', 'definition', 'dataset', 'view', 'metric', 'n', 'seeds',
               'diffs', 'diffs_pp', 'mean_diff', 'mean_diff_pp', 'sd_diff', 'ci_low', 'ci_high',
               'ci_low_pp', 'ci_high_pp', 't', 'df', 'p_raw', 'p_holm', 'n_positive', 'source_files']
    atomic_csv(CONTRAST_CSV, columns, raw_rows)
    return raw_rows


def runtime_name():
    for line in open('/proc/cpuinfo'):
        if line.startswith('model name'):
            return line.split(':', 1)[1].strip()
    return 'unknown'


class OrtRunner:
    """Prepared ORT call with a fixed-shape, pre-bound input tensor."""
    def __init__(self, session, input_name, output_name, tensor, use_cuda):
        self.session = session
        self.tensor = tensor
        self.input_name = input_name
        self.output_name = output_name
        self.use_cuda = use_cuda
        self.binding = None
        if use_cuda:
            self.binding = session.io_binding()
            self.binding.bind_input(input_name, 'cuda', tensor.device.index or 0,
                                    np.float32, tuple(tensor.shape), tensor.data_ptr())
            self.binding.bind_output(output_name, 'cuda', tensor.device.index or 0)

    def __call__(self, tensor):
        if tensor.shape != self.tensor.shape or tensor.data_ptr() != self.tensor.data_ptr():
            raise RuntimeError('ORT benchmark requires the pre-bound input tensor.')
        if self.use_cuda:
            self.session.run_with_iobinding(self.binding)
            return None
        return self.session.run([self.output_name], {self.input_name: tensor.numpy()})[0]

    def output_for_check(self):
        if self.use_cuda:
            self(self.tensor)
            return self.binding.copy_outputs_to_cpu()[0]
        return self(self.tensor)


class ProviderUnavailable(RuntimeError):
    pass


def create_ort_session(model, sample, variant, onnx, onnxruntime):
    import torch

    export_directory = tempfile.TemporaryDirectory(prefix='followup_onnx_')
    model_path = Path(export_directory.name) / 'model.onnx'
    export_model = copy.deepcopy(model).cpu().eval()
    sample_cpu = torch.zeros(tuple(sample.shape), dtype=torch.float32)
    torch.onnx.export(export_model, sample_cpu, str(model_path), opset_version=17,
                      input_names=['input'], output_names=['logits'], dynamo=False)
    onnx.checker.check_model(str(model_path))
    options = onnxruntime.SessionOptions()
    if variant == 'ort_cpu_fp32':
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        providers = ['CPUExecutionProvider']
    elif variant == 'ort_cuda_fp32':
        providers = ['CUDAExecutionProvider']
    else:
        providers = [('TensorrtExecutionProvider', {'trt_fp16_enable': True}),
                     'CUDAExecutionProvider']
    session = onnxruntime.InferenceSession(str(model_path), sess_options=options,
                                           providers=providers)
    if variant == 'ort_trt_fp16' and 'TensorrtExecutionProvider' not in session.get_providers():
        export_directory.cleanup()
        raise ProviderUnavailable('TensorRT provider failed to load required TensorRT libraries.')
    return export_directory, session


def runtime_measure_variant(arch, device_name, variant, round_number, shuffle_seed):
    import torch
    from . import efficiency

    device = torch.device('cuda' if device_name == 'gpu' else 'cpu')
    cpu_model = runtime_name()
    gpu_model = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''
    try:
        import onnx
        import onnxruntime
        onnx_version, ort_version = onnx.__version__, onnxruntime.__version__
    except ImportError:
        onnx_version = ort_version = None
    versions = json.dumps({'torch': torch.__version__, 'torchvision': __import__('torchvision').__version__,
                           'onnx': onnx_version, 'onnxruntime': ort_version}, sort_keys=True)
    torch.manual_seed(1)
    model = build_model(arch, False, 43).eval().to(device)
    torch.manual_seed(0)
    x = torch.randn(1, 3, 128, 128, device=device)
    with torch.inference_mode():
        baseline = model(x).float()
    candidate = model
    input_tensor = x
    compile_seconds = ''
    status = 'OK'
    error = ''
    temporary = None
    median = iqr = maximum_difference = ''
    top1_agree = ips = ''
    try:
        if variant == 'eager_fp16':
            candidate = copy.deepcopy(model).half()
            input_tensor = x.half()
        elif variant in ('compile_fp32', 'compile_fp32_default'):
            mode = 'reduce-overhead' if variant == 'compile_fp32' else None
            candidate = torch.compile(copy.deepcopy(model), **({'mode': mode} if mode else {}))
            compile_start = time.perf_counter()
            with torch.inference_mode():
                for _ in range(3):
                    candidate(x)
                if device_name == 'gpu':
                    torch.cuda.synchronize()
            compile_seconds = time.perf_counter() - compile_start
        if variant.startswith('ort_'):
            import onnx
            import onnxruntime
            versions = json.dumps({'torch': torch.__version__,
                'torchvision': __import__('torchvision').__version__,
                'onnx': onnx.__version__, 'onnxruntime': onnxruntime.__version__}, sort_keys=True)
            temporary, session = create_ort_session(model, x, variant, onnx, onnxruntime)
            candidate = OrtRunner(session, 'input', 'logits', x, device_name == 'gpu')
            actual = torch.from_numpy(candidate.output_for_check()).to(device).float()
            maximum_difference = float((actual - baseline).abs().max().item())
            top1_agree = bool(actual.argmax(1).item() == baseline.argmax(1).item())
            median, iqr = efficiency.latency(candidate, x, device_name == 'gpu')
        else:
            with torch.inference_mode():
                actual = candidate(input_tensor).float()
            maximum_difference = float((actual - baseline).abs().max().item())
            top1_agree = bool(actual.argmax(1).item() == baseline.argmax(1).item())
            median, iqr = efficiency.latency(candidate, input_tensor, device_name == 'gpu')
        ips = ''
        if device_name == 'gpu' and variant in ('eager_fp32', 'compile_fp32'):
            batch = torch.randn(256, 3, 128, 128, device=device, dtype=input_tensor.dtype)
            ips = efficiency.throughput(candidate, batch)
        if device_name == 'gpu' and variant == 'ort_cuda_fp32':
            batch = torch.randn(256, 3, 128, 128, device=device)
            throughput_dir, throughput_session = create_ort_session(model, batch, variant,
                                                                      onnx, onnxruntime)
            throughput_runner = OrtRunner(throughput_session, 'input', 'logits', batch, True)
            ips = efficiency.throughput(throughput_runner, batch)
            throughput_dir.cleanup()
    except ProviderUnavailable as exception:
        median = iqr = maximum_difference = ''
        top1_agree = ''
        ips = ''
        status = 'UNAVAILABLE'
        error = str(exception)
    except Exception as exception:
        median = iqr = maximum_difference = ''
        top1_agree = ''
        ips = ''
        status = 'FAILED'
        error = f'{type(exception).__name__}: {exception}'[:1000]
    finally:
        if temporary is not None:
            temporary.cleanup()
    return {'arch': arch, 'device': device_name, 'variant': variant, 'round': round_number,
            'median_ms': median, 'iqr_ms': iqr, 'ips_b256': ips, 'compile_s': compile_seconds,
            'max_abs_logit_diff': maximum_difference, 'top1_agree': top1_agree,
            'cpu_model': cpu_model, 'gpu_model': gpu_model, 'versions': versions,
            'measured_at_utc': utc(), 'shuffle_seed': shuffle_seed, 'status': status, 'error': error}


def runtime_round(round_number):
    import torch

    torch.set_num_threads(1)
    output = ROOT / 'results_v2/followup' / f'runtime_round_{round_number}.csv'
    if output.exists():
        raise RuntimeError(f'Refusing to overwrite {output}')
    rng = random.Random(20261205 + round_number)
    rows = []
    unavailable = []
    try:
        import onnx
        import onnxruntime
        providers = onnxruntime.get_available_providers()
        ort_versions = {'onnx': onnx.__version__, 'onnxruntime': onnxruntime.__version__}
    except ImportError as exception:
        providers = []
        ort_versions = {'onnx': None, 'onnxruntime': None, 'reason': str(exception)}
    for arch in RUNTIME_ARCHS:
        for device_name in ('gpu', 'cpu'):
            if device_name == 'gpu' and not torch.cuda.is_available():
                raise RuntimeError('GPU unavailable during runtime benchmark.')
            variants = (['eager_fp32', 'eager_fp16', 'compile_fp32', 'compile_fp32_default',
                         'ort_cuda_fp32', 'ort_trt_fp16'] if device_name == 'gpu'
                        else ['eager_fp32', 'ort_cpu_fp32', 'compile_fp32'])
            rng.shuffle(variants)
            shuffle_seed = 20261205 + round_number
            for variant in variants:
                if variant.startswith('ort_'):
                    available = bool(providers) and (
                        ('cuda' in variant and 'CUDAExecutionProvider' in providers) or
                        ('trt' in variant and 'TensorrtExecutionProvider' in providers) or
                        ('cpu' in variant and 'CPUExecutionProvider' in providers))
                    if not available:
                        reason = f'onnx/onnxruntime unavailable or required provider absent: {providers}'
                        unavailable.append({'arch': arch, 'device': device_name,
                                            'variant': variant, 'round': round_number,
                                            'reason': reason, **ort_versions})
                        rows.append({'arch': arch, 'device': device_name, 'variant': variant,
                                     'round': round_number, 'median_ms': '', 'iqr_ms': '',
                                     'ips_b256': '', 'compile_s': '', 'max_abs_logit_diff': '',
                                     'top1_agree': '', 'cpu_model': runtime_name(),
                                     'gpu_model': torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',
                                     'versions': json.dumps({'torch': torch.__version__, **ort_versions}),
                                     'measured_at_utc': utc(), 'shuffle_seed': shuffle_seed,
                                     'status': 'UNAVAILABLE', 'error': reason})
                        continue
                row = runtime_measure_variant(arch, device_name, variant, round_number, shuffle_seed)
                rows.append(row)
                if row['status'] == 'UNAVAILABLE':
                    unavailable.append({'arch': arch, 'device': device_name,
                                         'variant': variant, 'round': round_number,
                                         'reason': row['error'], **ort_versions})
                print('RUNTIME_MEASURED', round_number, arch, device_name, variant, row['status'], flush=True)
    atomic_csv(output, RUNTIME_COLUMNS, rows)
    atomic_json(ROOT / 'results_v2/followup' / f'runtime_round_{round_number}_unavailable.json', unavailable)
    return 0


def run_runtime():
    if RUNTIME_CSV.exists() or RUNTIME_SUMMARY.exists():
        raise RuntimeError('Runtime outputs exist, refusing to overwrite.')
    LOG_OUTPUTS.mkdir(parents=True, exist_ok=True)
    round_files = []
    unavailable = []
    with common.lock(ROOT / 'logs_v2/gpu_train.lock'):
        for round_number in range(1, 4):
            command = [sys.executable, '-B', '-m', 'v2.followup', '--runtime-round', str(round_number)]
            environment = dict(os.environ)
            environment['OMP_NUM_THREADS'] = '1'
            stdout_path = LOG_OUTPUTS / f'runtime_round_{round_number}.stdout.log'
            stderr_path = LOG_OUTPUTS / f'runtime_round_{round_number}.stderr.log'
            with stdout_path.open('w') as stdout_stream, stderr_path.open('w') as stderr_stream:
                result = subprocess.run(command, cwd=ROOT, env=environment,
                                        stdout=stdout_stream, stderr=stderr_stream)
            if result.returncode:
                raise RuntimeError(f'Runtime round {round_number} failed, see {stderr_path}')
            round_file = ROOT / 'results_v2/followup' / f'runtime_round_{round_number}.csv'
            round_files.append(round_file)
            unavailable_file = round_file.with_name(f'runtime_round_{round_number}_unavailable.json')
            unavailable.extend(read_json(unavailable_file))
    rows = [row for path in round_files for row in read_csv(path)]
    atomic_csv(RUNTIME_CSV, RUNTIME_COLUMNS, rows)
    summary = []
    keys = sorted({(row['arch'], row['device'], row['variant']) for row in rows})
    for arch, device_name, variant in keys:
        selected = [row for row in rows if (row['arch'], row['device'], row['variant']) == (arch, device_name, variant)
                    and row['status'] == 'OK']
        if not selected:
            continue
        medians = [float(row['median_ms']) for row in selected]
        summary.append({'arch': arch, 'device': device_name, 'variant': variant,
                        'median_of_round_medians_ms': float(np.median(medians)),
                        'round_range_ms': float(max(medians) - min(medians)),
                        'round_medians_ms': medians})
    baseline = read_csv(common.AGG / 'efficiency.csv')
    ratios = []
    for arch in RUNTIME_ARCHS:
        measured = [float(row['median_ms']) for row in rows if row['arch'] == arch and row['device'] == 'cpu'
                    and row['variant'] == 'eager_fp32' and row['status'] == 'OK']
        old = [float(row['cpu_ms_median']) for row in baseline if row['arch'] == arch
               and row['module'] == 'M000' and int(row['input_size']) == 128]
        ratios.append({'arch': arch, 'retested_cpu_median_ms': float(np.median(measured)) if measured else None,
                       'efficiency_csv_cpu_median_ms': old[0] if old else None,
                       'ratio': float(np.median(measured)) / old[0] if measured and old else None})
    atomic_json(RUNTIME_SUMMARY, {'rows_file': 'results_v2/followup/runtime_latency.csv',
                                  'summary': summary, 'unavailable_variants': unavailable,
                                  'baseline_ratio_vs_efficiency_csv': ratios})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-minutes', type=float, default=12)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--runtime', action='store_true')
    parser.add_argument('--runtime-round', type=int)
    args = parser.parse_args()
    if not (args.status or args.evaluate or args.analyze) and args.max_minutes <= 0:
        parser.error('--max-minutes must be positive')
    os.chdir(ROOT)
    common.MATRIX = MATRIX_PATH
    rows = [row for row in common.matrix_rows() if row['kind'] == 'train']
    if len(rows) != 15:
        raise RuntimeError(f'Expected 15 follow-up rows, found {len(rows)}')
    if args.evaluate:
        validate_all_runs(rows)
        LOG_OUTPUTS.mkdir(parents=True, exist_ok=True)
        with (LOG_OUTPUTS / 'task1_eval.stdout.log').open('a') as stdout_stream, \
                (LOG_OUTPUTS / 'task1_eval.stderr.log').open('a') as stderr_stream:
            with redirect_stdout(stdout_stream), redirect_stderr(stderr_stream):
                print('GTSRB_METRIC_SELFCHECK', json.dumps(selfcheck_e3()), flush=True)
                evaluate_followup(rows)
        return 0
    if args.analyze:
        LOG_OUTPUTS.mkdir(parents=True, exist_ok=True)
        with (LOG_OUTPUTS / 'task1_analysis.stdout.log').open('a') as stdout_stream, \
                (LOG_OUTPUTS / 'task1_analysis.stderr.log').open('a') as stderr_stream:
            with redirect_stdout(stdout_stream), redirect_stderr(stderr_stream):
                analyze_contrasts()
        return 0
    if args.runtime_round is not None:
        return runtime_round(args.runtime_round)
    if args.runtime:
        run_runtime()
        return 0
    if args.status:
        statuses = []
        for row in rows:
            path = RUN_OUTPUTS / row['run_id'] / 'summary.json'
            statuses.append({'run_id': row['run_id'],
                             'status': read_json(path).get('status', 'UNKNOWN') if path.exists() else 'PENDING'})
        print(__import__('json').dumps(statuses, indent=2))
        return 0

    deadline = time.monotonic() + args.max_minutes * 60
    LOG_OUTPUTS.mkdir(parents=True, exist_ok=True)
    for row in rows:
        remaining = (deadline - time.monotonic()) / 60
        if remaining <= 0.5:
            print('next_action=CONTINUE')
            return 75
        run_id = row['run_id']
        summary = RUN_OUTPUTS / run_id / 'summary.json'
        if summary.exists():
            saved = read_json(summary)
            if saved.get('status') == 'SUCCEEDED' and saved.get('epochs_done') == 90:
                if sha(RUN_OUTPUTS / run_id / 'checkpoints/final.pt') != saved['final_ckpt_sha256']:
                    raise RuntimeError(f'Checkpoint integrity failure: {run_id}')
                continue
            if saved.get('status') == 'FAILED_DIVERGED':
                raise RuntimeError(f'Run diverged and must not be reseeded: {run_id}')
        print('RUN ' + run_id, flush=True)
        code = run_one(row, max(0.5, remaining - 0.25))
        if code == 75:
            print('next_action=CONTINUE run=' + run_id, flush=True)
            return 75
    print('FOLLOWUP_TRAINING_COMPLETE', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
