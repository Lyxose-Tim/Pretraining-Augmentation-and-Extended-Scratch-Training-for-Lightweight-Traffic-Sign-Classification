"""Standard-library-only G0a environment/asset gate (approved ruling F03).

Read-only toward v1. No training, image decoding, or test inference.
S0.2 commits this script only after S0.1 passes.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
MIN_FREE_BYTES = 15_000_000_000
PLAN_FILES = (
    '00_diagnosis.md', '01_experiment_plan.md', '02_run_matrix.csv',
    '03_result_schema.md', '04_risk_and_gates.md',
)


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def command(args):
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=False)
    return {'args': args, 'returncode': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr}


def decide(checks):
    failures = [item['name'] for item in checks if not item['passed']]
    return ('STOP' if failures else 'PASS_ASSETS'), failures


def probe_assets():
    started = utcnow()
    clock = time.monotonic()
    checks, manifests = [], {}

    def check(name, actual, expected):
        checks.append({'name': name, 'actual': actual, 'expected': expected,
                       'passed': actual == expected})

    for name in PLAN_FILES:
        check('plan_exists:' + name, (ROOT / 'docs/exp_plan' / name).is_file(), True)

    metadata_path = ROOT / 'results/aggregate/phase2_metadata.json'
    metadata = json.loads(metadata_path.read_text())
    for split, expected_count in [('train', 32609), ('val', 6600), ('test', 12630)]:
        path = ROOT / 'data/manifests' / (split + '.csv')
        actual_hash = digest(path) if path.is_file() else None
        expected_hash = metadata['data_manifest_sha256'][split]
        check('manifest_sha256:' + split, actual_hash, expected_hash)
        if path.is_file():
            with path.open(newline='', encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            count = len(rows)
            missing = [row['path'] for row in rows if not Path(row['path']).is_file()]
        else:
            count, missing = None, ['manifest_missing']
        check('manifest_rows:' + split, count, expected_count)
        check('missing_image_paths:' + split, len(missing), 0)
        manifests[split] = {'path': str(path.relative_to(ROOT)), 'sha256': actual_hash,
                            'expected_sha256': expected_hash, 'rows': count,
                            'missing_paths': missing}

    checkpoint = ROOT / 'results/runs/V111_s42/checkpoints/best.pt'
    with (ROOT / 'results/aggregate/ablation_by_seed.csv').open(newline='') as stream:
        reference_hashes = sorted({row['checkpoint_hash'] for row in csv.DictReader(stream)
                                   if row['run_id'] == 'V111_s42'})
    check('checkpoint_reference_unique', len(reference_hashes), 1)
    checkpoint_hash = digest(checkpoint) if checkpoint.is_file() else None
    expected_checkpoint = reference_hashes[0] if len(reference_hashes) == 1 else 'MISSING_REFERENCE'
    check('checkpoint_sha256', checkpoint_hash, expected_checkpoint)

    data_root = Path('/root/rivermind-data/gtsrb')
    train_dir, test_dir = data_root / 'train', data_root / 'Test'
    train_classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir()) if train_dir.is_dir() else []
    test_count = len(list(test_dir.glob('*.png'))) if test_dir.is_dir() else 0
    check('train_class_directories', len(train_classes), 43)
    check('test_png_count', test_count, 12630)

    env_command = command([sys.executable, '-c',
        'import json,torch,torchvision,scipy,sklearn; '
        'print(json.dumps(dict(torch=torch.__version__,torchvision=torchvision.__version__,'
        'scipy=scipy.__version__,sklearn=sklearn.__version__,cuda=torch.version.cuda,'
        'cuda_available=torch.cuda.is_available())))'])
    check('software_probe_returncode', env_command['returncode'], 0)
    versions = json.loads(env_command['stdout']) if env_command['returncode'] == 0 else {}
    check('cuda_available', versions.get('cuda_available'), True)
    drift = {key: {'actual': versions.get(key), 'expected': expected}
             for key, expected in [('torch', '2.12.1'), ('torchvision', '0.27.1')]
             if str(versions.get(key, '')).split('+')[0] != expected}
    gpu_command = command(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu',
                           '--format=csv,noheader'])
    check('gpu_probe_returncode', gpu_command['returncode'], 0)
    check('gpu_rtx3090', 'RTX 3090' in gpu_command['stdout'], True)
    disk = shutil.disk_usage(ROOT)
    checks.append({'name': 'disk_free_bytes', 'actual': disk.free,
                   'expected_minimum': MIN_FREE_BYTES, 'passed': disk.free >= MIN_FREE_BYTES})
    decision, failures = decide(checks)
    probe = {
        'stage': 'S0.1/G0a', 'started_at_utc': started, 'finished_at_utc': utcnow(),
        'elapsed_seconds': time.monotonic() - clock,
        'command': 'python -B -m v2.gate0 --stage assets',
        'python': sys.version, 'platform': platform.platform(),
        'versions': versions, 'version_drift': drift, 'software_probe': env_command,
        'gpu_probe': gpu_command,
        'disk': {'total_bytes': disk.total, 'used_bytes': disk.used, 'free_bytes': disk.free,
                 'minimum_free_bytes': MIN_FREE_BYTES, 'unit': 'decimal GB (10^9 bytes)'},
        'data': {'train_classes': train_classes, 'test_png_count': test_count},
        'manifests': manifests, 'checkpoint_sha256': checkpoint_hash,
        'expected_checkpoint_sha256': expected_checkpoint,
        'checks': checks, 'decision': decision, 'failed_checks': failures,
        'platform_timeout_probe': {'status': 'NOT_RUN',
            'reason': 'S0.1 prerequisite failure' if failures else 'Pending required foreground probe',
            'max_minutes': None},
        'g0b_reproduction': 'NOT_RUN',
        'test_inference_performed': False,
        'git_commit': None,
        'commit_note': 'F03: create in S0.1; commit in S0.2 only after S0.1 passes.',
    }
    (ROOT / 'results_v2').mkdir(exist_ok=True)
    (ROOT / 'logs_v2/gates').mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs_v2/steps').mkdir(parents=True, exist_ok=True)
    output = ROOT / 'results_v2/env_probe.json'
    output.write_text(json.dumps(probe, ensure_ascii=False, indent=2) + '\n')
    input_summary = ('可用磁盘 %.9f GB（%d bytes），阈值 ≥15 GB（%d bytes）；'
                     'train/val/test 行数 %s/%s/%s；3 个 manifest 与 checkpoint 哈希全部一致：%s。') % (
        disk.free / 1e9, disk.free, MIN_FREE_BYTES,
        manifests['train']['rows'], manifests['val']['rows'], manifests['test']['rows'],
        all(c['passed'] for c in checks if 'sha256' in c['name']))
    failed_text = ', '.join(failures) if failures else '无'
    report = '\n'.join([
        '# G0 环境与资产检查', '',
        '| 字段 | 内容 |', '|---|---|',
        '| 门与步骤 | G0a @ S0.1；G0b 未执行 |',
        '| 判定 | ' + decision + ' |',
        '| 输入数值 | ' + input_summary + ' |',
        '| 规则条文 | 01_experiment_plan.md §5.1 S0.1：可用磁盘 ≥15 GB；R10：未覆盖情况停止汇报。approved_rulings.md F03：G0a → S0.2 → G0b → S0.4。 |',
        '| 已完成的步骤 | S0.1 资产检查完成；时限探针待执行。 |',
        '| 被阻塞的步骤 | S0.2、S0.3、S0.4、S1–S19 的后续依赖步骤；未启动训练。 |',
        '| 不受影响、可继续的步骤 | ' + ('无；先决检查失败。' if failures else 'S0.1 时限探针。') + ' |',
        '| 相关文件 | results_v2/env_probe.json；logs_v2/steps/S0.1.md；v2/gate0.py |',
        '| 观察到的现象（不含建议） | 未通过检查：' + failed_text + '；未进行时限探针、复现训练或 test 推理；没有修改或删除 v1 产物。 |', '',
        '资产检查结果不代表 G0b 复现判定；G0b 尚未执行。', '',
    ])
    (ROOT / 'logs_v2/gates/G0.md').write_text(report)
    step = '\n'.join([
        '# S0.1 环境与资产探针', '',
        '- 开始（UTC）：' + started,
        '- 结束（UTC）：' + probe['finished_at_utc'],
        '- 命令：`python -B -m v2.gate0 --stage assets`；子命令及返回值见 env_probe.json。',
        '- 判定：' + decision + '；未通过项：' + failed_text,
        '- 输入：v1 manifest、phase2_metadata.json、ablation_by_seed.csv、V111_s42 checkpoint；仅只读。',
        '- 输出：`results_v2/env_probe.json`、`logs_v2/gates/G0.md`、本记录。',
        '- 时限探针：NOT_RUN；尚未确定 --max-minutes。',
        '- 版本漂移：' + json.dumps(drift, ensure_ascii=False),
        '- 测试集：仅按 S0.1 检查清单哈希、行数及路径存在性；未解码图像、未推理。',
        '- Git：S0.2 未启动；按 F03，gate0.py 在 S0.1 编写，待 S0.2 提交。',
        '', '## 检查结果', '', '| 检查 | 实际值 | 要求 | 通过 |', '|---|---|---|---|',
        *['| %s | %s | %s | %s |' % (c['name'], c['actual'],
          c.get('expected', '>=' + str(c.get('expected_minimum'))), c['passed']) for c in checks], '',
    ])
    (ROOT / 'logs_v2/steps/S0.1.md').write_text(step)
    print(report, flush=True)
    return 2 if failures else 0


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def probe_timeout():
    path = ROOT / 'results_v2/env_probe.json'
    probe = json.loads(path.read_text())
    if probe['decision'] != 'PASS_ASSETS':
        raise RuntimeError('Asset gate must pass first.')
    if probe['platform_timeout_probe']['status'] != 'NOT_RUN':
        raise RuntimeError('Timeout probe already attempted; inspect existing record.')
    started, clock = utcnow(), time.monotonic()
    record = {'status': 'RUNNING', 'started_at_utc': started,
              'command': ['sleep', '780'], 'pid': None, 'max_minutes': None}
    probe['platform_timeout_probe'] = record
    write_json(path, probe)
    child = subprocess.Popen(['sleep', '780'])
    record['pid'] = child.pid
    write_json(path, probe)
    print('Platform timeout probe started: sleep 780; pid=%d' % child.pid, flush=True)
    while True:
        try:
            code = child.wait(timeout=30)
            break
        except subprocess.TimeoutExpired:
            record['observed_elapsed_seconds'] = time.monotonic() - clock
            record['last_observed_utc'] = utcnow()
            write_json(path, probe)
            print('TIMEOUT_PROBE_RUNNING elapsed=%.1fs' % record['observed_elapsed_seconds'], flush=True)
    record.update({'status': 'COMPLETED' if code == 0 else 'INTERRUPTED',
                   'finished_at_utc': utcnow(), 'returncode': code,
                   'elapsed_seconds': time.monotonic() - clock,
                   'max_minutes': 600 if code == 0 else 10})
    probe['decision'] = 'PASS_G0A'
    probe['finished_at_utc'] = utcnow()
    write_json(path, probe)
    report = ('# G0a @ S0.1\n\n判定：PASS_G0A。资产完整性及环境检查通过。\n'
              '时限探针：%s，退出码 %d，实测 %.3f 秒；驱动 --max-minutes=%d。\n'
              '开始：%s；结束：%s。\n'
              '下一步：S0.2；G0b 尚未执行，本判定不等于 G0 全部通过。\n') % (
                  record['status'], code, record['elapsed_seconds'], record['max_minutes'],
                  started, record['finished_at_utc'])
    (ROOT / 'logs_v2/gates/G0.md').write_text(report)
    with (ROOT / 'logs_v2/steps/S0.1.md').open('a') as stream:
        stream.write('\n## 时限探针与最终验收\n\n' + report + '\n原磁盘 STOP 记录保留在 logs_v2/history/。\n')
    print(report, flush=True)
    return 0


def compare_metrics(reference, actual):
    import math
    valid = len(reference) == len(actual) == 12
    valid = valid and [r['epoch'] for r in reference] == [r['epoch'] for r in actual] == list(range(1, 13))
    deltas = []
    for a, b in zip(reference, actual):
        av, bv = float(a['val_macro_f1']), float(b['val_macro_f1'])
        valid = valid and math.isfinite(av) and math.isfinite(bv)
        deltas.append(abs(av - bv))
    maximum = max(deltas) if deltas else None
    if not valid or maximum is None or maximum > 0.005:
        status = 'STOP'
    else:
        status = 'PASS_EXACT' if maximum <= 1e-6 else 'PASS_DRIFT'
    return {'decision': status, 'reference_epochs': len(reference), 'actual_epochs': len(actual),
            'reference_values': [r['val_macro_f1'] for r in reference],
            'actual_values': [r['val_macro_f1'] for r in actual],
            'per_epoch_abs_diff': deltas, 'max_abs_diff': maximum}


def gate_repro():
    probe = json.loads((ROOT / 'results_v2/env_probe.json').read_text())
    if probe['decision'] != 'PASS_G0A':
        raise RuntimeError('G0a must pass before G0b.')
    execution = json.loads((ROOT / 'results_v2/repro_execution.json').read_text())
    ref_path = ROOT / 'results/runs/PS1_G2_s42/metrics.jsonl'
    cur_path = ROOT / 'results_v2/repro_v1/V111_s42/metrics.jsonl'
    reference = [json.loads(line) for line in ref_path.read_text().splitlines() if line.strip()]
    if execution['returncode'] in (124, 137, -9, -15):
        result = {'decision': 'NOT_EVALUATED_PLATFORM', 'rule': 'approved_rulings.md F02',
                  'returncode': execution['returncode'],
                  'next_action': 'S0.4; reproduction evidence deferred to S1.2 T4 and S1.3; no retry'}
    elif execution['returncode'] != 0 or not cur_path.exists():
        result = {'decision': 'STOP', 'returncode': execution['returncode'],
                  'reason': 'Training error or missing metrics; not a platform interruption.'}
    else:
        actual = [json.loads(line) for line in cur_path.read_text().splitlines() if line.strip()]
        result = compare_metrics(reference, actual)
    result.update({'stage': 'S0.3/G0b', 'checked_at_utc': utcnow(),
                   'reference': str(ref_path.relative_to(ROOT)), 'actual': str(cur_path.relative_to(ROOT)),
                   'execution': execution})
    write_json(ROOT / 'results_v2/g0_repro_comparison.json', result)
    status = result['decision']
    body = ('# G0 @ S0.3\n\n| 字段 | 内容 |\n|---|---|\n'
            '| 门与步骤 | G0b @ S0.3；G0a 已通过 |\n'
            '| 判定 | %s |\n'
            '| 输入数值 | %s |\n'
            '| 规则条文 | 04_risk_and_gates.md G0：同为12 epoch，最大差≤1e-6 PASS_EXACT；≤0.005 PASS_DRIFT；否则STOP。平台中断按已批准F02。 |\n'
            '| 已完成的步骤 | S0.1、S0.2、S0.3 复现尝试与自动判定 |\n'
            '| 被阻塞的步骤 | %s |\n'
            '| 不受影响、可继续的步骤 | %s |\n'
            '| 相关文件 | results_v2/g0_repro_comparison.json；results_v2/repro_execution.json；logs_v2/S0.3_repro.log |\n'
            '| 观察到的现象（不含建议） | 仅 train/val 复现；未执行 test 推理。 |\n') % (
                status, json.dumps({k:v for k,v in result.items() if k not in ('execution',)}, ensure_ascii=False),
                'S0.4及全部后续依赖步骤' if status == 'STOP' else '无',
                '无后续实验步骤' if status == 'STOP' else 'S0.4')
    (ROOT / 'logs_v2/gates/G0.md').write_text(body)
    (ROOT / 'logs_v2/steps/S0.3.md').write_text(body + '\n执行记录：\n```json\n' + json.dumps(execution, ensure_ascii=False, indent=2) + '\n```\n')
    print(body, flush=True)
    return 2 if status == 'STOP' else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['assets', 'timeout', 'repro'], required=True)
    args = parser.parse_args()
    return {'assets': probe_assets, 'timeout': probe_timeout, 'repro': gate_repro}[args.stage]()


if __name__ == '__main__':
    sys.exit(main())
