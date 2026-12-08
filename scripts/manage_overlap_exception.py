#!/usr/bin/env python
import argparse, csv, datetime, hashlib, json, os, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / 'data/manifests'
POLICY = 'preserve_split_exact_allowlist'

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def load_rows():
    rows = {}
    for split in ('train', 'val', 'test'):
        with open(MANIFEST_DIR / f'{split}.csv', newline='') as f:
            rows[split] = list(csv.DictReader(f))
    return rows

def scan(rows=None):
    rows = rows or load_rows()
    by_hash = defaultdict(list)
    file_checks = []
    for split, items in rows.items():
        for row in items:
            path = Path(row['path'])
            if not path.is_file():
                raise RuntimeError(f'missing file: {path}')
            actual = sha256(path)
            file_checks.append({'split': split, 'path': str(path), 'manifest_sha256': row['sha256'], 'actual_sha256': actual, 'match': actual == row['sha256']})
            if actual != row['sha256']:
                raise RuntimeError(f'manifest hash mismatch: {path}')
            by_hash[actual].append((split, row, path))
    overlaps = []
    for digest, items in sorted(by_hash.items()):
        train = [x for x in items if x[0] == 'train']
        test = [x for x in items if x[0] == 'test']
        val = [x for x in items if x[0] == 'val']
        for _, tr, trp in train:
            for _, te, tep in test:
                overlaps.append({'sha256': digest, 'train': {'relative_path': str(trp.relative_to(Path('/root/rivermind-data/gtsrb'))), 'path': str(trp), 'sample_id': tr['sample_id'], 'label': int(tr['label'])}, 'test': {'relative_path': str(tep.relative_to(Path('/root/rivermind-data/gtsrb'))), 'path': str(tep), 'sample_id': te['sample_id'], 'label': int(te['label'])}, 'class': int(tr['label'])})
    return rows, overlaps, file_checks

def manifest_hashes():
    return {s: sha256(MANIFEST_DIR / f'{s}.csv') for s in ('train','val','test')}

def source_archive_hash():
    archive = Path('/root/archive.zip')
    return sha256(archive) if archive.is_file() else None

def canonical_without_self(data):
    x = dict(data)
    x.pop('allowlist_sha256', None)
    return x

def allowlist_hash(data):
    return hashlib.sha256(json.dumps(canonical_without_self(data), sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def build_allowlist(source_audit, expected_class):
    rows, overlaps, checks = scan()
    audit = json.loads(Path(source_audit).read_text())
    expected = audit.get('duplicate_sha_cross_split', {})
    observed_hashes = {x['sha256'] for x in overlaps}
    audit_hashes = set(expected)
    if audit_hashes and audit_hashes != observed_hashes:
        raise RuntimeError(f'source audit overlap hashes differ: audit={len(audit_hashes)} observed={len(observed_hashes)}')
    if any(x['class'] != expected_class for x in overlaps):
        raise RuntimeError('observed overlap includes a class outside --expected-class')
    train_unique = len({x['actual_sha256'] for x in checks if x['split'] == 'train'})
    test_unique = len({x['actual_sha256'] for x in checks if x['split'] == 'test'})
    data = {'schema_version': 1, 'policy_id': POLICY, 'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'reason': 'Keep the current experiment protocol and complete official test set; disclose the finite exact-content overlap and add a non-overlap sensitivity view.', 'authorization_scope': 'Only the exact train-test items listed in this audit record; no other data or audit failure is waived.', 'dataset_manifest_hashes': manifest_hashes(), 'original_archive_hash': source_archive_hash(), 'hash_algorithm': 'SHA256', 'hash_stage': 'raw_file_bytes', 'overlap_hashes': sorted(observed_hashes), 'overlaps': overlaps, 'unique_train_count': train_unique, 'unique_test_count': test_unique, 'pair_count': len(overlaps), 'overlap_hash_count': len(observed_hashes), 'classes': sorted({x['class'] for x in overlaps}), 'provenance_status': 'LOCAL_COPY_OVERLAP_UNVERIFIED_ORIGIN', 'source_audit': str(Path(source_audit)), 'source_audit_overlap_count': len(audit_hashes)}
    data['allowlist_sha256'] = allowlist_hash(data)
    return data

def verify(path, expected_policy=POLICY):
    data = json.loads(Path(path).read_text())
    if data.get('policy_id') != expected_policy:
        raise RuntimeError('policy mismatch')
    if data.get('allowlist_sha256') != allowlist_hash(data):
        raise RuntimeError('allowlist self hash mismatch')
    if data.get('dataset_manifest_hashes') != manifest_hashes():
        raise RuntimeError('manifest hash mismatch')
    rows, observed, checks = scan()
    expected = {x['sha256']: x for x in data.get('overlaps', [])}
    actual = {x['sha256']: x for x in observed}
    if set(expected) != set(actual):
        raise RuntimeError(f'overlap set mismatch: allowlist={len(expected)} observed={len(actual)}')
    for digest in sorted(actual):
        a, e = actual[digest], expected[digest]
        if a != e:
            raise RuntimeError(f'overlap detail mismatch for {digest}')
    if any(x['class'] not in data.get('classes', []) for x in observed):
        raise RuntimeError('class scope mismatch')
    return {'valid': True, 'pair_count': len(observed), 'overlap_hash_count': len(actual), 'classes': sorted({x['class'] for x in observed}), 'allowlist_sha256': data['allowlist_sha256']}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--action', choices=['inspect','create','verify','reconcile','plan-clean'], required=True)
    ap.add_argument('--policy', default=POLICY)
    ap.add_argument('--output', default=str(ROOT/'results/overlap_allowlist.json'))
    ap.add_argument('--allowlist', default=str(ROOT/'results/overlap_allowlist.json'))
    ap.add_argument('--expected-class', type=int, default=14)
    ap.add_argument('--source-audit', default=str(ROOT/'results/resume_audit.json'))
    args = ap.parse_args()
    try:
        if args.policy != POLICY:
            raise RuntimeError('only preserve_split_exact_allowlist is supported')
        if args.action == 'inspect':
            rows, overlaps, checks = scan(); print(json.dumps({'counts': {k: len(v) for k,v in rows.items()}, 'pair_count': len(overlaps), 'overlap_hash_count': len({x['sha256'] for x in overlaps}), 'classes': sorted({x['class'] for x in overlaps}), 'manifest_hashes': manifest_hashes(), 'path_hash_checks': len(checks)}, indent=2)); return 0
        if args.action == 'create':
            data = build_allowlist(args.source_audit, args.expected_class); out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(data, indent=2)); os.replace(tmp, out); print(json.dumps({'created': str(out), 'allowlist_sha256': data['allowlist_sha256'], 'pair_count': data['pair_count'], 'overlap_hash_count': data['overlap_hash_count'], 'classes': data['classes'], 'provenance_status': data['provenance_status']}, indent=2)); return 0
        if args.action == 'verify':
            print(json.dumps(verify(args.allowlist), indent=2)); return 0
        if args.action == 'plan-clean':
            data = json.loads(Path(args.allowlist).read_text()) if Path(args.allowlist).exists() else build_allowlist(args.source_audit, args.expected_class)
            out = ROOT/'results/schedule/plan_clean.json'; out.write_text(json.dumps({'protocol_id':'gtsrb_cleaned_split_v1','action':'PLAN_ONLY','source_allowlist':str(Path(args.allowlist)),'allowlist_sha256':data.get('allowlist_sha256'),'remove_train_paths':sorted({x['train']['relative_path'] for x in data['overlaps']}),'remove_test_paths':[],'note':'Plan only. Official test files are not modified.'}, indent=2)); print(out); return 0
        if args.action == 'reconcile':
            print('reconcile is delegated to resume_pipeline.py --reconcile-blocked', file=sys.stderr); return 2
    except Exception as e:
        print(f'BLOCKED: {e}', file=sys.stderr); return 2
if __name__ == '__main__': raise SystemExit(main())
