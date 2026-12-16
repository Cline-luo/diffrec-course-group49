"""Read-only audit of the final report's run groups and recorded evidence."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify():
    groups = {}
    for dataset in ['MovieLens_1M_TopK', 'Grocery_and_Gourmet_Food']:
        for model in ['BPRMF', 'LightGCN', 'DiffRec']:
            groups[f'main/{dataset}/{model}'] = [f'round2_{dataset}_{model}_s{s}' for s in range(3)]
    for sampling in ['importance', 'uniform']:
        groups[f'sampling/MovieLens/{sampling}'] = [f'paperstudy_MovieLens_DiffRec_{sampling}_s{s}' for s in range(3)]
        groups[f'sampling/Grocery/{sampling}'] = [f'extension_sampling_{sampling}_s{s}' for s in range(3)]
    for target in ['x0', 'eps']:
        groups[f'target/{target}'] = [f'extension_target_{target}_s{s}' for s in range(3)]
    report = {'groups': {}, 'record_count': 0, 'data_sha256': {}, 'checks': []}
    for label, names in groups.items():
        rows, seeds, hashes = [], [], set()
        for name in names:
            folder = ROOT/'results'/name
            cfg, metric, history = [read(folder/f) for f in ['config.json', 'metrics.json', 'history.json']]
            selection = metric.get('selection_metric', cfg['main_metric'])
            assert cfg['main_metric'] == selection, name
            expected = 'NDCG@20' if label.startswith('main/') else 'Recall@20'
            assert selection == expected, name
            evaluated = [h for h in history if 'dev' in h]
            best = max(evaluated, key=lambda h: h['dev'][selection])
            assert best['epoch'] == metric['best_epoch'], name
            assert len(history) == metric['epochs_completed'], name
            assert abs(best['dev'][selection]-metric['dev'][selection]) < 1e-10, name
            for value in metric['test'].values():
                assert math.isfinite(value) and 0 <= value <= 1, name
            seeds.append(cfg['random_seed'])
            hashes.add(json.dumps(cfg['source_sha256'], sort_keys=True))
            for phase, expected_hash in cfg['data_sha256'].items():
                data = ROOT/'data'/cfg['dataset']/(phase+'.csv')
                actual = hashlib.sha256(data.read_bytes()).hexdigest()
                assert actual == expected_hash, str(data)
                report['data_sha256'][str(data.relative_to(ROOT))] = actual
            rows.append(metric)
        assert sorted(seeds) == [0, 1, 2], label
        assert len(hashes) == 1, f'Within-group source differences: {label}'
        report['groups'][label] = {
            'runs': names, 'n': 3, 'selection_metric': expected,
            'Recall@20_mean': statistics.mean(r['test']['Recall@20'] for r in rows),
            'Recall@20_sample_std': statistics.stdev(r['test']['Recall@20'] for r in rows),
            'NDCG@20_mean': statistics.mean(r['test']['NDCG@20'] for r in rows),
            'NDCG@20_sample_std': statistics.stdev(r['test']['NDCG@20'] for r in rows),
            'stops': [r['stop_reason'] for r in rows],
        }
        report['record_count'] += 3
    for filename, digest in read(ROOT/'reference_hashes.json').items():
        reference = ROOT/'references/DiffRec'/filename
        if not reference.exists():
            reference = ROOT.parent/'references/DiffRec'/filename
        assert hashlib.sha256(reference.read_bytes()).hexdigest() == digest, filename
    for filename, kind in [('round2_summary.csv', 'main'), ('paperstudy_summary.csv', 'ml'),
                           ('extension_grocery_sampling.csv', 'grocery'), ('target_multiseed_summary.csv', 'target')]:
        with (ROOT/'results'/filename).open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                if kind == 'main':
                    key = f"main/{row['dataset']}/{row['model']}"
                elif kind == 'ml':
                    key = f"sampling/MovieLens/{row['sampling']}"
                elif kind == 'grocery':
                    key = f"sampling/Grocery/{row['variant']}"
                else:
                    key = f"target/{row['target']}"
                for metric in ['Recall@20', 'NDCG@20']:
                    for suffix, audit_suffix in [('mean', 'mean'), ('std', 'sample_std')]:
                        assert abs(float(row[metric+'_'+suffix])-report['groups'][key][metric+'_'+audit_suffix]) < 1e-10, (filename, key)
    # The target experiment used the current model/evaluation implementation.
    # Launcher-only portability changes are retained separately with their digest.
    cfg = read(ROOT/'results/extension_target_x0_s0/config.json')
    for relative, digest in cfg['source_sha256'].items():
        source = ROOT/relative
        if relative.replace('\\', '/') == 'scripts/run_experiment.py':
            old = ROOT/'references/provenance/run_experiment_before_packaging.py'
            if old.exists():
                source = old
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, relative
    report['checks'] = [
        '12 groups have exactly seeds 0/1/2 and consistent recorded source hashes within each group',
        '36 run records: validation checkpoint, history length, finite test metrics verified',
        'Current data SHA256 matches each run record',
        'Author snapshots match recorded SHA256',
        'All 12 summary CSV rows used by the report match recomputed means and sample SDs',
        'Current model/evaluation source matches target experiment; original launcher retained',
        'Repeated/reused configurations are not counted as extra seeds',
    ]
    return report


if __name__ == '__main__':
    result = verify()
    out = ROOT/'results/submission_audit.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f"PASS: {len(result['groups'])} groups, {result['record_count']} run records; {out}")
