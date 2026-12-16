"""Replay frozen parameters on this machine with fresh output names.

Default is a dry run. Historical absolute paths and implicit main metrics are
normalized; historical manifests and results are never overwritten.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def commands(suite, prefix, seeds):
    files = {'main': 'round2_manifest.json', 'sampling_ml': 'paperstudy_manifest.json',
             'sampling_grocery': 'extension_manifest.json', 'target': 'target_multiseed_manifest.json'}
    manifest = json.loads((ROOT/'results'/files[suite]).read_text(encoding='utf-8'))
    jobs = manifest.get('commands') or {name: row['command'] for name, row in manifest['runs'].items()}
    output = []
    for name, command in jobs.items():
        if suite == 'sampling_grocery' and not name.startswith('extension_sampling_'):
            continue
        args = list(command[2:])
        if int(args[args.index('--random_seed')+1]) not in seeds:
            continue
        new_name = prefix+'_'+name
        args[args.index('--run_name')+1] = new_name
        for option, value in [('--path', str(ROOT/'data')),
                              ('--main_metric', 'NDCG@20' if suite == 'main' else 'Recall@20')]:
            if option in args:
                args[args.index(option)+1] = value
            else:
                args.extend([option, value])
        if (ROOT/'results'/new_name).exists():
            raise ValueError('Output exists; select a new --prefix: '+new_name)
        output.append((new_name, [sys.executable, str(ROOT/'scripts/run_experiment.py')]+args))
    assert output, 'No matching runs'
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['main', 'sampling_ml', 'sampling_grocery', 'target'], required=True)
    parser.add_argument('--prefix', default='replay_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--seeds', nargs='+', type=int, choices=[0, 1, 2], default=[0, 1, 2])
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    if not args.prefix or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.prefix):
        parser.error('--prefix must use letters, digits, underscores or hyphens')
    jobs = commands(args.suite, args.prefix, args.seeds)
    for name, command in jobs:
        print(name, subprocess.list2cmdline(command), flush=True)
    if not args.execute:
        print('Dry run only. Add --execute to train; historical outputs will be preserved.')
        return
    ROOT.joinpath('results').mkdir(exist_ok=True)
    plan = ROOT/'results'/(args.prefix+'_manifest.json')
    with plan.open('x', encoding='utf-8') as handle:
        json.dump(dict(suite=args.suite, workers=args.workers, commands=dict(jobs)), handle, indent=2)

    def run(job):
        name, command = job
        with (ROOT/'results'/(name+'_console.log')).open('x', encoding='utf-8') as handle:
            subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
        print('DONE', name, flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, jobs))


if __name__ == '__main__':
    main()
