"""Run from any cwd. Uses ReChorus models/readers/training and shared evaluator."""
import argparse
import importlib
import hashlib
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import torch
from helpers.BaseReader import BaseReader
from helpers.CourseRunner import CourseRunner
from utils import utils


def current_commit():
    """Source archives can run without Git; source_sha256 remains authoritative."""
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    initial = argparse.ArgumentParser(add_help=False)
    initial.add_argument('--model_name', choices=['BPRMF', 'LightGCN', 'DiffRec'], required=True)
    known, _ = initial.parse_known_args()
    model_class = getattr(importlib.import_module('models.general.'+known.model_name), known.model_name)
    parser = argparse.ArgumentParser(parents=[initial])
    BaseReader.parse_data_args(parser)
    CourseRunner.parse_runner_args(parser)
    model_class.parse_model_args(parser)
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--run_name', default='')
    parser.add_argument('--eval_every', type=int, default=5)
    parser.add_argument('--max_seconds', type=float, default=0,
                        help='Soft training+validation budget; 0 means unlimited. Final evaluation is additional.')
    parser.set_defaults(path=str(ROOT/'data'), num_workers=0, buffer=0,
                        main_metric='Recall@20', metric='Recall,NDCG', topk='10,20')
    args = parser.parse_args()
    if args.epoch < 1 or args.eval_every < 1:
        parser.error('epoch and eval_every must be >=1')
    valid_metrics = {f'{metric}@{k}' for metric in ['Recall','NDCG'] for k in args.topk.split(',')}
    if args.main_metric not in valid_metrics:
        parser.error('main_metric must be Recall@K or NDCG@K with K in topk')
    run_name = args.run_name or f'{known.model_name}_{args.dataset}_seed{args.random_seed}_{time.time_ns()}'
    out = ROOT/'results'/run_name
    out.mkdir(parents=True, exist_ok=False)
    args.log_file = str(out/'train.log')
    args.model_path = str(out/'best.pt')
    args.train = 1
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(args.log_file, encoding='utf-8'), logging.StreamHandler()])
    config = vars(args).copy()
    config['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in list((ROOT/'src').rglob('*.py')) + [Path(__file__)]}
    config['data_sha256'] = {phase: hashlib.sha256((Path(args.path)/args.dataset/(phase+'.csv')).read_bytes()).hexdigest()
        for phase in ['train','dev','test']}
    (out/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    torch.set_num_threads(args.threads)
    utils.init_seed(args.random_seed)
    args.device = torch.device(args.device)
    corpus = BaseReader(args)
    model = model_class(args, corpus).to(args.device)
    train = model_class.Dataset(model, corpus, 'train')
    data = {'train': train, **{p: SimpleNamespace(model=model, corpus=corpus, phase=p) for p in ['dev', 'test']}}
    runner = CourseRunner(args)
    started = time.perf_counter()
    runner.train(data)
    (out/'history.json').write_text(json.dumps(runner.training_history, indent=2), encoding='utf-8')
    results = {p: runner.evaluate(data[p], runner.topk, runner.metrics) for p in ['dev', 'test']}
    results.update(selection_metric=args.main_metric, best_epoch=runner.best_epoch, epochs_completed=len(runner.training_history),
                   stop_reason=runner.stop_reason, elapsed_seconds=time.perf_counter()-started, parameters=model.count_variables(),
                   training_examples_per_epoch=len(train), python=platform.python_version(), torch=torch.__version__,
                   numpy=np.__version__, platform=platform.platform(),
                   rechorus_commit=current_commit(),
                   protocol='user-macro full ranking; train-only model input; train mask for dev; train+dev mask for test')
    (out/'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    logging.info(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
