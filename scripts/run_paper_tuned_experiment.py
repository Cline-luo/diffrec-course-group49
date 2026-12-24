"""Isolated author-protocol runner, with validation-only hyperparameter trials."""
import argparse
import hashlib
import importlib
import json
import logging
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
import run_experiment as base
from paper_alignment_runner import PaperAlignmentRunner
from paper_tuned_models import TunedBPRMF,TunedLightGCN

ROOT=base.ROOT
torch=base.torch


def main():
    initial=argparse.ArgumentParser(add_help=False)
    initial.add_argument('--model_name',choices=['BPRMF','LightGCN','DiffRec'],required=True)
    known,_=initial.parse_known_args()
    cls={'BPRMF':TunedBPRMF,'LightGCN':TunedLightGCN}.get(known.model_name)
    if cls is None:cls=getattr(importlib.import_module('models.general.DiffRec'),'DiffRec')
    parser=argparse.ArgumentParser(parents=[initial])
    base.BaseReader.parse_data_args(parser);PaperAlignmentRunner.parse_runner_args(parser);cls.parse_model_args(parser)
    parser.add_argument('--random_seed',type=int,default=1)
    parser.add_argument('--device',choices=['cpu'],default='cpu')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--run_name',required=True)
    parser.add_argument('--eval_every',type=int,default=5)
    parser.add_argument('--max_seconds',type=float,default=0)
    parser.add_argument('--validation_only',action='store_true')
    parser.set_defaults(path=str(ROOT/'data'),dataset='MovieLens_1M_PaperClean',num_workers=0,buffer=0,
        main_metric='Recall@20',metric='Recall,NDCG',topk='10,20',eval_batch_size=400)
    args=parser.parse_args()
    assert args.epoch>0 and args.eval_every>0 and 0<=args.dropout<1
    out=ROOT/'results'/args.run_name;out.mkdir(parents=True,exist_ok=False)
    args.log_file=str(out/'train.log');args.model_path=str(out/'best.pt');args.train=1
    logging.basicConfig(level=logging.INFO,handlers=[logging.FileHandler(args.log_file,encoding='utf-8')])
    files=[*(ROOT/'src').rglob('*.py'),ROOT/'scripts/run_experiment.py',
        *[ROOT/'scripts'/p for p in ['run_paper_tuned_experiment.py','paper_tuned_models.py',
                                  'paper_alignment_runner.py','paper_graph_ops.py']]]
    cfg=vars(args).copy()
    cfg['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    cfg['data_sha256']={p:hashlib.sha256((Path(args.path)/args.dataset/(p+'.csv')).read_bytes()).hexdigest()
                       for p in ['train','dev','test']}
    cfg['baseline_dropout_location']='user/item embedding coordinates before dot product; after propagation for LightGCN'
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    torch.set_num_threads(args.threads);base.utils.init_seed(args.random_seed);args.device=torch.device(args.device)
    corpus=base.BaseReader(args);model=cls(args,corpus).to(args.device)
    train=cls.Dataset(model,corpus,'train')
    data={'train':train,**{p:SimpleNamespace(model=model,corpus=corpus,phase=p) for p in ['dev','test']}}
    runner=PaperAlignmentRunner(args)
    # A second guard: trial code cannot call the test evaluator accidentally.
    original_evaluate=runner.evaluate
    def evaluate(dataset,*values):
        if args.validation_only and dataset.phase=='test':raise RuntimeError('Test evaluation forbidden during tuning')
        return original_evaluate(dataset,*values)
    runner.evaluate=evaluate
    tick=time.perf_counter();runner.train(data)
    result={'dev':runner.evaluate(data['dev'],runner.topk,runner.metrics)}
    if not args.validation_only:result['test']=runner.evaluate(data['test'],runner.topk,runner.metrics)
    result.update(selection_metric=args.main_metric,best_epoch=runner.best_epoch,
        epochs_completed=len(runner.training_history),stop_reason=runner.stop_reason,
        elapsed_seconds=time.perf_counter()-tick,parameters=model.count_variables(),
        training_examples_per_epoch=len(train),python=platform.python_version(),torch=torch.__version__,
        numpy=base.np.__version__,platform=platform.platform(),validation_only=args.validation_only,
        protocol='user-macro full ranking; train-only input; train mask for dev; train+dev mask for test')
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
