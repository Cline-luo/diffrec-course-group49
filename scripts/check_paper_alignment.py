"""Verify 40-step math, author metric definition and rounded-score early stop."""
from pathlib import Path
import ast
import importlib.util
import json
import math
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from models.general.diffrec_core.diffusion import Diffusion
from models.general.diffrec_core.DNN import DNN
from helpers.CourseRunner import ranking_metrics
from paper_alignment_runner import PaperAlignmentRunner


def main():
    torch.set_num_threads(4)
    source=ROOT/'references/paper_alignment/models/gaussian_diffusion.py'
    spec=importlib.util.spec_from_file_location('pinned_author',source)
    author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
    network=DNN([2810,600,200],[200,600,2810],10).eval()
    ours=Diffusion(40,.005,.005,.01,'x0')
    original=author.GaussianDiffusion(author.ModelMeanType.START_X,'linear-var',.005,.005,.01,40,torch.device('cpu'))
    x=torch.randint(0,2,(4,2810)).float();ts=torch.tensor([0,1,20,39])
    original.sample_timesteps=lambda *args:(ts,torch.ones(4))
    torch.manual_seed(77)
    expected=original.training_losses(network,x,True)['loss'].mean()
    torch.manual_seed(77)
    with patch('torch.multinomial',return_value=ts):actual=ours.training_loss(network,x)
    torch.testing.assert_close(actual,expected)
    with torch.no_grad():
        torch.testing.assert_close(ours.predict(network,x,0),original.p_sample(network,x,0,False))
    parsed=ast.parse((ROOT/'references/paper_alignment/evaluate_utils.py').read_text(encoding='utf-8'))
    function=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='computeTopNAccuracy')
    namespace={'np':np,'math':math}
    exec(compile(ast.Module(body=[function],type_ignores=[]),'pinned_author_metric','exec'),namespace)
    truth=[[1,2],[3],[2,4]];ranked=[[2,5,1,3],[0,3,2,4],[2,1,3,4]];ks=[2,4]
    expected=namespace['computeTopNAccuracy'](truth,ranked,ks)
    actual=ranking_metrics(ranked,truth,ks)
    for i,k in enumerate(ks):
        assert round(actual[f'Recall@{k}'],4)==expected[1][i]
        assert round(actual[f'NDCG@{k}'],4)==expected[2][i]
    with tempfile.TemporaryDirectory(dir=ROOT.parent/'tmp') as folder:
        runner=object.__new__(PaperAlignmentRunner)
        runner.epoch=40;runner.eval_every=5;runner.max_seconds=0;runner.patience_epochs=20
        runner.main_topk=20;runner.main_metric='Recall@20';runner.metrics=['Recall','NDCG']
        runner.training_history=[];runner.log_path=folder;runner.stop_reason='epoch_limit'
        runner.fit=lambda data,epoch:.1
        runner.evaluate=lambda *args:{'Recall@20':.10001+len(runner.training_history)*.000001,'NDCG@20':.05}
        model=SimpleNamespace(save_model=lambda:None,load_model=lambda:None)
        runner.train({'train':SimpleNamespace(model=model),'dev':None})
        assert runner.best_epoch==5 and len(runner.training_history)==24 and runner.stop_reason=='early_stopping'
    result=dict(forty_step_author_loss_and_inference=True,author_metric_rounding=True,
                author_early_stop_before_best_plus_20=True,rounded_ties_keep_first=True)
    (ROOT/'results/paperalign_correctness.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result)


if __name__=='__main__':main()
