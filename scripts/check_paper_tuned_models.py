"""Check effective dropout, no-dropout compatibility, gradients, and eval mode."""
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import sys
import torch
import run_experiment as app
from paper_tuned_models import TunedBPRMF,TunedLightGCN
from models.general.BPRMF import BPRMF
from models.general.LightGCN import LightGCN
from paper_graph_ops import configure_cpu_graph

ROOT=app.ROOT


def main():
    torch.set_num_threads(2);checks={}
    for name,original,tuned in [('BPRMF',BPRMF,TunedBPRMF),('LightGCN',LightGCN,TunedLightGCN)]:
        cfg=json.loads((ROOT/f'results/paperalign_author_{name}_s1/config.json').read_text(encoding='utf-8'))
        cfg['device']=torch.device('cpu');cfg['dropout']=0
        args=SimpleNamespace(**cfg);corpus=app.BaseReader(args)
        normal=original(args,corpus);new=tuned(args,corpus);new.load_state_dict(normal.state_dict())
        if name=='LightGCN':configure_cpu_graph(normal);configure_cpu_graph(new)
        feed={'user_id':torch.arange(1,33),'item_id':torch.arange(1,65).reshape(32,2),'batch_size':32}
        normal.train();new.train()
        a=normal(feed)['prediction'];b=new(feed)['prediction'];torch.testing.assert_close(a,b,rtol=0,atol=0)
        normal.loss({'prediction':a}).backward();new.loss({'prediction':b}).backward()
        for p,q in zip(normal.parameters(),new.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=1e-8,rtol=1e-5)
        new.zero_grad();new.dropout=.3;new.train()
        torch.manual_seed(123);stochastic=new(feed)['prediction']
        assert not torch.equal(stochastic,b)
        new.loss({'prediction':stochastic}).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters())
        new.eval();torch.testing.assert_close(new(feed)['prediction'],b,rtol=0,atol=0)
        assert set(normal.state_dict())==set(new.state_dict())
        checks[name]={'zero_dropout_predictions_and_gradients_match':True,'nonzero_dropout_effective':True,
                      'training_gradients_finite':True,'eval_dropout_disabled':True,'checkpoint_compatible':True}
    (ROOT/'results/papertune_dropout_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(checks)


if __name__=='__main__':main()
