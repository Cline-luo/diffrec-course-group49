"""One-epoch timing only; pilot results do not select hyperparameters."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def options(model):
    if model=='DiffRec':
        return ['--dims','[200,600]','--steps','40','--emb_size','10','--mean_type','x0',
            '--noise_scale','.005','--noise_min','.005','--noise_max','.01','--sampling_steps','0',
            '--sampling','importance','--loss_reweight','1','--lr','.001','--l2','0',
            '--optimizer','AdamW','--batch_size','400']
    return ['--emb_size','64','--lr','.001','--l2','1e-6','--optimizer','Adam','--batch_size','2048']+(
        ['--n_layers','2'] if model=='LightGCN' else [])


def run(model):
    name='paperalign_timing_'+model+'_s0'
    folder=ROOT/'results'/name
    if not (folder/'metrics.json').exists():
        cmd=[sys.executable,str(ROOT/'scripts/run_experiment.py'),'--model_name',model,
            '--dataset','MovieLens_1M_PaperClean','--epoch','1','--eval_every','1',
            '--main_metric','Recall@20','--random_seed','0','--threads','4',
            '--eval_batch_size','400','--max_seconds','0','--run_name',name]+options(model)
        with (ROOT/'results'/(name+'_console.log')).open('w',encoding='utf-8') as log:
            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
    print(model,'train_seconds',history[0]['train_seconds'],'total_seconds',result['elapsed_seconds'],flush=True)


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,['DiffRec','BPRMF','LightGCN']))
