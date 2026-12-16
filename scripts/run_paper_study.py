"""Paired 3-seed sampling study: paper-range MLP [300], Recall selection."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    jobs = {}
    for seed in [0,1,2]:
        for sampling in ['importance','uniform']:
            name = f'paperstudy_MovieLens_DiffRec_{sampling}_s{seed}'
            jobs[name] = [sys.executable,str(ROOT/'scripts/run_experiment.py'),
                '--model_name','DiffRec','--dataset','MovieLens_1M_TopK','--dims','[300]',
                '--emb_size','10','--steps','5','--noise_scale','.01','--noise_min','.0005',
                '--noise_max','.005','--sampling_steps','0','--sampling',sampling,'--loss_reweight','1',
                '--main_metric','Recall@20','--lr','.0001','--optimizer','AdamW','--l2','1e-6',
                '--batch_size','256','--eval_batch_size','256','--threads','2',
                '--epoch','100','--eval_every','5','--early_stop','4','--max_seconds','600',
                '--random_seed',str(seed),'--run_name',name]
    manifest = dict(purpose='paired sampling mechanism study, not a replacement baseline leaderboard',
                    dataset='MovieLens_1M_TopK',workers=2,commands=jobs)
    destination = ROOT/'results/paperstudy_manifest.json'
    if destination.exists():
        if json.loads(destination.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Existing study manifest differs')
    else:
        destination.write_text(json.dumps(manifest,indent=2),encoding='utf-8')

    def run(name,cmd):
        folder = ROOT/'results'/name
        if (folder/'metrics.json').exists():
            return name,json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        if folder.exists():
            raise ValueError('Incomplete run needs inspection: '+name)
        print('START',name,flush=True)
        with (ROOT/'results'/(name+'_console.log')).open('w',encoding='utf-8') as log:
            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        return name,json.loads((folder/'metrics.json').read_text(encoding='utf-8'))

    status = dict(completed={},failures={})
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(run,name,cmd):name for name,cmd in jobs.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                _,result = future.result()
                status['completed'][name] = result
                print('DONE',name,{k:result[k] for k in ['best_epoch','epochs_completed','stop_reason','dev','test']},flush=True)
            except Exception as error:
                status['failures'][name] = str(error)
                print('FAILED',name,str(error),flush=True)
            (ROOT/'results/paperstudy_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    if status['failures']:
        raise RuntimeError('Study failed; inspect paperstudy_status.json')


if __name__ == '__main__':
    main()
