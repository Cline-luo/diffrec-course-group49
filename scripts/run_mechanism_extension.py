"""Cross-dataset sampling extension plus a single-seed target pilot."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    jobs = {}
    settings = [('target','MovieLens_1M_TopK',v,0) for v in ['x0','eps']]
    settings += [('sampling','Grocery_and_Gourmet_Food',v,s) for s in [0,1,2] for v in ['importance','uniform']]
    for study,dataset,variant,seed in settings:
        name = f'extension_{study}_{variant}_s{seed}'
        sampling = variant if study=='sampling' else 'importance'
        mean = variant if study=='target' else 'x0'
        command = [sys.executable,str(ROOT/'scripts/run_experiment.py'),'--model_name','DiffRec',
            '--dataset',dataset,'--dims','[300]','--emb_size','10','--steps','5',
            '--noise_scale','.01','--noise_min','.0005','--noise_max','.005',
            '--sampling_steps','0','--sampling',sampling,'--loss_reweight','1','--mean_type',mean,
            '--main_metric','Recall@20','--lr','.0001','--optimizer','AdamW','--l2','1e-6',
            '--batch_size','256','--eval_batch_size','256','--threads','2','--epoch','100',
            '--eval_every','5','--early_stop','4','--max_seconds','600','--random_seed',str(seed),'--run_name',name]
        jobs[name] = dict(study=study,dataset=dataset,variant=variant,seed=seed,command=command)
    manifest = dict(workers=2,runs=jobs)
    path = ROOT/'results/extension_manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Frozen manifest differs')
    else:
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')

    def run(name,job):
        folder = ROOT/'results'/name
        if (folder/'metrics.json').exists():
            return json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        if folder.exists():
            raise ValueError('Inspect incomplete run before retry: '+name)
        print('START',name,flush=True)
        with (ROOT/'results'/(name+'_console.log')).open('w',encoding='utf-8') as log:
            subprocess.run(job['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        return json.loads((folder/'metrics.json').read_text(encoding='utf-8'))

    status = dict(completed={},failures={})
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(run,name,job):name for name,job in jobs.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                result = future.result()
                status['completed'][name] = result
                print('DONE',name,{k:result[k] for k in ['best_epoch','epochs_completed','stop_reason','dev','test']},flush=True)
            except Exception as error:
                status['failures'][name] = str(error)
                print('FAILED',name,str(error),flush=True)
            (ROOT/'results/extension_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    if status['failures']:
        raise RuntimeError('Failed runs; inspect extension_status.json')


if __name__ == '__main__':
    main()
