"""Frozen extended-training protocol: 3 models x 2 datasets x 3 seeds."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def command(dataset, model, seed):
    name = f'round2_{dataset}_{model}_s{seed}'
    common = [sys.executable, str(ROOT/'scripts/run_experiment.py'), '--model_name',model,
        '--dataset',dataset,'--random_seed',str(seed),'--epoch','100','--eval_every','5',
        '--early_stop','4','--max_seconds','300','--threads','2','--eval_batch_size','256','--main_metric','NDCG@20',
        '--l2','1e-6','--run_name',name]
    if model == 'DiffRec':
        options = ['--dims','[64]','--steps','5','--batch_size','256','--lr','.0001','--optimizer','AdamW']
    else:
        options = ['--emb_size','64','--batch_size','32768' if model == 'LightGCN' else '2048','--lr','.001']
        if model == 'LightGCN':
            options += ['--n_layers','2']
    return name, common+options


def run(job):
    name, cmd = job
    output = ROOT/'results'/name
    if (output/'metrics.json').exists():
        result = json.loads((output/'metrics.json').read_text(encoding='utf-8'))
        return name, {k:result[k] for k in ['best_epoch','epochs_completed','stop_reason','elapsed_seconds','dev','test']}
    if output.exists():
        raise RuntimeError(f'Incomplete run already exists; inspect before retrying: {output}')
    print('START', name, flush=True)
    with (ROOT/'results'/(name+'_console.log')).open('w',encoding='utf-8') as log:
        subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    r = json.loads((output/'metrics.json').read_text(encoding='utf-8'))
    return name, {k:r[k] for k in ['best_epoch','epochs_completed','stop_reason','elapsed_seconds','dev','test']}


def main():
    jobs = [command(dataset,model,seed)
        for dataset in ['MovieLens_1M_TopK','Grocery_and_Gourmet_Food']
        for seed in [0,1,2] for model in ['BPRMF','LightGCN','DiffRec']]
    manifest = dict(protocol='100 epochs, dev NDCG@20, eval every5, patience4 evaluations, training soft budget300s',
                    workers=2, threads_per_worker=2, commands={name:cmd for name,cmd in jobs})
    manifest_path = ROOT/'results/round2_manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        # Old entry point defaulted to NDCG@20; make that implicit field explicit
        # for comparison without rewriting the historical manifest.
        for cmd in previous['commands'].values():
            if '--main_metric' not in cmd:
                cmd += ['--main_metric','NDCG@20']
        normalized = json.loads(json.dumps(manifest))
        for cmd in normalized['commands'].values():
            index = cmd.index('--main_metric')
            value = cmd[index+1]
            del cmd[index:index+2]
            cmd += ['--main_metric',value]
        if previous != normalized:
            raise RuntimeError('Existing manifest differs; do not silently replace a frozen protocol')
    else:
        manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    completed, failures = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(run,job):job[0] for job in jobs}
        while pending:
            done, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            for future in done:
                name = pending.pop(future)
                try:
                    _, result = future.result()
                    completed[name] = result
                    print('DONE',name,result,flush=True)
                except Exception as error:
                    failures[name] = str(error)
                    print('FAILED',name,str(error),flush=True)
            (ROOT/'results/round2_status.json').write_text(json.dumps(dict(
                completed=completed, failures=failures, remaining=len(pending)),indent=2),encoding='utf-8')
    if failures:
        raise RuntimeError(f'{len(failures)} runs failed; see round2_status.json')


if __name__ == '__main__':
    main()
