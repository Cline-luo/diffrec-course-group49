"""Fixed, reproducible first comparison; no selection based on test results."""
import json
from pathlib import Path
import subprocess
import sys
import csv

ROOT = Path(__file__).resolve().parents[1]


def main():
    for dataset in ['MovieLens_1M_TopK','Grocery_and_Gourmet_Food']:
        for model in ['BPRMF','LightGCN','DiffRec']:
            name = f'round1_{dataset}_{model}_s0'
            folder = ROOT/'results'/name
            if (folder/'metrics.json').exists():
                print('Completed, skipping:',name,flush=True)
                continue
            options = ['--emb_size','64','--batch_size','2048','--lr','.001'] if model != 'DiffRec' else [
                '--dims','[64]','--steps','5','--batch_size','256','--lr','.0001','--optimizer','AdamW']
            if model == 'LightGCN':
                options = ['--emb_size','64','--batch_size','32768','--lr','.001','--n_layers','2']
            cmd = [sys.executable,str(ROOT/'scripts/run_experiment.py'),'--model_name',model,
                '--dataset',dataset,'--epoch','10','--eval_every','5','--early_stop','3','--main_metric','NDCG@20',
                '--eval_batch_size','256','--random_seed','0','--l2','1e-6','--run_name',name] + options
            print('START',name,flush=True)
            # Keep console compact; complete stdout/stderr is preserved beside metrics.
            capture = ROOT/'results'/(name+'_console.log')
            with capture.open('w',encoding='utf-8') as output:
                subprocess.run(cmd,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
            result = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
            print('DONE', name, result['test'], 'seconds', round(result['elapsed_seconds'],1),flush=True)
    rows = []
    for folder in sorted((ROOT/'results').glob('round1_*_s0')):
        if not (folder/'metrics.json').exists():
            continue
        config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
        result = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        rows.append(dict(dataset=config['dataset'], model=config['model_name'],seed=config['random_seed'],
            best_epoch=result['best_epoch'],elapsed_seconds=result['elapsed_seconds'],**result['test']))
    with (ROOT/'results/round1_summary.csv').open('w',encoding='utf-8-sig',newline='') as output:
        writer = csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
