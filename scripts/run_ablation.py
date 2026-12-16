"""Predefined MovieLens noise-scale ablation, same seed/config as round1."""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = []
    for scale in [0,.01,.1]:
        name = 'round1_MovieLens_1M_TopK_DiffRec_s0' if scale == .01 else f'ablation_MovieLens_DiffRec_noise{scale}_s0'
        folder = ROOT/'results'/name
        if not (folder/'metrics.json').exists():
            cmd = [sys.executable,str(ROOT/'scripts/run_experiment.py'),'--model_name','DiffRec',
                '--dataset','MovieLens_1M_TopK','--dims','[64]','--steps','5','--batch_size','256',
                '--lr','.0001','--optimizer','AdamW','--l2','1e-6','--epoch','10',
                '--eval_every','5','--early_stop','3','--eval_batch_size','256','--main_metric','NDCG@20',
                '--random_seed','0','--noise_scale',str(scale),'--run_name',name]
            print('START',name,flush=True)
            with (ROOT/'results'/(name+'_console.log')).open('w',encoding='utf-8') as output:
                subprocess.run(cmd,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
        result = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        rows.append(dict(noise_scale=scale,seed=0,best_epoch=result['best_epoch'],**result['test']))
        print('DONE', rows[-1],flush=True)
    with (ROOT/'results/noise_ablation.csv').open('w',encoding='utf-8-sig',newline='') as output:
        writer = csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
