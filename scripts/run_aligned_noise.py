"""Frozen four-scale, three-seed exploration on the author's split."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
SCALES=[0.,.005,.01,.1]
KEYS=['model_name','dataset','epoch','eval_every','early_stop','main_metric','threads',
    'eval_batch_size','max_seconds','dims','steps','emb_size','mean_type','noise_min','noise_max',
    'sampling_steps','sampling','loss_reweight','lr','l2','optimizer','batch_size','random_seed']
LOCK=threading.Lock()
STATE={'phase':'running','completed':{},'failures':{},'started_unix':time.time()}


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def check_sources(cfg):
    for rel,digest in cfg['source_sha256'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
    for phase,digest in cfg['data_sha256'].items():
        assert hashlib.sha256((ROOT/'data'/cfg['dataset']/(phase+'.csv')).read_bytes()).hexdigest()==digest


def save():
    p=OUT/'aligned_noise_status.json';temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(STATE,indent=2),encoding='utf-8');temp.replace(p)


def main():
    baselines={s:read(OUT/f'papertune_final_DiffRec_44136fa355b3_s{s}/config.json') for s in [0,1,2]}
    for cfg in baselines.values():check_sources(cfg);assert cfg['noise_scale']==.005
    jobs=[]
    for scale in SCALES:
        for seed in [0,1,2]:
            name=f'papertune_final_DiffRec_44136fa355b3_s{seed}' if scale==.005 else f'aligned_noise_scale{scale:g}_s{seed}'
            cfg=baselines[seed]
            cmd=[sys.executable,str(ROOT/'scripts/run_paper_tuned_experiment.py')]
            for key in KEYS:cmd+=['--'+key,str(cfg[key])]
            cmd+=['--noise_scale',str(scale),'--run_name',name]
            jobs.append(dict(scale=scale,seed=seed,run=name,reused=scale==.005,command=cmd))
    manifest=dict(scales=SCALES,seeds=[0,1,2],workers=3,jobs=jobs,
        baseline_source_sha256=baselines[0]['source_sha256'],data_sha256=baselines[0]['data_sha256'],
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        hypothesis='fixed noise sensitivity exploration; main configuration remains frozen; test results never used for parameter selection')
    path=OUT/'aligned_noise_manifest.json'
    if path.exists():assert read(path)==manifest,'Frozen plan changed'
    else:path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    def run(job):
        folder=OUT/job['run']
        try:
            if not (folder/'metrics.json').exists():
                assert not folder.exists(),'Inspect incomplete run '+job['run']
                print('START',job['run'],flush=True)
                with (OUT/(job['run']+'_console.log')).open('w',encoding='utf-8') as log:
                    subprocess.run(job['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            cfg=read(folder/'config.json');metrics=read(folder/'metrics.json');check_sources(cfg)
            assert cfg['noise_scale']==job['scale']
            for key in KEYS:assert cfg[key]==baselines[job['seed']][key],key
            assert cfg['source_sha256']==baselines[job['seed']]['source_sha256']
            record={k:job[k] for k in ['scale','seed','run','reused']}
            record.update(best_epoch=metrics['best_epoch'],epochs=metrics['epochs_completed'],
                stop_reason=metrics['stop_reason'],seconds=metrics['elapsed_seconds'])
            with LOCK:STATE['completed'][job['run']]=record;save()
            print('DONE',job['run'],record['stop_reason'],record['epochs'],flush=True)
        except Exception as exc:
            with LOCK:STATE['failures'][job['run']]=repr(exc);save()
            raise
    save()
    for job in jobs:
        if job['reused']:run(job)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(run,j) for j in jobs if not j['reused']]
        for future in as_completed(futures):future.result()
    STATE['phase']='complete';save();print('ALL COMPLETE',flush=True)


if __name__=='__main__':main()
