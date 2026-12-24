"""Two-pass coordinate search, validation-only refits, frozen three-seed finals.

Re-running resumes completed jobs. This is NOT an exhaustive Cartesian grid.
Search uses only rounded validation Recall@20, never test scores.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import hashlib
import itertools
import json
import subprocess
import sys
import threading
import time
from pilot_paper_alignment import options

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
PREFIX='papertune'
SPACE={'lr':[1e-5,1e-4,1e-3,1e-2],'l2':[1e-6,1e-5,1e-4],
       'dropout':[.1,.2,.3,.4,.5],'n_layers':[1,2,3]}
STATE={'started_unix':time.time(),'completed':{},'failures':{},'phase':'initializing'}
LOCK=threading.Lock()


def save():
    path=OUT/(PREFIX+'_status.json');temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(STATE,indent=2),encoding='utf-8');temp.replace(path)


def tag(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]


def run(model,cfg,stage,seed=1):
    name=f'{PREFIX}_{stage}_{model}_{tag(cfg)}_s{seed}'
    folder=OUT/name
    trial=stage=='search';validation_only=stage!='final'
    cmd=[sys.executable,str(ROOT/'scripts/run_paper_tuned_experiment.py'),
        '--model_name',model,'--dataset','MovieLens_1M_PaperClean','--random_seed',str(seed),
        '--epoch','1000','--eval_every','5','--early_stop','20','--main_metric','Recall@20',
        '--threads','2','--eval_batch_size','400','--max_seconds','240' if trial else '3600',
        '--run_name',name]
    if validation_only:cmd+=['--validation_only']
    if model=='DiffRec':cmd+=options(model)
    else:
        cmd+=['--emb_size','64','--batch_size','2048','--optimizer','Adam']
        for key,value in cfg.items():cmd+=['--'+key,str(value)]
    try:
        if not (folder/'metrics.json').exists():
            assert not folder.exists(),'Incomplete directory must be inspected: '+name
            print('START',name,cfg,flush=True)
            with (OUT/(name+'_console.log')).open('w',encoding='utf-8') as log:
                subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        actual=json.loads((folder/'config.json').read_text(encoding='utf-8'))
        assert actual['random_seed']==seed and actual['model_name']==model
        for key,value in cfg.items():assert actual[key]==value
        assert result['validation_only']==validation_only and ('test' not in result)==validation_only
        for rel,digest in actual['source_sha256'].items():
            assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
        record={'run':name,'model':model,'config':cfg,'seed':seed,'stage':stage,
                'score':round(result['dev']['Recall@20'],4),'raw_dev_recall20':result['dev']['Recall@20'],
                'stop_reason':result['stop_reason'],'epochs':result['epochs_completed'],
                'best_epoch':result['best_epoch'],'seconds':result['elapsed_seconds']}
        with LOCK:STATE['completed'][name]=record;save()
        print('DONE',name,record['score'],record['stop_reason'],record['epochs'],flush=True)
        return record
    except Exception as exc:
        with LOCK:STATE['failures'][name]=repr(exc);save()
        raise


def tune(model,pool):
    current={'lr':.001,'l2':1e-6,'dropout':.1}
    keys=['lr','l2','dropout']
    if model=='LightGCN':current['n_layers']=2;keys+=['n_layers']
    cache={}
    for sweep in range(2):
        for key in keys:
            candidates=[dict(current,**{key:v}) for v in SPACE[key]]
            pending={pool.submit(run,model,cfg,'search'):cfg for cfg in candidates if tag(cfg) not in cache}
            for future in as_completed(pending):
                item=future.result();cache[tag(item['config'])]=item
            # Preserve current configuration on rounded ties; otherwise use fixed candidate order.
            ordered=[current]+candidates
            current=max(ordered,key=lambda c:cache[tag(c)]['score']).copy()
            with LOCK:
                STATE.setdefault('coordinate_progress',{})[model]={'sweep':sweep+1,'dimension':key,'current':current}
                save()
    # Refit three best observed configurations to normal early stop/1000 epochs.
    top=sorted(cache.values(),key=lambda r:(-r['score'],r['run']))[:3]
    refs=[pool.submit(run,model,r['config'],'refit') for r in top]
    refits=[f.result() for f in refs]
    selected=max(refits,key=lambda r:r['score'])
    selection={'model':model,'search_trials':len(cache),'refits':refits,'selected':selected,
               'search_method':'two coordinate sweeps; three best validation candidates refitted',
               'selection_rule':'rounded validation Recall@20; fixed ordering on ties; no test evaluation'}
    (OUT/f'{PREFIX}_{model}_selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    return selection


def main():
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*(ROOT/'src').rglob('*.py'),*(ROOT/'scripts').glob('*paper*.py')]}
    manifest={'space':SPACE,'coordinate_sweeps':2,'top_refits_per_model':3,'trial_seed':1,
        'final_seeds':[0,1,2],'workers':3,'threads_per_worker':2,'trial_max_seconds':240,
        'refit_final_max_seconds':3600,'max_epochs':1000,'eval_every':5,'patience_epochs':20,
        'search_method':'coordinate search, not full Cartesian grid','source_sha256':sources,
        'dataset':'MovieLens_1M_PaperClean','test_policy':'never evaluated during search/refit; frozen selection before final jobs',
        'baseline_dropout':'independent inverted user/item embedding-coordinate dropout; after graph propagation for LightGCN; author location not disclosed',
        'fixed_baseline':{'emb_size':64,'optimizer':'Adam','batch_size':2048},
        'diffrec':'unchanged author released clean config in pilot_paper_alignment.options'}
    path=OUT/(PREFIX+'_manifest.json')
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==manifest,'Frozen sources/plan changed'
    else:path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    save()
    with ThreadPoolExecutor(max_workers=3) as pool:
        with ThreadPoolExecutor(max_workers=2) as coordinators:
            selected=list(coordinators.map(lambda m:tune(m,pool),['BPRMF','LightGCN']))
        frozen={s['model']:s['selected']['config'] for s in selected}
        frozen['DiffRec']={}
        selection={'selected':frozen,'seed_selection':1,'final_seeds':[0,1,2],
                   'basis':'validation-only refits; no test values available in selection inputs',
                   'selection_records':selected,'frozen_unix':time.time()}
        frozen_path=OUT/(PREFIX+'_frozen_selection.json')
        if frozen_path.exists():
            old=json.loads(frozen_path.read_text(encoding='utf-8'));assert old['selected']==frozen
        else:frozen_path.write_text(json.dumps(selection,indent=2),encoding='utf-8')
        with LOCK:STATE['phase']='frozen_multiseed_final';save()
        futures=[pool.submit(run,m,cfg,'final',seed) for m,cfg in frozen.items() for seed in [0,1,2]]
        for f in as_completed(futures):f.result()
    with LOCK:STATE['phase']='complete';save()
    print('ALL COMPLETE',flush=True)


if __name__=='__main__':main()
