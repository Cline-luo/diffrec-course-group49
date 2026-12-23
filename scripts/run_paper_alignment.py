"""First author-data alignment round: three models, author's reference seed 1."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import hashlib
import json
import subprocess
import sys
from pilot_paper_alignment import options

ROOT=Path(__file__).resolve().parents[1]


def main():
    jobs={}
    for model in ['DiffRec','LightGCN','BPRMF']:
        name=f'paperalign_author_{model}_s1'
        jobs[name]=[sys.executable,str(ROOT/'scripts/run_paper_experiment.py'),
            '--model_name',model,'--dataset','MovieLens_1M_PaperClean','--random_seed','1',
            '--epoch','1000','--eval_every','5','--early_stop','20','--main_metric','Recall@20',
            '--threads','4','--eval_batch_size','400','--max_seconds','3600','--run_name',name]+options(model)
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in [*(ROOT/'src').rglob('*.py'),*(ROOT/'scripts').glob('*paper*.py')]}
    manifest=dict(purpose='author data and DiffRec published clean configuration; framework baselines',
                  workers=2,seed=1,max_seconds_per_run=3600,commands=jobs,source_sha256=sources)
    path=ROOT/'results/paperalign_manifest.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==manifest,'Frozen manifest differs'
    else:path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    status=dict(completed={},failures={},remaining=list(jobs))
    def save():
        (ROOT/'results/paperalign_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    def run(name,cmd):
        folder=ROOT/'results'/name
        if not (folder/'metrics.json').exists():
            assert not folder.exists(),'Inspect incomplete run: '+name
            print('START',name,flush=True)
            with (ROOT/'results'/(name+'_console.log')).open('w',encoding='utf-8') as log:
                subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        return json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    save()
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(run,name,cmd):name for name,cmd in jobs.items()}
        while pending:
            done,_=wait(pending,timeout=20,return_when=FIRST_COMPLETED)
            for future in done:
                name=pending.pop(future)
                try:
                    result=future.result();status['completed'][name]=result
                    print('DONE',name,{k:result[k] for k in ['best_epoch','epochs_completed','stop_reason','dev','test']},flush=True)
                except Exception as exc:status['failures'][name]=str(exc);print('FAILED',name,str(exc),flush=True)
            status['remaining']=list(pending.values());save()
    if status['failures']:raise RuntimeError('Inspect paperalign_status.json')


if __name__=='__main__':main()
