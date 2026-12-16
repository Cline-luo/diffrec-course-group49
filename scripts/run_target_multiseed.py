"""Complete target seeds 1/2 while preserving the existing seed-0 pilot."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import platform
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    original = json.loads((ROOT/'results/extension_manifest.json').read_text(encoding='utf-8'))['runs']
    jobs = {}
    for seed in [0,1,2]:
        for target in ['x0','eps']:
            source_name = f'extension_target_{target}_s0'
            source = original[source_name]
            config = json.loads((ROOT/'results'/source_name/'config.json').read_text(encoding='utf-8'))
            result = json.loads((ROOT/'results'/source_name/'metrics.json').read_text(encoding='utf-8'))
            for relative,digest in config['source_sha256'].items():
                assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==digest, f'Source changed: {relative}'
            for phase,digest in config['data_sha256'].items():
                file = Path(config['path'])/config['dataset']/(phase+'.csv')
                assert hashlib.sha256(file.read_bytes()).hexdigest()==digest, f'Data changed: {file}'
            assert torch.__version__ == result['torch'] and np.__version__ == result['numpy']
            assert platform.python_version() == result['python']
            name = f'extension_target_{target}_s{seed}'
            command = list(source['command'])
            command[command.index('--random_seed')+1] = str(seed)
            command[command.index('--run_name')+1] = name
            jobs[name] = dict(target=target,seed=seed,command=command)
    manifest = dict(workers=2,reuses_seed0=True,runs=jobs)
    path = ROOT/'results/target_multiseed_manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Frozen target manifest differs')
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
                print('DONE',name,{k:result[k] for k in ['best_epoch','epochs_completed','stop_reason','test']},flush=True)
            except Exception as error:
                status['failures'][name] = str(error)
                print('FAILED',name,str(error),flush=True)
            (ROOT/'results/target_multiseed_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    if status['failures']:
        raise RuntimeError('Inspect target_multiseed_status.json')


if __name__=='__main__':
    main()
