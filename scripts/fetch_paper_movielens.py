"""Download the author-released ML-1M clean split and pinned reference files."""
from pathlib import Path
import hashlib
import json
import requests

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'e42532f5f329a5f1c5230f05ad7e2930d77b9f75'
BASE = f'https://raw.githubusercontent.com/YiyanXu/DiffRec/{COMMIT}/'


def main():
    files = {
        'datasets/ml-1m_clean.rar': ROOT/'data/raw/paper_ml-1m_clean.rar',
        **{f'DiffRec/{name}': ROOT/'references/paper_alignment'/name for name in
           ['main.py','inference.py','data_utils.py','evaluate_utils.py','run.sh']},
        **{f'DiffRec/models/{name}': ROOT/'references/paper_alignment/models'/name
           for name in ['DNN.py','gaussian_diffusion.py']},
    }
    session = requests.Session()
    session.proxies.update({'https':'http://127.0.0.1:7890','http':'http://127.0.0.1:7890'})
    records = {}
    for relative, destination in files.items():
        destination.parent.mkdir(parents=True,exist_ok=True)
        response = session.get(BASE+relative,timeout=90)
        response.raise_for_status()
        payload = response.content
        if destination.exists():
            assert destination.read_bytes() == payload, f'Existing source differs: {destination}'
        else:
            destination.write_bytes(payload)
        records[relative] = dict(url=BASE+relative,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
        print(relative,len(payload),flush=True)
    (ROOT/'references/paper_alignment/downloads.json').write_text(json.dumps(
        dict(repository='https://github.com/YiyanXu/DiffRec',commit=COMMIT,files=records),indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
