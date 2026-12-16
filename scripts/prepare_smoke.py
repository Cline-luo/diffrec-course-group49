"""Deterministic subset of official Grocery splits; NOT a formal dataset result."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT/'data/Grocery_and_Gourmet_Food'
    frames = {p: pd.read_csv(source/(p+'.csv'), sep='\t', usecols=['user_id','item_id','time']) for p in ['train','dev','test']}
    common = set.intersection(*(set(f.user_id) for f in frames.values()))
    selected = sorted(common)[:128]
    frames = {p: f[f.user_id.isin(selected)].copy() for p, f in frames.items()}
    users = {u:i+1 for i,u in enumerate(selected)}
    items = {v:i+1 for i,v in enumerate(sorted(set(pd.concat(frames.values()).item_id)))}
    destination = ROOT/'data/Grocery_smoke'
    destination.mkdir(exist_ok=True)
    for phase, frame in frames.items():
        frame.user_id = frame.user_id.map(users)
        frame.item_id = frame.item_id.map(items)
        frame.to_csv(destination/(phase+'.csv'), sep='\t', index=False)
    stats = dict(purpose='smoke only, not formal experimental evidence', users=len(users), items=len(items),
                 interactions={p:len(f) for p,f in frames.items()})
    (destination/'metadata.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(stats)


if __name__ == '__main__':
    main()
