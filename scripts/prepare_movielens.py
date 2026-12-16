"""ML-1M TopK: framework notebook's positive 5-core/global day split.

UTC calendar days make preprocessing independent of the host timezone.
No sampled-negative columns are needed for our full-ranking evaluator.
"""
import io
import json
from pathlib import Path
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    archive = ROOT/'data/raw/ml-1m.zip'
    with zipfile.ZipFile(archive) as z:
        text = io.StringIO(z.read('ml-1m/ratings.dat').decode('latin-1'))
        frame = pd.read_csv(text, sep='::', engine='python', names=['user_id','item_id','rating','time'])
    frame = frame[frame.rating >= 4].drop(columns='rating')
    while True:
        before = len(frame)
        frame = frame[frame.groupby('user_id').user_id.transform('size') >= 5]
        frame = frame[frame.groupby('item_id').item_id.transform('size') >= 5]
        if len(frame) == before:
            break
    # The notebook derives day boundaries from the retained interactions.
    frame['day'] = frame.time // 86400 - (frame.time // 86400).min()
    last_day = frame.day.max()
    splits = {'train':frame[frame.day <= int(last_day*.8)].copy(),
              'dev':frame[(frame.day > int(last_day*.8)) & (frame.day <= int(last_day*.9))].copy(),
              'test':frame[frame.day > int(last_day*.9)].copy()}
    train_users, train_items = set(splits['train'].user_id), set(splits['train'].item_id)
    for phase in ['dev','test']:
        splits[phase] = splits[phase][splits[phase].user_id.isin(train_users) & splits[phase].item_id.isin(train_items)].copy()
    frame = pd.concat(splits.values())
    mappings = {}
    for col in ['user_id','item_id']:
        mappings[col] = {int(v): i+1 for i,v in enumerate(sorted(frame[col].unique()))}
        for data in splits.values():
            data[col] = data[col].map(mappings[col])
    destination = ROOT/'data/MovieLens_1M_TopK'
    destination.mkdir(exist_ok=True)
    for phase, data in splits.items():
        data[['user_id','item_id','time']].sort_values(['user_id','time','item_id'], kind='stable').to_csv(destination/(phase+'.csv'), sep='\t', index=False)
    metadata = dict(source='https://files.grouplens.org/datasets/movielens/ml-1m.zip',
        preprocessing='rating>=4, iterative 5-core, global calendar day 80/10/10; warm users/items in dev/test',
        difference='framework notebook TopK rules; explicitly UTC day boundaries; full ranking instead of 99 sampled negatives',
        day_cutoffs=[int(last_day*.8),int(last_day*.9)],
        users=frame.user_id.nunique(), items=frame.item_id.nunique(),
        interactions={p:len(v) for p,v in splits.items()},
        cold_items_in_dev=len(set(splits['dev'].item_id)-set(splits['train'].item_id)),
        cold_items_in_test=len(set(splits['test'].item_id)-set(splits['train'].item_id)))
    (destination/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (destination/'id_maps.json').write_text(json.dumps(mappings), encoding='utf-8')
    print(metadata)


if __name__ == '__main__':
    main()
