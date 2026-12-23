"""Adapt author numeric split arrays to ReChorus, preserving every pair."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'data/raw/paper_ml1m'
    destination=ROOT/'data/MovieLens_1M_PaperClean'
    destination.mkdir(exist_ok=True)
    arrays={phase:np.load(source/name,allow_pickle=False) for phase,name in
            [('train','train_list.npy'),('dev','valid_list.npy'),('test','test_list.npy')]}
    pairs={phase:set(map(tuple,a.tolist())) for phase,a in arrays.items()}
    for phase,a in arrays.items():
        assert a.dtype==np.int64 and a.ndim==2 and a.shape[1]==2 and a.min()>=0
        assert len(pairs[phase])==len(a)
        assert set(a[:,0])==set(range(5949))
        assert a[:,1].max()<2810
    assert not (pairs['train']&pairs['dev'] or pairs['train']&pairs['test'] or pairs['dev']&pairs['test'])
    assert set(arrays['train'][:,1])==set(range(2810))
    for phase,a in arrays.items():
        frame=pd.DataFrame(a+1,columns=['user_id','item_id'])
        frame['time']=0  # source has no timestamp; not used by general models
        output=destination/(phase+'.csv')
        encoded=frame.to_csv(sep='\t',index=False,lineterminator='\n').encode('utf-8')
        if output.exists():
            assert output.read_bytes()==encoded, f'Existing data differs: {output}'
        else:
            output.write_bytes(encoded)
        recovered=pd.read_csv(output,sep='\t')[['user_id','item_id']].to_numpy()-1
        np.testing.assert_array_equal(a,recovered)
    metadata=dict(source='https://github.com/YiyanXu/DiffRec',commit='e42532f5f329a5f1c5230f05ad7e2930d77b9f75',
        dataset='author released ml-1m_clean.rar; no re-splitting or re-filtering',users=5949,items=2810,
        interactions={p:len(a) for p,a in arrays.items()},eval_users={p:len(set(a[:,0])) for p,a in arrays.items()},
        adaptation='numeric IDs +1 to reserve zero; time=0 placeholder, original NPY pairs preserved in order',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.npy')},
        data_sha256={p:hashlib.sha256((destination/(p+'.csv')).read_bytes()).hexdigest() for p in arrays})
    (destination/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
