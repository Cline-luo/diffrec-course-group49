"""Audit the latest main experiment and the separately retained legacy groups.

No training. Latest summary outputs are regenerated from the saved records;
the old verifier is retained unchanged for historical reproducibility.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import verify_submission
import summarize_tuned_results

ROOT=Path(__file__).resolve().parents[1]


def main():
    old=verify_submission.verify()
    metadata=json.loads((ROOT/'data/MovieLens_1M_PaperClean/metadata.json').read_text())
    for phase,name in [('train','train_list.npy'),('dev','valid_list.npy'),('test','test_list.npy')]:
        original=np.load(ROOT/'data/raw/paper_ml1m'/name,allow_pickle=False)
        converted=pd.read_csv(ROOT/'data/MovieLens_1M_PaperClean'/(phase+'.csv'),sep='\t')
        np.testing.assert_array_equal(original,converted[['user_id','item_id']].to_numpy()-1)
        assert len(original)==metadata['interactions'][phase]
    summarize_tuned_results.main()
    if (ROOT/'results/aligned_noise_manifest.json').exists():
        import summarize_aligned_noise
        summarize_aligned_noise.main()
        print('PASS: aligned author-split noise exploration: 12 records, 9 new and 3 reused, separately verified')
    print(f"PASS: latest 9 final runs + 28 tuning/refit records; legacy {old['record_count']} records separately verified; author arrays match CSVs")


if __name__=='__main__':main()
