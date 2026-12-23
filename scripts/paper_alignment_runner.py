"""Author-aligned checkpoint selection, separate from old course experiments."""
from pathlib import Path
import hashlib
import json
import logging
import time
import numpy as np
from helpers.CourseRunner import CourseRunner
from paper_graph_ops import configure_cpu_graph

ROOT=Path(__file__).resolve().parents[1]


class PaperAlignmentRunner(CourseRunner):
    def __init__(self,args):
        super().__init__(args)
        self.patience_epochs=args.early_stop
        config_path=Path(args.model_path).parent/'config.json'
        cfg=json.loads(config_path.read_text(encoding='utf-8'))
        cfg.update(selection_round_decimals=4,patience_epochs=self.patience_epochs,
            author_commit='e42532f5f329a5f1c5230f05ad7e2930d77b9f75',
            test_input='train only; no --tst_w_val',
            effective_diffrec_input_dropout=.5 if args.model_name=='DiffRec' else None)
        for name in ['run_paper_experiment.py','paper_alignment_runner.py','paper_graph_ops.py']:
            cfg['source_sha256']['scripts/'+name]=hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()
        config_path.write_text(json.dumps(cfg,indent=2),encoding='utf-8')

    def train(self,data_dict):
        model=data_dict['train'].model
        configure_cpu_graph(model)
        best=-float('inf'); self.best_epoch=0
        start=time.perf_counter()
        for epoch in range(1,self.epoch+1):
            # Match the original main.py: stop BEFORE training best_epoch+20.
            if epoch-self.best_epoch>=self.patience_epochs:
                self.stop_reason='early_stopping'
                break
            tick=time.perf_counter()
            loss=self.fit(data_dict['train'],epoch)
            if not np.isfinite(loss):raise ValueError('Nonfinite training loss')
            entry=dict(epoch=epoch,loss=loss,train_seconds=time.perf_counter()-tick)
            budget=self.max_seconds>0 and time.perf_counter()-start>=self.max_seconds
            if epoch%self.eval_every==0 or epoch==self.epoch or budget:
                entry['dev']=self.evaluate(data_dict['dev'],[self.main_topk],self.metrics)
                score=round(entry['dev'][self.main_metric],4)
                entry['selection_score']=score
                if score>best:
                    best=score;self.best_epoch=epoch;model.save_model()
            self.training_history.append(entry)
            Path(self.log_path,'history.json').write_text(json.dumps(self.training_history,indent=2),encoding='utf-8')
            logging.info('%s',entry)
            if budget:
                self.stop_reason='time_budget'
                break
        if not self.best_epoch:raise RuntimeError('No validation checkpoint was saved')
        model.load_model()
