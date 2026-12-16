"""Shared user-level full-ranking evaluation; never masks future test labels."""
import numpy as np
import torch
import logging
import time
import json
from pathlib import Path
from helpers.BaseRunner import BaseRunner


def ranking_metrics(ranked, targets, topks):
    result = {}
    for k in topks:
        recall, ndcg = [], []
        for row, truth in zip(ranked, targets):
            truth = set(truth)
            if not truth:
                raise ValueError('Cannot evaluate a user without positives')
            hits = np.array([int(int(i) in truth) for i in row[:k]])
            recall.append(hits.sum()/len(truth))
            discount = 1/np.log2(np.arange(len(hits))+2)
            ideal = (1/np.log2(np.arange(min(k, len(truth)))+2)).sum()
            ndcg.append(float((hits*discount).sum()/ideal))
        result[f'Recall@{k}'] = float(np.mean(recall))
        result[f'NDCG@{k}'] = float(np.mean(ndcg))
    return result


class CourseRunner(BaseRunner):
    def __init__(self, args):
        super().__init__(args)
        self.eval_every = getattr(args, 'eval_every', 1)
        self.training_history = []
        self.max_seconds = getattr(args, 'max_seconds', 0)
        self.stop_reason = 'epoch_limit'

    def train(self, data_dict):
        model = data_dict['train'].model
        best, stale = -float('inf'), 0
        run_started = time.perf_counter()
        for epoch in range(1, self.epoch+1):
            started = time.perf_counter()
            loss = self.fit(data_dict['train'], epoch)
            if not np.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            entry = dict(epoch=epoch, loss=loss, train_seconds=time.perf_counter()-started)
            budget_reached = self.max_seconds > 0 and time.perf_counter()-run_started >= self.max_seconds
            if epoch % self.eval_every == 0 or epoch == self.epoch or budget_reached:
                entry['dev'] = self.evaluate(data_dict['dev'], [self.main_topk], self.metrics)
                score = entry['dev'][self.main_metric]
                if score > best:
                    best, stale = score, 0
                    model.save_model()
                    self.best_epoch = epoch
                else:
                    stale += 1
            self.training_history.append(entry)
            Path(self.log_path, 'history.json').write_text(json.dumps(self.training_history, indent=2), encoding='utf-8')
            logging.info('%s', entry)
            if self.early_stop > 0 and stale >= self.early_stop:
                self.stop_reason = 'early_stopping'
                break
            if budget_reached:
                self.stop_reason = 'time_budget'
                break
        model.load_model()

    @torch.no_grad()
    def evaluate(self, dataset, topks, metrics):
        model, corpus, phase = dataset.model, dataset.corpus, dataset.phase
        model.eval()
        groups = corpus.data_df[phase].groupby('user_id').item_id.apply(set)
        users = groups.index.to_numpy()
        ranked = []
        device = next(model.parameters()).device
        # Recompute graph embeddings once per evaluation, not per user batch.
        if hasattr(model, 'encoder'):
            user_vectors, item_vectors = model.encoder(torch.arange(model.user_num, device=device),
                                                       torch.arange(model.item_num, device=device))
        elif hasattr(model, 'u_embeddings'):
            user_vectors, item_vectors = model.u_embeddings.weight, model.i_embeddings.weight
        else:
            user_vectors = item_vectors = None
        validation = corpus.data_df['dev'].groupby('user_id').item_id.apply(set).to_dict()
        for start in range(0, len(users), self.eval_batch_size):
            batch_users = users[start:start+self.eval_batch_size]
            ids = torch.as_tensor(batch_users, device=device, dtype=torch.long)
            if hasattr(model, 'diffusion'):
                scores = model.diffusion.predict(model.network, model.history_for(ids), model.sampling_steps)
                scores = torch.cat([scores.new_full((len(ids), 1), -torch.inf), scores], 1)
            elif user_vectors is not None:
                scores = user_vectors[ids] @ item_vectors.T
            else:
                raise TypeError('CourseRunner supports DiffRec, BPRMF, LightGCN')
            scores = scores.cpu().numpy().copy()
            if not np.isfinite(scores[:, 1:]).all():
                raise ValueError('Non-finite item scores before masking')
            scores[:, 0] = -np.inf
            for row, u in enumerate(batch_users):
                excluded = set(corpus.train_clicked_set[u])
                if phase == 'test':
                    excluded |= validation.get(u, set())
                if excluded & groups[u]:
                    raise ValueError(f'Positive/history overlap for user {u}: check data splits')
                scores[row, list(excluded)] = -np.inf
            # Stable ties: ascending item id. Exclude non-candidates even for tiny datasets.
            indices = stable_topk(scores, max(topks))
            ranked.extend(indices)
        return ranking_metrics(ranked, [groups[u] for u in users], topks)


def stable_topk(scores, k):
    k = min(k, scores.shape[1])
    cutoff = np.partition(scores, scores.shape[1]-k, axis=1)[:, -k]
    result = np.full((len(scores), k), -1, dtype=np.int64)
    for row, threshold in enumerate(cutoff):
        above = np.flatnonzero(scores[row] > threshold)
        ties = np.flatnonzero(scores[row] == threshold)[:k-len(above)]
        selected = np.concatenate([above, ties])
        selected = selected[np.lexsort((selected, -scores[row, selected]))]
        selected = selected[np.isfinite(scores[row, selected])]
        result[row, :len(selected)] = selected
    return result
