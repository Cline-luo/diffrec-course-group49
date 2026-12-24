"""Explicit baseline embedding dropout; its location is our documented choice.

The paper gives probabilities but not the baseline implementation/location.
Training drops coordinates independently in user and candidate item vectors,
after graph propagation for LightGCN, with inverted-dropout scaling. Graph,
loss, sampling and evaluation are unchanged. Old experiment classes stay intact.
"""
import torch.nn.functional as F
from models.general.BPRMF import BPRMF
from models.general.LightGCN import LightGCN


def scores(model, users, items):
    users=F.dropout(users,p=model.dropout,training=model.training)
    items=F.dropout(items,p=model.dropout,training=model.training)
    return {'prediction':(users[:,None,:]*items).sum(-1)}


class TunedBPRMF(BPRMF):
    def forward(self,feed_dict):
        return scores(self,self.u_embeddings(feed_dict['user_id']),
                      self.i_embeddings(feed_dict['item_id']))


class TunedLightGCN(LightGCN):
    def forward(self,feed_dict):
        users,items=self.encoder(feed_dict['user_id'],feed_dict['item_id'])
        return scores(self,users,items)
