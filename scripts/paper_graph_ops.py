"""Fixed sparse propagation with a cached CSR transpose for dense gradients.

The adjacency is constant. This computes the same A@X and A.T@dY as native
autograd while avoiding repeated sparse layout conversions on CPU.
"""
import torch
from models.general.LightGCN import LGCNEncoder


class FixedSparseMultiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx,adj,transpose,x):
        ctx.save_for_backward(transpose)
        return torch.sparse.mm(adj,x)

    @staticmethod
    def backward(ctx,gradient):
        transpose,=ctx.saved_tensors
        return None,None,torch.sparse.mm(transpose,gradient.contiguous())


class PaperCPUEncoder(LGCNEncoder):
    def forward(self,users,items):
        x=torch.cat([self.embedding_dict['user_emb'],self.embedding_dict['item_emb']],0)
        layers=[x]
        for _ in self.layers:
            x=FixedSparseMultiply.apply(self.cached_csr,self.cached_transpose_csr,x)
            layers.append(x)
        all_vectors=torch.stack(layers,dim=1).mean(dim=1)
        return all_vectors[:self.user_count][users],all_vectors[self.user_count:][items]


def configure_cpu_graph(model):
    if not hasattr(model,'encoder') or next(model.parameters()).device.type!='cpu':return
    encoder=model.encoder
    # Nonpersistent caches preserve the original COO checkpoint format.
    encoder.register_buffer('cached_csr',encoder.sparse_norm_adj.to_sparse_csr(),persistent=False)
    encoder.register_buffer('cached_transpose_csr',encoder.sparse_norm_adj.transpose(0,1).to_sparse_csr(),persistent=False)
    encoder.__class__=PaperCPUEncoder
