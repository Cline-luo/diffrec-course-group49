"""Check numerically equivalent COO/CSR forward+backward on the actual graph."""
from pathlib import Path
import json
import time
import sys
import copy
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from paper_graph_ops import FixedSparseMultiply,configure_cpu_graph
from models.general.LightGCN import LGCNEncoder
from types import SimpleNamespace


def main():
    torch.set_num_threads(4)
    state=torch.load(ROOT/'results/paperalign_timing_LightGCN_s0/best.pt',weights_only=True,map_location='cpu')
    coo=state['encoder.sparse_norm_adj'];csr=coo.to_sparse_csr();transpose=coo.transpose(0,1).to_sparse_csr()
    torch.manual_seed(101);initial=torch.randn(coo.shape[0],64);probe=torch.randn_like(initial)
    output={};seconds={}
    for name,adj in [('coo',coo),('csr',csr),('cached_csr',csr)]:
        tick=time.perf_counter();x=initial.clone().requires_grad_()
        multiply=(lambda z:FixedSparseMultiply.apply(adj,transpose,z)) if name=='cached_csr' else (lambda z:torch.sparse.mm(adj,z))
        a=multiply(x);b=multiply(a)
        y=(x+a+b)/3
        (y*probe).sum().backward()
        seconds[name]=time.perf_counter()-tick
        output[name]=(y.detach(),x.grad)
    for name in ['csr','cached_csr']:
        for a,b in zip(output['coo'],output[name]):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    import scipy.sparse as sp
    ij=coo.indices().numpy();matrix=sp.coo_matrix((coo.values().numpy(),(ij[0],ij[1])),shape=coo.shape)
    normal=LGCNEncoder(5950,2811,64,matrix,2)
    normal.load_state_dict({k.removeprefix('encoder.'):v for k,v in state.items() if k.startswith('encoder.')})
    fast=copy.deepcopy(normal)
    configure_cpu_graph(SimpleNamespace(encoder=fast,parameters=fast.parameters))
    users=torch.arange(1,33);items=torch.arange(1,65).reshape(32,2)
    for encoder in [normal,fast]:
        optim=torch.optim.Adam(encoder.parameters(),lr=.001)
        a,b=encoder(users,items);scores=(a[:,None,:]*b).sum(-1)
        torch.nn.functional.softplus(scores[:,1]-scores[:,0]).mean().backward();optim.step()
    for a,b in zip(normal.parameters(),fast.parameters()):torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)
    assert not any('cached_' in k for k in fast.state_dict())
    normal.load_state_dict(fast.state_dict())
    for a,b in zip(normal(users,items),fast(users,items)):torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)
    result=dict(forward_backward_equivalence=True,optimizer_step_equivalence=True,
                original_checkpoint_format_compatible=True,nodes=coo.shape[0],nnz=coo._nnz(),seconds=seconds)
    (ROOT/'results/paperalign_cpu_graph_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result)


if __name__=='__main__':main()
