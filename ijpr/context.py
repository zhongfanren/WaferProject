"""Compute leave-one-out within-lot evidence from untransformed images without labels."""
from .fit_lots import SEEDS,OUT,network
import numpy as np
import torch

def peers(p,lot):
    _,g,n=np.unique(lot,return_inverse=True,return_counts=True)
    sums=np.column_stack([np.bincount(g,weights=col) for col in p.T])
    return np.maximum(0,sums[g]-p)/np.maximum(1,n[g,None]-1)

if __name__=='__main__':
    device='cuda' if torch.cuda.is_available() else 'cpu'
    data=np.load('data/ijpr_wm.npz')
    x=torch.as_tensor(data['x'][:,None],device=device,dtype=torch.float32)/2
    m=network().to(device,memory_format=torch.channels_last).eval()
    for seed in SEEDS:
        d=np.load(OUT/f'lot_{seed}.npz')
        m.load_state_dict(torch.load(f'checkpoints/ijpr/lot_{seed}.pt',map_location=device,weights_only=True))
        with torch.no_grad():
            p=torch.cat([m(x[b]).softmax(1)[:,:8] for b in torch.as_tensor(d['cal'],device=device).split(512)]).cpu().numpy()
        rows=np.searchsorted(d['cal'],d['audit'])
        assert np.array_equal(d['cal'][rows],d['audit'])
        ctx={k:peers(d[k+'_scores'],d[k+'_lot']) for k in ('val','test')}
        ctx['audit']=peers(p,data['lot'][d['cal']])[rows]
        np.savez_compressed(OUT/f'context_{seed}.npz',**ctx)
