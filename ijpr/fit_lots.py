"""Second benchmark. Seed-specific lot splits and held-out scores."""
import hashlib
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from torch import nn

OUT = Path('results/ijpr')
SEEDS = (101,202,303,404,505)

def network():
    layers=[]
    for a,b in [(1,32),(32,64),(64,128)]:
        layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                       nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(128*25,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,9))

def run(seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    groups=rng.permutation(np.unique(lot))
    parts=np.split(groups,[5381,6457,8610])
    idx={k:np.flatnonzero(np.isin(lot,g)) for k,g in zip(('train','val','cal','test'),parts)}
    assert len(np.unique(np.concatenate(list(idx.values()))))==len(lot)
    # One random map per calibration lot, independent of scores or labels.
    order=rng.permutation(idx['cal'])
    idx['audit']=order[np.unique(lot[order],return_index=True)[1]]
    train=torch.as_tensor(idx['train'],device=device)
    model=network().to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=device=='cuda')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=12)
    @torch.no_grad()
    def predict(k):
        model.eval()
        return torch.cat([model(x[b]) for b in torch.as_tensor(idx[k],device=device).split(512)])
    best=np.inf
    for epoch in range(12):
        model.train()
        for b in train[torch.randperm(len(train),device=device)].split(512):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                loss=nn.functional.cross_entropy(model(x[b]),target[b])
            loss.backward()
            opt.step()
        sched.step()
        val=nn.functional.cross_entropy(predict('val'),target[idx['val']]).item()
        if val<best:
            weights=deepcopy(model.state_dict())
            best=val
            at=epoch+1
        print(seed,epoch+1,round(val,5),flush=True)
    model.load_state_dict(weights)
    torch.save(weights,f'checkpoints/ijpr/lot_{seed}.pt')
    saved=dict(idx,seed=seed,epoch=at)
    seen=set(hashes[idx['train']])
    for k in ('val','audit','test'):
        saved[k+'_scores']=predict(k).softmax(1).cpu().numpy()[:,:8]
        saved[k+'_labels']=np.eye(9,dtype=np.int8)[y[idx[k]],:8]
        saved[k+'_lot']=lot[idx[k]]
        saved[k+'_seen']=np.array([h in seen for h in hashes[idx[k]]])
    np.savez_compressed(OUT/f'lot_{seed}.npz',**saved)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    Path('checkpoints/ijpr').mkdir(parents=True,exist_ok=True)
    data=np.load('data/ijpr_wm.npz')
    images,y,lot=data['x'],data['y'],data['lot']
    hashes=np.array([hashlib.sha256(i).hexdigest() for i in images])
    print('Distinct resized maps:',len(np.unique(hashes)))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.deterministic=True
    x=torch.as_tensor(images[:,None],device=device,dtype=torch.float32)/2
    target=torch.as_tensor(y,device=device,dtype=torch.long)
    for seed in SEEDS:
        run(seed)
