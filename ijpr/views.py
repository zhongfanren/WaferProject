"""Pre-specified square symmetries as additional confidence information."""
import numpy as np
import torch
from .fit_lots import OUT,network,SEEDS
from wafer.model import ResNet18Wafer
from pathlib import Path

device='cuda' if torch.cuda.is_available() else 'cpu'

@torch.no_grad()
def views(model,x,idx,lot):
    model.eval()
    parts=[]
    for b in torch.as_tensor(idx,device=device).split(384):
        batch=x[b]
        scores=[]
        for i in range(8):
            v=torch.rot90(batch,i%4,(2,3))
            logits=model(v.flip(3) if i>=4 else v)
            scores.append(logits.softmax(1)[:,:8] if lot else logits.sigmoid())
        parts.append(torch.stack(scores,dim=1).cpu().numpy())
    return np.vstack(parts)

if __name__=='__main__':
    for panel in ['Mixed64','Mixed256','Lots']:
        lot=panel=='Lots'
        if lot:
            x=np.load('data/ijpr_wm.npz')['x']
            model=network()
        else:
            x=np.load('data/wafermap_data.npz')['arr_0']
            model=ResNet18Wafer(pretrained=False)
        x=torch.as_tensor(x[:,None],device=device,dtype=torch.float32)/(2 if lot else 3)
        model.to(device,memory_format=torch.channels_last)
        for seed in SEEDS if lot else [42,52,62,72,82]:
            if lot:
                d=np.load(OUT/f'lot_{seed}.npz')
                model.load_state_dict(torch.load(f'checkpoints/ijpr/lot_{seed}.pt',weights_only=True,map_location=device))
            else:
                folder=Path('results/review')
                prefix=''
                if panel=='Mixed64':
                    folder=folder/'batch64'
                    prefix='batch64_'
                d=np.load(folder/f'scores_{seed}.npz')
                model.load_state_dict(torch.load(f'checkpoints/review/{prefix}resnet18_{seed}.pt',weights_only=True,map_location=device)['model_state_dict'])
            out={k:views(model,x,d[k],lot) for k in ('val','audit' if lot else 'cal','test')}
            print(panel,seed,np.max(abs(out['val'][:,0]-d['val_scores'])),flush=True)
            np.savez_compressed(OUT/f'views_{panel}_{seed}.npz',**out)
