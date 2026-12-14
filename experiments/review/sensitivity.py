"""Paired post-hoc checks for path calibration. No tuning on test outcomes."""
import numpy as np
from experiments.review.eval import SEEDS, OUT, A, W, metrics, dual_path, path_risks, write, shared


def choose(path, p, y):
    risk = path_risks(path,p,y,W)
    return path[np.argmax((len(y)*risk+1)/(len(y)+1)<=A)]


def run():
    transforms, sizes = [], []
    for folder in (OUT,OUT/'batch64'):
        for seed in SEEDS:
            file = folder/f'scores_{seed}.npz'
            d = np.load(file)
            batch = 64 if folder.name=='batch64' else 256
            (v,z),(p,y),(q,u) = [(d[k+'_scores'].astype(float), d[k+'_labels'].astype(bool))
                                   for k in ('val','cal','test')]
            paths = {}
            powers = np.array([.5,2.]*4)
            for work, name in [(False,'Path-CRC'),(True,'Work-CRC')]:
                path = dual_path(v,z,W,work)
                paths[name] = path
                changed = dual_path(v**powers,z,W,work)
                t = choose(path,p,y)
                new = choose(changed,p**powers,y)
                flip = ((q>=t)!=(q**powers>=new)).any(1)
                if work:
                    assert not flip.any()
                transforms.append(dict(batch=batch,seed=seed,method=name,
                                       changed_wafers=flip.sum(),**metrics(q**powers,u,new,W)))
            for frac in (.1,.25,.5,1.):
                n = int(len(y)*frac)
                pc,yc = p[:n],y[:n]
                thresholds = {name:choose(path,pc,yc) for name,path in paths.items()}
                thresholds['Shared-CRC'] = shared(pc,yc,A)
                for name,t in thresholds.items():
                    sizes.append(dict(batch=batch,seed=seed,n=n,method=name,**metrics(q,u,t,W)))
    write('transforms',transforms)
    write('sizes',sizes)


if __name__ == '__main__':
    run()
