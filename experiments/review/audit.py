"""Audit legacy index overlap and verify the split provenance of both reruns."""
import hashlib
import json
from pathlib import Path
import numpy as np
import sklearn
import timm
import torch
from sklearn.metrics import f1_score
from experiments.legacy.baseline_comparison import load_model_and_splits
from wafer.config import ProjectConfig
from experiments.review.train import OUT, SEEDS, split


def audit():
    source = Path('data/wafermap_data.npz')
    x, y = np.load(source).values()
    hashes = np.array([hashlib.sha256(i).hexdigest() for i in x])
    ids = np.sort(np.unique(hashes, return_index=True)[1])
    tr, val, _, _ = split(np.arange(len(y)),42)
    report = dict(data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  n=int(len(x)), unique=int(len(ids)), nvalue3=int((x==3).sum()),
                  affected=int((x==3).any((1,2)).sum()),
                  unique_counts=y[ids].sum(0).tolist(), cardinality=np.bincount(y[ids].sum(1)).tolist(),
                  versions=dict(numpy=np.__version__, torch=torch.__version__,
                                timm=timm.__version__, sklearn=sklearn.__version__),
                  assumed_old_training_seed=42, old_overlap={}, verified_runs=[])
    path = 'checkpoints/resnet18_best_model.pt'
    ckpt = torch.load(path,map_location='cpu',weights_only=True)
    _, _, _, p, truth, *_ = load_model_and_splits(ProjectConfig(),path,42)
    np.testing.assert_array_equal(truth,y[val])
    report.update(old_val_f1=float(ckpt['val_f1']),
                  replay_val_f1=float(f1_score(truth,p>.5,average='macro')))
    for seed in SEEDS:
        _, _, cal, test = split(np.arange(len(y)),seed)
        report['old_overlap'][seed] = {
            name: dict(shared_indices=int(np.isin(group,tr).sum()),
                       seen_images=int(np.isin(hashes[group],hashes[tr]).sum()))
            for name,group in [('cal',cal),('test',test)]}
        for folder in (OUT,OUT/'batch64'):
            path = folder/f'scores_{seed}.npz'
            data = np.load(path)
            for k, part in zip(('train','val','cal','test'),split(ids,seed)):
                np.testing.assert_array_equal(data[k],part)
                if k != 'train':
                    np.testing.assert_array_equal(data[k+'_labels'],y[part])
                    p = data[k+'_scores']
                    assert p.shape==y[part].shape and np.all((p>=0)&(p<=1))
            assert data['epoch']==data['val_f1'].argmax()+1
            report['verified_runs'].append(dict(file=path.as_posix(), epoch=int(data['epoch']),
                                                val_f1=float(data['val_f1'].max())))
    (OUT/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    audit()
