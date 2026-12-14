"""Run from the project root after python -m experiments.review.train. No checkpoint required."""
from pathlib import Path
import csv
import numpy as np
from sklearn.metrics import precision_recall_curve

OUT = Path('results/review')
SEEDS = [42, 52, 62, 72, 82]
W = np.ones(8)
MANUAL = np.array([1.,1.,1.,1.,1.,4.,2.,3.])
A = .005


def dual_path(p, y, weights, work=False):
    # Penalty per unit-weight miss, equivalent to mu/(n * sum(w)).
    penalties = np.r_[0, np.geomspace(1e-10, 2., 401)]
    if work:
        penalties = np.r_[0, np.geomspace(.1, 2*len(y), 401)]
    path = []
    for col, truth, weight in zip(p.T, y.T, weights):
        s = np.sort(col[truth])
        t = np.unique(np.r_[0., s.astype(float), 1.])
        fn = np.searchsorted(s, t, side='left')
        reward = np.searchsorted(np.sort(col), t, side='left') if work else t
        best = (reward - weight * penalties[:,None] * fn).argmax(axis=1)
        path.append(t[best])
    path = np.vstack([np.stack(path, axis=1), np.zeros(8)])
    assert np.all(np.diff(path, axis=0) <= 0)
    return path


def path_risks(path, p, y, w):
    counts = [np.searchsorted(np.sort(col[truth]), thresholds, side='left')
              for col, truth, thresholds in zip(p.T, y.T, path.T)]
    return np.average(counts, axis=0, weights=w)/len(y)


def shared(p, y, a, any_miss=False):
    # Largest common cutoff satisfying (sum(loss)+1)/(n+1) <= a.
    scores = np.where(y, p, np.inf).min(1) if any_miss else p[y]
    allowed = int(np.floor(((len(y)+1)*a - 1)*(1 if any_miss else 8)))
    return cutoff(scores, allowed)


def cutoff(scores, allowed):
    if allowed < 0:
        return np.zeros(8)
    t = 1. if allowed >= len(scores) else min(1., np.partition(scores, allowed)[allowed])
    return np.full(8, t)


def methods(p, y, val_paths, a=A, w=W, full=True):
    n = len(y)
    local = dual_path(p, y, w)
    risks = path_risks(local, p, y, w)
    b = max(0., a - 1.6449*np.sqrt(a*(1-a)/n))
    yield 'Grid-CLT', local[np.argmax(risks <= b)], b
    bound = ((n+1)*a-1)/n
    for name,val_path in zip(('Path-CRC','Work-CRC'),val_paths):
        vr = path_risks(val_path, p, y, w)
        yield name, val_path[np.argmax(vr <= bound)] if bound >= 0 else np.zeros(8), bound
    if full:
        from wafer.crc import ConformalRiskController
        ctrl = ConformalRiskController(8, list(range(8)), dict(enumerate(w)),
                                       alpha=a, threshold_strategy='lagrangian')
        ctrl.calibrate(p,y.astype(float))
        yield 'Dual-CLT', ctrl.get_threshold_vector(), b
    if np.array_equal(w, W):
        yield 'Shared-CRC', shared(p,y,a), bound
        if full:
            yield 'Shared-CLT', cutoff(p[y],int(np.floor(8*n*b))), b
            yield 'Any-CRC', shared(p,y,a,True), bound
            yield 'Grid-raw', local[np.argmax(risks <= a)], a
            yield 'Grid-zero', local[np.argmax(risks == 0)], 0.


def metrics(p, y, t, w):
    pred = p >= t
    miss = y & ~pred
    tp = (pred & y).sum()
    return dict(risk=np.average(miss.mean(0),weights=w), unweighted=miss.mean(),
                any_miss=miss.any(1).mean(), recall=tp/y.sum(), precision=tp/max(pred.sum(),1),
                flags=pred.sum()/len(y), review=pred.any(1).mean(), fp=int((pred & ~y).sum()),
                fn=int(miss.sum()), normal_review=pred[~y.any(1)].any(1).mean())


def f1_thresholds(p, y):
    ts = []
    for col, truth in zip(p.T,y.T):
        pr, re, t = precision_recall_curve(truth,col)
        ts.append(t[(pr[:-1]*re[:-1]/(pr[:-1]+re[:-1]+1e-12)).argmax()])
    return np.array(ts)


def write(name, rows):
    with (OUT/(name+'.csv')).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate():
    rows, classes, repeat = [], [], []
    for seed in SEEDS:
        d = np.load(OUT/f'scores_{seed}.npz')
        ids = np.concatenate([d[k] for k in ('train','val','cal','test')])
        assert len(ids) == len(set(ids)) == 36991
        (v,z),(p,y),(q,u) = [(d[k+'_scores'],d[k+'_labels'].astype(bool)) for k in ('val','cal','test')]
        print(seed, int(d['epoch']), d['val_f1'].max(), len(v), len(p), len(q), u.sum(0), flush=True)
        path = [dual_path(v,z,W,work) for work in (False,True)]
        for w, budgets in [(W,[.001,.0025,A,.01,.02]),(MANUAL,[A])]:
            profile = 'equal' if w is W else 'manual'
            for a in budgets:
                rules = list(methods(p,y,path if w is W else [dual_path(v,z,w,h) for h in (False,True)],a,w))
                if w is W and a == A:
                    rules.extend([('Fixed', np.full(8,.5), None), ('Class-F1',f1_thresholds(v,z),None)])
                for name,t,b in rules:
                    key = dict(seed=seed,profile=profile,alpha=a,method=name)
                    m = metrics(q,u,t,w)
                    cal = metrics(p,y,t,w)
                    target = 'any_miss' if name=='Any-CRC' else 'risk'
                    if b is not None:
                        assert cal[target] <= max(0,b)+1e-12
                    rows.append(dict(**key, budget=b, cal=cal[target], over=int(m[target]>a), **m))
                    if a == A:
                        for k in range(8):
                            pred = q[:,k]>=t[k]
                            classes.append(dict(**key,k=k,weight=w[k],threshold=t[k],ncal=y[:,k].sum(),
                                                positives=u[:,k].sum(),fn=(~pred & u[:,k]).sum(),
                                                fp=(pred & ~u[:,k]).sum()))
        # Conditional split sensitivity only. No model tuning, no new training runs.
        pool_p, pool_y = np.vstack((p,q)), np.vstack((y,u))
        rng = np.random.default_rng(seed)
        for r in range(100):
            idx = rng.permutation(len(pool_y))
            ca, te = idx[:len(y)], idx[len(y):]
            for name,t,b in methods(pool_p[ca],pool_y[ca],path,full=False):
                m = metrics(pool_p[te],pool_y[te],t,W)
                repeat.append(dict(seed=seed,rep=r,method=name,over=int(m['risk']>A),**m))
    write('main', rows)
    write('classes', classes)
    write('resplits', repeat)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, choices=[64,256], default=64)
    if parser.parse_args().batch_size==64:
        OUT = OUT/'batch64'
    evaluate()
