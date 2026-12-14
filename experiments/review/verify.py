"""Reconstruct the primary table's counts from exported thresholds and held-out scores."""
import csv
import numpy as np
from experiments.review.eval import SEEDS, OUT, A


def load(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def verify():
    for root in (OUT,OUT/'batch64'):
        rows = load(root/'main.csv')
        classes = load(root/'classes.csv')
        checked = 0
        for seed in SEEDS:
            scores = np.load(root/f'scores_{seed}.npz')
            p, y = scores['test_scores'],scores['test_labels'].astype(bool)
            for row in rows:
                if int(row['seed'])!=seed or float(row['alpha'])!=A:
                    continue
                cols = [c for c in classes if all(c[k]==row[k] for k in ('seed','profile','method'))]
                assert [int(c['k']) for c in cols]==list(range(8))
                t = np.array([float(c['threshold']) for c in cols])
                weights = np.array([float(c['weight']) for c in cols])
                pred = p>=t
                fn = y & ~pred
                fp = ~y & pred
                assert np.array_equal(fn.sum(0),[int(c['fn']) for c in cols])
                assert np.array_equal(fp.sum(0),[int(c['fp']) for c in cols])
                assert fn.sum()==int(row['fn']) and fp.sum()==int(row['fp'])
                for key,value in dict(risk=(fn@weights).mean()/weights.sum(),
                                      any_miss=(fn.sum(1)>0).mean(),review=(pred.sum(1)>0).mean(),
                                      flags=(y.sum()+fp.sum()-fn.sum())/len(y),
                                      recall=1-fn.sum()/y.sum(),precision=1-fp.sum()/pred.sum()).items():
                    np.testing.assert_allclose(float(row[key]),value,rtol=0,atol=1e-12)
                checked += 1
        print(root,checked,'verified')
        assert checked==75


if __name__ == '__main__':
    verify()
