"""Numerical checks on threshold paths, ties, fallback and score transformations."""
import unittest
import numpy as np
from experiments.review.eval import W, MANUAL, dual_path, shared, metrics, path_risks


class TestCalibration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.p = rng.integers(0, 11, (101,8))/10
        self.y = rng.random(self.p.shape)<.35
        self.y[:,0] = False

    def test_path_risks(self):
        for w in (W,MANUAL):
            for work in (False,True):
                path = dual_path(self.p,self.y,w,work)
                risks = path_risks(path,self.p,self.y,w)
                self.assertTrue((np.diff(risks)<=0).all())
                self.assertEqual(risks[-1],0)
                np.testing.assert_allclose(risks, [metrics(self.p,self.y,t,w)['risk'] for t in path])

    def test_common_cutoff(self):
        for any_miss in (False,True):
            for budget in [.001,.01,.05,.1,.3,.9]:
                actual = shared(self.p,self.y,budget,any_miss)
                key = 'any_miss' if any_miss else 'risk'
                valid = [t for t in np.unique(self.p)
                         if (metrics(self.p,self.y,np.full(8,t),W)[key]*101+1)/102<=budget+1e-14]
                np.testing.assert_array_equal(actual,np.full(8,max(valid,default=0)))

    def test_rank_invariance(self):
        exponents = np.arange(1,9)
        path = dual_path(self.p,self.y,MANUAL,True)
        other = dual_path(self.p**exponents,self.y,MANUAL,True)
        np.testing.assert_allclose(path**exponents,other)
        np.testing.assert_array_equal(path_risks(path,self.p,self.y,W),
                                      path_risks(other,self.p**exponents,self.y,W))

    def test_flags_decomposition(self):
        m = metrics(self.p,self.y,np.full(8,.5),W)
        self.assertAlmostEqual(m['flags']*len(self.y),self.y.sum()-m['fn']+m['fp'])
        self.assertTrue(m['risk']<=m['any_miss']<=8*m['risk']+1e-12)


if __name__ == '__main__':
    unittest.main()
