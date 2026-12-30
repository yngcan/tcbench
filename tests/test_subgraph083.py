"""Method invariants independent of the optional upstream checkouts."""
import unittest
from importlib.util import find_spec
import networkx as nx
import numpy as np
import tcbench as tc


@unittest.skipUnless(find_spec('torch_geometric'), 'requires neural extras')
class Revision083(unittest.TestCase):
    def setUp(self):
        self.graph = tc.Snapshot(1, nx.path_graph(20), tuple('X'+str(i) for i in range(20)))
        p = tc.get_candidates(self.graph)
        idx = np.random.default_rng(83).permutation(len(p))
        self.train = tc.Samples(self.graph,p[idx[:60]],np.tile([0,1],30))
        self.valid = tc.Samples(self.graph,p[idx[60:160]],np.tile([1,0],50))

    def test_cut_edge_and_drnl(self):
        from tcbench.models.subgraph.seal import enclose
        a = tc.to_sparse(self.graph,weighted=False)
        ids,z,edges,_ = enclose(a, [5,6],2)
        self.assertFalse(np.any((edges[0]<2) & (edges[1]<2)))
        self.assertEqual(list(z), [1,1,0,0,0,0])
        ids,z,_,_ = enclose(a,[2,4],1)
        self.assertEqual(dict(zip(ids,z)),{1:0,2:1,3:2,4:1,5:0})

    def test_uncapped_labels_and_cache(self):
        from tcbench.models.subgraph.seal import drnl, Bank
        a = tc.to_sparse(self.graph,weighted=False)
        order = [0,19]+list(range(1,19))
        self.assertGreater(drnl(a[order][:,order]).max(), 16)
        cfg = tc.get_config('SEAL')
        s = Bank(self.graph,self.train.pairs[:3],cfg,[0])
        t = Bank(self.graph,self.train.pairs[:3],cfg,[1000000])
        self.assertEqual(len(s.cached),0)
        for x,y in zip(s[:],t[:]):
            for z,w in zip(x,y):
                np.testing.assert_array_equal(z,w)

    def test_pool_percentile(self):
        from tcbench.models.subgraph.seal import pool_size
        self.assertEqual(pool_size([100,10,17,18,19],.6),18)
        self.assertEqual(pool_size([2,3,5],.6),10)
        with self.assertRaises(ValueError):
            tc.SEAL(sort_k=9)

    def test_sketch_orientation(self):
        from tcbench.models.subgraph.sketch import Sketch, REVERSE
        a = tc.to_sparse(self.graph,weighted=False)
        p = np.array([[0,2],[7,9],[1,6]])
        for r in (1,2):
            sketch = Sketch(a,dict(tc.get_config("BUDDY"),hops=r,use_zero_one=True))
            x = sketch.features(p)
            self.assertEqual(x.shape,(3,3 if r==1 else 8))
            np.testing.assert_array_equal(x,sketch.features(p[:,::-1])[:,REVERSE[r]])
            if r==2:
                upstream = sketch.features(p,upstream=True)
                np.testing.assert_allclose(x[:,7]-upstream[:,7],x[:,0],atol=2e-6)

    def test_hll_isolates(self):
        from tcbench.models.subgraph.sketch import Sketch
        from scipy.sparse import csr_matrix
        x = Sketch(csr_matrix((4,4)),tc.get_config('ELPH'))
        self.assertTrue(np.isfinite(x.features(np.array([[1,2]]))).all())
        with self.assertRaises(ValueError):
            tc.BUDDY(hll_registers=180)

    def test_completion_formula(self):
        from tcbench.models.subgraph.ncnc import calibration
        import torch
        cfg = tc.get_config('NCNC')
        z = torch.tensor([-1e6, 5.,6.,7.,1e6],dtype=torch.float64)
        p = torch.sigmoid(2.5*(z-6))
        np.testing.assert_allclose(calibration(z,cfg), 1.05*.1*p/(.1*p+1-p),atol=1e-10)

    def test_auxiliary_gradient(self):
        from tcbench.models.subgraph.ncnc import completion_plan, completed_matrix
        import torch
        flags = []
        class Probe(torch.nn.Module):
            def forward(self, y, pairs, cn):
                flags.append((self.training, torch.is_grad_enabled()))
                return torch.ones(len(pairs))
        a = tc.to_sparse(self.graph,weighted=False)
        cfg = tc.get_config('NCNC')
        net = Probe().train()
        completed_matrix(net,None,completion_plan(a,self.train.pairs[:10],4),cfg)
        self.assertEqual(set(flags),{(True, False)})

    def test_mask_order(self):
        import torch
        from tcbench.models.subgraph.ncn import Encoder
        from tcbench.data.converters import edge_index
        edges = edge_index(self.graph)
        net = Encoder(3, tc.get_config('NCN')).train()
        x = torch.arange(60).reshape(20,3).float()
        torch.manual_seed(89)
        a = net(x,edges)
        torch.manual_seed(89)
        b = net(x,edges.flip(1))
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_holdout_selection(self):
        for model in ('SEAL','ELPH','BUDDY','NCN','NCNC'):
            with self.subTest(model=model):
                m = tc.get_model(model,epochs=2,selection='hits20').fit(self.train,validation_data=self.valid)
                s, y = m.validation_scores_, self.valid.y
                expected = (s[y==1]>np.sort(s[y==0])[-20]).mean()
                self.assertEqual(m.best_validation_score_,expected)
                self.assertEqual(m.epoch_, 1+np.argmax([r['hits20'] for r in m.history_]))
                self.assertEqual(m.threshold_source_,'validation')


if __name__ == '__main__':
    unittest.main()
