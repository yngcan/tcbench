"""Temporal model contracts, independent of the optional author checkouts."""
import unittest
from importlib.util import find_spec
from pathlib import Path
import numpy as np
import networkx as nx
import tcbench as tc


@unittest.skipUnless(find_spec("torch_geometric"),"PyG required")
class AuditedModels(unittest.TestCase):
    def setUp(self):
        self.g=tc.Snapshot(2,nx.path_graph(22),tuple(f'A{i:03}' for i in range(22)))
        p=tc.get_candidates(self.g)
        p=p[np.random.default_rng(84).permutation(len(p))]
        self.train=tc.Samples(self.g,p[:60],np.tile([0,1],30))
        self.val=tc.Samples(self.g,p[60:180],np.tile([0,1],60))

    def test_selection(self):
        for name in ['GT','GraphGPS','GAE','VGAE']:
            model=tc.get_model(name,epochs=3,selection='hits50')
            model.fit(self.train,validation_data=self.val)
            scores=model.validation_scores_
            y=self.val.y
            hit=(scores[y==1]>np.sort(scores[y==0])[-50]).mean()
            self.assertEqual(model.best_validation_score_,hit)
            self.assertEqual(model.epoch_,1+np.argmax([x['hits50'] for x in model.history_]))
            np.testing.assert_array_equal(scores,model.decision_function(self.g,self.val.pairs[:,::-1]))

    def test_selection_no_validation(self):
        for name in ['GT','GraphGPS','GAE','VGAE']:
            model=tc.get_model(name,epochs=2).fit(self.train)
            self.assertEqual((model.epoch_,model.selection_),(2,'fixed'))
            self.assertEqual(model.history_,[])
            self.assertIsNone(model.best_validation_score_)

    def test_sampled_objective(self):
        import torch
        from tcbench.nn.autoencoder import reconstruction
        x=torch.tensor([-1000.,1000.],requires_grad=True)
        y=torch.tensor([1000.,1000.,-1000.],requires_grad=True)
        cost=reconstruction(x,y)
        self.assertAlmostEqual(cost.item(),(500+2000/3)/2,places=3)
        cost.backward()
        self.assertTrue(x.grad[0]<0 and y.grad[0]>0)

    def test_inner_product_and_kl(self):
        import torch
        from tcbench.models.autoencoder.vgae import build
        from tcbench.data.converters import edge_index
        m=build(5,tc.get_config('VGAE')).eval()
        self.assertTrue(all(p.ndim==2 for p in m.parameters()))
        x=torch.randn(22,5)
        e=edge_index(self.g)
        mu,s=m.encoder(x,e)
        torch.testing.assert_close(m.encode(x,e),mu)
        expected=.5*(mu.square()+torch.exp(2*s)-1-2*s).sum(1).mean()
        torch.testing.assert_close(m.kl_loss(),expected)
        torch.testing.assert_close(m.decode(mu,e,sigmoid=False),(mu@mu.T)[e[0],e[1]])

    def test_local_mask_and_isolate(self):
        import torch
        from tcbench.nn.gps import NeighborhoodAttention
        layer=NeighborhoodAttention(8,2,0).eval()
        x=torch.randn(5,8)
        edges=torch.tensor([[0,1,2,3],[1,0,3,2]])
        y=layer(x,edges)
        x[3]+=10
        self.assertTrue(y.isfinite().all())
        torch.testing.assert_close(y[:2],layer(x,edges)[:2],rtol=0,atol=0)

    def test_laplacian_and_rwse(self):
        from tcbench.nn.gps import laplacian,landing
        from tcbench.data.converters import edge_index
        edges=edge_index(self.g)
        p=laplacian(22,edges,8).numpy()
        a=nx.to_numpy_array(self.g.g)
        d=np.diag(a.sum(1)**(-.5))
        l=np.eye(22)-d@a@d
        np.testing.assert_allclose(l@p,p*np.linalg.eigvalsh(l)[None,1:9],atol=1e-6)
        np.testing.assert_allclose(p.T@p,np.eye(8),atol=1e-6)
        expected=np.stack([np.linalg.matrix_power(a/a.sum(1)[:,None],k).diagonal() for k in range(2,9)],1)
        np.testing.assert_allclose(landing(22,edges,8),expected,atol=1e-6)

    def test_disconnected_pe(self):
        import torch
        from tcbench.nn.gps import laplacian
        e=torch.tensor([[0,1,2,3],[1,0,3,2]])
        z=laplacian(5,e,8)
        self.assertTrue(z.isfinite().all())
        self.assertEqual(z[:,2:].abs().sum().item(),0)
        self.assertEqual(z[4].abs().sum().item(),0)

    def test_legacy_and_global(self):
        import torch
        from tcbench.models.transformer import gt,graphgps
        cfg=tc.get_config('GraphGPS')
        self.assertIsNone(graphgps.build(16,cfg|dict(local=False)).blocks[0].conv)
        for name in ('GT','GraphGPS'):
            model=tc.get_model(name,variant='legacy_083',epochs=1).fit(self.train)
            self.assertIsInstance(model.scorer_.network.blocks[0].norm2,torch.nn.LayerNorm)

    def test_normalization_controls(self):
        import torch
        for mode,policy,expected in [('gps','layer',torch.nn.LayerNorm),('legacy_083','batch',torch.nn.BatchNorm1d)]:
            m=tc.GraphGPS(variant=mode,normalization=policy,epochs=1).fit(self.train)
            for block in m.scorer_.network.blocks:
                for norm in [block.norm1,block.norm2,block.norm3]:
                    self.assertIsInstance(norm,expected)
        with self.assertRaises(ValueError):
            tc.GraphGPS(normalization="invalid")

    def test_guardrails(self):
        for k,v in [('GT',dict(variant='gps')),('GT',dict(lap_dim=0)),('GraphGPS',dict(pe_dim=64)),
                    ('GAE',dict(selection='test')),('VGAE',dict(dropout=1))]:
            with self.assertRaises(ValueError):
                tc.get_model(k,**v)

