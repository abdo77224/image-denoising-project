"""Tests techniques uniquement : aucun entraînement scientifique."""
import unittest
import torch
from models import DRANet, MWDCNN, DCANet
from models.dcanet import DILATIONS
from models.mwdcnn import dwt_haar,idwt_haar,DynamicConv,WEB

class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_forward_odd_and_tiny_rgb_gray(self):
        for channels in (1,3):
            for factory in (DRANet,MWDCNN,DCANet):
                with self.subTest(model=factory.__name__,channels=channels):
                    model=factory(in_ch=channels,c=8).eval()
                    for h,w in ((16,16),(17,19),(1,2)):
                        x=torch.rand(1,channels,h,w)
                        with torch.no_grad():
                            y=model(x)
                        self.assertEqual(y.shape,x.shape)
                        self.assertTrue(torch.isfinite(y).all().item())

    def test_backward_and_optimizer(self):
        for factory in (DRANet,MWDCNN,DCANet):
            with self.subTest(model=factory.__name__):
                model=factory(c=8).train()
                optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
                clean=torch.rand(2,1,16,16)
                noisy=clean+0.1*torch.randn_like(clean)
                optimizer.zero_grad()
                loss=(model(noisy)-clean).square().mean()
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                grads=[p.grad for p in model.parameters() if p.requires_grad]
                self.assertTrue(all(g is not None and torch.isfinite(g).all().item() for g in grads))
                self.assertTrue(any(g.abs().sum().item()>0 for g in grads))
                optimizer.step()

    def test_haar_perfect_reconstruction(self):
        x=torch.randn(2,3,12,14,dtype=torch.float64,requires_grad=True)
        y=idwt_haar(dwt_haar(x))
        torch.testing.assert_close(y,x,atol=1e-12,rtol=1e-12)
        y.sum().backward()
        torch.testing.assert_close(x.grad,torch.ones_like(x))
        with self.assertRaises(ValueError):
            dwt_haar(torch.randn(1,1,5,6))

    def test_db3_reconstruction(self):
        from pytorch_wavelets import DWTForward,DWTInverse
        a=DWTForward(J=1,wave="db3",mode="zero")
        b=DWTInverse(wave="db3",mode="zero")
        x=torch.randn(2,3,16,18)
        torch.testing.assert_close(b(a(x)),x,rtol=1e-5,atol=1e-5)

    def test_web_shapes(self):
        for wave in ("haar","db3"):
            x=torch.randn(2,8,13,15)
            self.assertEqual(WEB(8,wave)(x).shape,x.shape)

    def test_dynamic_batch_independence(self):
        model=DynamicConv(8).eval()
        x=torch.randn(3,8,9,11)
        torch.testing.assert_close(model(x),torch.cat([model(a[None]) for a in x]),rtol=1e-4,atol=1e-5)

    def test_dilations_and_sharing(self):
        model=DCANet(c=8)
        rates=tuple(block[0].dilation[0] for block in model.lower.layers)+(model.lower.tail.dilation[0],)
        self.assertEqual(rates,DILATIONS)
        self.assertEqual(rates,(1,2,3,4,5,6,7,8,7,6,5,4,3,2,1,1))
        dran=DRANet(c=8)
        calls=[0,0]
        def hook(i):
            def count(*args):
                calls[i]+=1
            return count
        handles=[dran.rab.register_forward_hook(hook(0)),dran.hdrab.register_forward_hook(hook(1))]
        with torch.no_grad(): dran(torch.rand(1,1,16,16))
        for handle in handles: handle.remove()
        self.assertEqual(calls,[5,5])

    def test_default_configs(self):
        for factory in (DRANet,MWDCNN,DCANet):
            with self.subTest(model=factory.__name__):
                model=factory().eval()
                n=sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f"{factory.__name__}: {n:,} paramètres entraînables")
                with torch.no_grad(): out=model(torch.rand(1,1,16,16))
                self.assertEqual(out.shape,(1,1,16,16))
                self.assertTrue(torch.isfinite(out).all().item())

if __name__=="__main__":
    unittest.main()
