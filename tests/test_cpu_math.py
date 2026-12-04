# Created by hanjunyi
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.cpu_math import GDN, FullAttention, rms_norm, partial_rope, top8

torch.set_num_threads(1)

class MathTests(unittest.TestCase):
    def test_gdn_recurrent(self):
        rng = np.random.default_rng(1)
        conv = rng.normal(0, .2, (8192, 4)).astype(np.float32)
        alog = rng.normal(-2, .1, 32).astype(np.float32)
        dt = rng.normal(-1, .1, 32).astype(np.float32)
        norm = rng.normal(1, .1, 128).astype(np.float32)
        g = GDN(conv, alog, dt, norm)
        state = torch.zeros(32, 128, 128)
        history = torch.zeros(8192, 3)
        for _ in range(7):
            raw = rng.normal(0, .3, 8192).astype(np.float32)
            z = rng.normal(0, .2, 4096).astype(np.float32)
            a = rng.normal(0, .1, 32).astype(np.float32)
            b = rng.normal(0, .1, 32).astype(np.float32)
            actual = g.step(raw, z, a, b)
            seq = torch.cat((history, torch.from_numpy(raw)[:, None]), dim=1)
            history = seq[:, 1:].clone()
            mixed = F.silu((seq * torch.from_numpy(conv)).sum(-1))
            q, k, v = mixed[:2048].view(16,128), mixed[2048:4096].view(16,128), mixed[4096:].view(32,128)
            q = (q / torch.sqrt((q*q).sum(-1,keepdim=True)+1e-6)).repeat_interleave(2,0) / 128**.5
            k = (k / torch.sqrt((k*k).sum(-1,keepdim=True)+1e-6)).repeat_interleave(2,0)
            alpha = torch.exp(-torch.exp(torch.from_numpy(alog))*F.softplus(torch.from_numpy(a)+torch.from_numpy(dt)))
            state *= alpha[:,None,None]
            prediction = torch.einsum('hkv,hk->hv',state,k)
            delta = torch.sigmoid(torch.from_numpy(b))[:,None] * (v-prediction)
            state += torch.einsum('hk,hv->hkv',k,delta)
            y = torch.einsum('hkv,hk->hv',state,q)
            expected = y * torch.rsqrt((y*y).mean(-1,keepdim=True)+1e-6) * torch.from_numpy(norm) * F.silu(torch.from_numpy(z).view(32,128))
            np.testing.assert_allclose(actual, expected.flatten().numpy(), rtol=3e-5, atol=1e-6)
            np.testing.assert_allclose(g.state,state.numpy(),rtol=3e-5,atol=1e-7)
        g.reset()
        self.assertEqual(g.position,0)
        self.assertFalse(g.state.any())

    def test_norm(self):
        x = np.array([[1.,2.,3.]],dtype=np.float32)
        w = np.array([0.,.2,-.1],dtype=np.float32)
        ratio = x / np.sqrt(np.mean(x*x)+1e-6)
        np.testing.assert_allclose(rms_norm(x,w), ratio*(1+w))
        np.testing.assert_allclose(rms_norm(x,w,zero_centered=False),ratio*w)

    def test_attention(self):
        rng=np.random.default_rng(3)
        qn=rng.normal(0,.1,256).astype(np.float32);kn=rng.normal(0,.1,256).astype(np.float32)
        attn=FullAttention(qn,kn,max_tokens=8)
        keys=[];values=[]
        for pos in range(5):
            qg=rng.normal(0,.3,8192).astype(np.float32)
            k=rng.normal(0,.3,512).astype(np.float32);v=rng.normal(0,.3,512).astype(np.float32)
            y=attn.step(qg,k,v)
            qgt=torch.from_numpy(qg).view(16,512);qt=qgt[:,:256];kt=torch.from_numpy(k).view(2,256)
            qt=qt*torch.rsqrt((qt*qt).mean(-1,keepdim=True)+1e-6)*(1+torch.from_numpy(qn))
            kt=kt*torch.rsqrt((kt*kt).mean(-1,keepdim=True)+1e-6)*(1+torch.from_numpy(kn))
            freq=pos/(10000000.**(torch.arange(0,64,2).float()/64));c=freq.cos().repeat(2);s=freq.sin().repeat(2)
            def rope(t):
                r=t[:,:64];rot=torch.cat((-r[:,32:],r[:,:32]),dim=-1)
                return torch.cat((r*c+rot*s,t[:,64:]),dim=-1)
            qt=rope(qt);keys.append(rope(kt));values.append(torch.from_numpy(v).view(2,256))
            ks=torch.stack(keys).repeat_interleave(8,dim=1);vs=torch.stack(values).repeat_interleave(8,dim=1)
            scores=torch.einsum('hd,thd->ht',qt,ks)/16
            out=torch.einsum('ht,thd->hd',scores.softmax(-1),vs)*qgt[:,256:].sigmoid()
            np.testing.assert_allclose(y,out.flatten().numpy(),rtol=3e-5,atol=1e-6)
        attn.reset();self.assertEqual(attn.position,0)

    def test_router(self):
        x=np.arange(256,dtype=np.float32)*100
        ids,w=top8(x)
        np.testing.assert_array_equal(ids[:2],[255,254])
        self.assertTrue(np.isfinite(w).all());self.assertAlmostEqual(float(w.sum()),1.)
        ids,w=top8(np.zeros(256,dtype=np.float32))
        np.testing.assert_array_equal(ids,np.arange(8))
        with self.assertRaises(ValueError):top8(np.full(256,np.nan))

if __name__=='__main__':unittest.main()
