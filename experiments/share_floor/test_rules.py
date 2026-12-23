"""Run python -m unittest -v test_rules. No costly training needed."""
import unittest
import numpy as np
import torch as t
from core import *
from engine import Rollout,Trainer,gae_matrix,advantages
from demand import jump,steel
from evaluate import verify,stats

class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.set_num_threads(1)
    def test_sign_and_rounding(self):
        # q = .50+delta, s_max=.50-delta. Check grid x every possible Q x 5 share logits.
        ds=Design([Arm("SPC","hard",q) for q in TARGETS],"LT1","cpu")
        q=t.arange(221,dtype=t.float32).repeat_interleave(5)
        raw_q=t.logit(q/220).expand(ds.m,-1)
        raw_s=t.tensor([-100.,-2.,0.,2.,100.]).repeat(221).expand_as(raw_q)
        _,Q,ss,L,S,g=split_orders(ds,raw_q,raw_s)
        self.assertTrue((Q==q).all() and (Q==L+S).all())
        self.assertTrue((L*100>=Q*ds.q).all() and (g==0).all())
        self.assertTrue((S[:,4::5]==((100-ds.q)*Q[:,4::5]//100)).all())
        self.assertTrue((S[-1]==0).all())
        self.assertTrue((S[:,1::5]<S[:,4::5]).any())
        self.assertEqual(int(S[TARGETS.index(70),7*5+4]),2)
        self.assertEqual(int(L[TARGETS.index(70),7*5+4]),5)
    def test_one_sided(self):
        ds=Design([Arm("SPC","soft",70,20)],"LT1","cpu")
        q=t.logit(t.tensor([[3.,10.,10.]])/220)
        s=t.logit(t.tensor([[.299,.2,.5]]))
        _,Q,ss,L,S,g=split_orders(ds,q,s)
        t.testing.assert_close(g,t.tensor([[0.,0.,.2]]))
        self.assertEqual(L[0,0].item(),2)
        self.assertLess(L[0,0].item()/3,.70)
        self.assertEqual(g[0,0],0.)
        self.assertAlmostEqual(float(ds.lam[0,0]*g[0,2]**2),.8,places=5)
    def test_no_same_period_leak(self):
        ds=Design([Arm("SPC","free",50)],"LT3","cpu")
        state=init_state(ds,1)
        state[0][...,2]=14.
        d=t.tensor([[90.]])
        a=observe(ds,state,d)
        b=observe(ds,state,d+9)
        self.assertTrue(t.equal(a[1:],b[1:]))
        state[0][...,2]=600.
        c=observe(ds,state,d)
        self.assertTrue(t.equal(a[:2],c[:2]))
        self.assertFalse(t.equal(a[2],c[2]))
        mask=t.zeros(2,1,1,1,1)
        f=critic_inputs(ds,a[None],mask)
        k=critic_inputs(ds,c[None],mask)
        self.assertTrue(t.equal(f[:2],k[:2]))
        self.assertFalse(t.equal(f[2],k[2]))
    def test_recurrence_masked_inventory(self):
        for lt in LEADS:
            ds=Design(arms((50,70,100),(20,)),lt,'cpu')
            actor,cv=initialize(ds,137)
            r=Rollout(ds,actor,4,18,False)
            d,flags=jump(4,18,158)
            data=r.run(t.tensor(d),t.randn_like(r.noise))
            verify(data.numpy(),d,ds,'minimum')
            for role in range(3):
                t.testing.assert_close(unroll(actor[role],r.obs[:,role]),r.old_y[:,role],atol=1e-5,rtol=1e-5)
            free=[stats(data[:,0].numpy(),flags,q,'minimum',0) for q in TARGETS]
            self.assertTrue((np.diff([z['compliance'] for z in free])<=0).all())
            self.assertEqual(len(set(z['cost'] for z in free)),1)
    def test_terminal_advantage(self):
        x=t.tensor([[[1.]],[[2.]],[[3.]]])
        v=x*.3
        ret,_=advantages(x,v,gae_matrix(3,'cpu'))
        expected=3.-.9
        self.assertAlmostEqual(ret[2].item(),3.,places=5)
        for i in (1,0):
            expected=x[i].item()+.99*v[i+1].item()-v[i].item()+.99*.95*expected
            self.assertAlmostEqual(ret[i].item(),v[i].item()+expected,places=5)
    def test_same_seed_free_and_hard_controls(self):
        ds=Design(arms((50,70),(20,)),'LT1','cpu')
        a,v=initialize(ds,114)
        for role in range(3):
            t.testing.assert_close(a[role,0],a[role,-3])
            t.testing.assert_close(a[role,-4],a[role,-1])
        r=Rollout(ds,a,5,24,False)
        tr=Trainer(r,v,False)
        d,_=jump(5,24,711)
        r.run(t.tensor(d),t.randn_like(r.noise))
        tr.update([0,1,2],.0005,t.rand_like(tr.mask)>.5)
        t.testing.assert_close(a[0,0],a[0,-3])
        self.assertFalse(t.equal(a[1,0],a[1,-3]))
        self.assertTrue((tr.weights[:,-3:]==1).all())
        self.assertFalse((tr.weights[:,:-3]==1).all())
    def test_bank(self):
        self.assertEqual(steel().shape,(366,20))
        self.assertFalse(np.array_equal(jump(20,366,3027)[0],jump(20,366,74028)[0]))
if __name__=="__main__":
    unittest.main()
