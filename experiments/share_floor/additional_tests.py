"""Extra checks for the alternative fixed split. Use only with the updated runner."""
import unittest
import numpy as np
import torch as t
from core import Arm,Design,split_orders,initialize
from engine import Rollout,Trainer
from train import validate_trace
from evaluate import verify,stats
from demand import jump
from supplement import plan

class Additional(unittest.TestCase):
    def test_rule(self):
        t.set_num_threads(1)
        ds=Design([Arm('SPC','soft',50,20,'minimum'),Arm('SPC','soft',50,20,'equal'),
                   Arm('SPC','hard',50,0,'minimum'),Arm('SPC','hard',50,0,'equal')],'LT1','cpu')
        # At 0.66 LE share the one-sided rule has no penalty, the two-sided rule does.
        u=t.logit(t.tensor([[.34,.5,.1,.9]]).expand(4,-1))
        x=t.logit(t.tensor([[100.,7.,0.,11.]])/220).expand(4,-1)
        _,Q,b,L,S,g=split_orders(ds,x,u)
        self.assertAlmostEqual(float(g[0,0]),0.)
        self.assertAlmostEqual(float(g[1,0]),.16,places=6)
        self.assertTrue((S[3]==t.tensor([50,4,0,6])).all())
        self.assertTrue(L[2,1]*2>=Q[2,1])
        self.assertEqual(float(L[3,1]),3.)
    def test_joint(self):
        t.set_num_threads(1)
        groups,starts=plan()
        ds=Design(sum(groups.values(),[]),'LT1','cpu')
        a,c=initialize(ds,2026,starts)
        r=Rollout(ds,a,3,14,False)
        d,flags=jump(3,14,28371)
        data=r.run(t.tensor(d),t.randn_like(r.noise))
        validate_trace(data,ds)
        offset=0
        for group,arms in groups.items():
            sds=Design(arms,'LT1','cpu')
            rule=arms[0].rule
            verify(data[:,offset:offset+len(arms)].numpy(),d,sds,rule)
            for i,arm in enumerate(arms):
                if arm.regime=='hard':
                    self.assertEqual(stats(data[:,i+offset].numpy(),flags,arm.q,rule,0)['compliance'],100)
            offset+=len(arms)
        tr=Trainer(r,c,False,epochs=2)
        kl=tr.update([1,2,0],.0005,t.rand_like(tr.mask)>.5)
        self.assertTrue(t.isfinite(kl).all())

if __name__=='__main__':unittest.main()
