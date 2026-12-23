"""GPU-batched rollout and sequential / simultaneous clipped policy updates."""
import math
import torch as t
from core import (Design, OBS, HID, CRIT, TRACE, D, GAMMA, ACT_SHAPES,
                  init_state, observe, step, unpack, gru, sample, unroll, density,
                  critic_inputs, value)

class Run:
    """Capture one environment tick or one actor update and reuse its GPU kernels.
    The same tensor code runs eagerly for the CPU and the reference tests.
    """
    def __init__(self, fn, graph):
        self.fn=fn
        self.graph=None
        if graph:
            stream=t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                for _ in range(2):
                    fn()
            t.cuda.current_stream().wait_stream(stream)
            t.cuda.synchronize()
            self.graph=t.cuda.CUDAGraph()
            with t.cuda.graph(self.graph,stream=stream):
                self.out=fn()
    def __call__(self):
        if self.graph is None:
            return self.fn()
        self.graph.replay()
        return self.out

class Rollout:
    def __init__(self,ds,act,batch,horizon,graph=True,training=True):
        self.ds=ds
        self.act=act
        self.batch=batch
        self.horizon=horizon
        self.training=training
        new=lambda *shape:t.zeros(*shape,device=ds.device)
        self.state=init_state(ds,batch)
        self.h=new(3*ds.m,batch,HID)
        self.noise=new(horizon,3,1,batch,2)
        self.dem=new(horizon,batch)
        self.t=t.zeros(1,device=ds.device,dtype=t.long)
        self.trace=new(horizon,ds.m,batch,len(TRACE))
        if training:
            self.obs=new(horizon,3,ds.m,batch,OBS)
            self.u=new(horizon,3,ds.m,batch,2)
            self.old_y=new(horizon,3,ds.m,batch,5)
        self.runner=Run(self.tick,graph)

    @t.no_grad()
    def tick(self):
        i=self.t
        ds=self.ds
        d=self.dem.index_select(0,i).expand(ds.m,-1)
        obs=observe(ds,self.state,d)
        wx,b,wh,wo,bo=unpack(self.act.flatten(0,1),ACT_SHAPES)
        self.h.copy_(gru(t.baddbmm(b,obs.flatten(0,1),wx),self.h,wh))
        y=t.baddbmm(bo,self.h,wo).view(3,ds.m,self.batch,5)
        u=sample(y,self.noise.index_select(0,i)[0])
        new,record=step(ds,self.state,d,u)
        for old,n in zip(self.state,new):
            old.copy_(n)
        self.trace.index_copy_(0,i,record.unsqueeze(0))
        if self.training:
            self.obs.index_copy_(0,i,obs.unsqueeze(0))
            self.u.index_copy_(0,i,u.unsqueeze(0))
            self.old_y.index_copy_(0,i,y.unsqueeze(0))
        self.t.add_(1)

    @t.no_grad()
    def run(self,dem,noise=None):
        assert dem.shape==(self.horizon,self.batch)
        self.t.zero_()
        self.dem.copy_(dem)
        self.h.zero_()
        for el in self.state:
            el.zero_()
        if noise is None:
            self.noise.zero_()
        else:
            self.noise.copy_(noise)
        for _ in range(self.horizon):
            self.runner()
        return self.trace

def normalized(a):
    return (a-a.mean(dim=(0,2),keepdim=True))*t.rsqrt(a.var(dim=(0,2),correction=0,keepdim=True)+1e-8)

def gae_matrix(horizon,device,discount=GAMMA,gae=.95):
    ix=t.arange(horizon,device=device)
    k=ix.unsqueeze(0)-ix.unsqueeze(1)
    return (discount*gae)**k.clamp_min(0)*(k>=0)

def advantages(rew,v,mat):
    # Full episodes, zero terminal bootstrap. No truncated final batch.
    delta=rew+GAMMA*t.cat((v[1:],t.zeros_like(v[:1])),dim=0)-v
    raw=(mat@delta.flatten(1)).view_as(v)
    return raw+v,normalized(raw)

def adam_(p,m,v,grad,lr,step_num,limit=.5):
    """Independent clipping and Adam moments along every network row."""
    with t.no_grad():
        grad=grad*(limit/(grad.norm(dim=-1,keepdim=True)+1e-8)).clamp(max=1.)
        m.lerp_(grad,.1)
        v.mul_(.999).addcmul_(grad,grad,value=.001)
        p.sub_(lr*(m/(1-.9**step_num))/((v/(1-.999**step_num)).sqrt()+1e-5))

class Trainer:
    def __init__(self,rollout,critic,graph=True,epochs=3,entropy=.01,clip=.2,retain=.5):
        self.roll=rollout
        ds=self.ds=rollout.ds
        self.tmax=T=rollout.horizon
        M=ds.m
        B=rollout.batch
        self.epochs=epochs
        self.entropy=entropy
        self.clip=clip
        self.retain=retain
        self.mat=gae_matrix(T,ds.device)
        new=lambda *shape:t.zeros(*shape,device=ds.device)
        self.mask=new(2,T,1,B,1)
        self.actor=rollout.act
        self.critic=critic
        self.am,self.av=t.zeros_like(self.actor),t.zeros_like(self.actor)
        self.cm,self.cv=t.zeros_like(critic),t.zeros_like(critic)
        self.lr=new(1)
        self.steps=t.ones(1,device=ds.device)
        self.a=t.zeros_like(self.actor[0],requires_grad=True)
        self.c=t.zeros_like(critic[0],requires_grad=True)
        self.o=new(T,M,B,OBS)
        self.u=new(T,M,B,2)
        self.is_platform=new(1)
        self.yold=new(T,M,B,5)
        self.oldlog=new(T,M,B)
        self.weights=new(T,M,B)
        self.adv=new(T,M,B)
        self.returns=new(M,T*B)
        self.input=new(M,T*B,CRIT)
        self.ratios=new(T,M,B)
        # Graphs hold their own temporaries, not mutable model / optimizer states.
        self.a_grad=Run(self.actor_grad,graph)
        self.a_ratios=Run(self.eval_ratios,graph)
        self.c_grad=Run(self.critic_grad,graph)

    def actor_grad(self):
        y=unroll(self.a,self.o)
        lp,entropy=density(y,self.u,self.is_platform)
        r=(lp-self.oldlog).clamp(-20.,20.).exp()
        surrogate=t.minimum(r*self.adv,r.clamp(1-self.clip,1+self.clip)*self.adv)
        loss=-(surrogate+self.entropy*entropy).mean(dim=(0,2)).sum()
        return t.autograd.grad(loss,self.a)[0]

    @t.no_grad()
    def eval_ratios(self):
        lp,_=density(unroll(self.a,self.o),self.u,self.is_platform)
        self.ratios.copy_((lp-self.oldlog).clamp(-20.,20.).exp())

    def critic_grad(self):
        loss=(value(self.c,self.input)-self.returns).square().mean(1).sum()*.5
        return t.autograd.grad(loss,self.c)[0]

    def update(self,perm,lr,mask):
        R=self.roll
        T,M,B=self.tmax,self.ds.m,R.batch
        self.lr.fill_(lr)
        self.mask.copy_(mask)
        xs=critic_inputs(self.ds,R.obs,self.mask)
        rewards=R.trace[...,D["reward"]]
        self.weights.fill_(1.)
        metrics=[]
        for j,role in enumerate(perm):
            # Each value network is independent. The old value used here was
            # not touched by earlier agents and sees the original rollout mask.
            with t.no_grad():
                self.a.copy_(self.actor[role])
                self.c.copy_(self.critic[role])
                self.o.copy_(R.obs[:,role])
                self.u.copy_(R.u[:,role])
                self.is_platform.fill_(1. if role==0 else 0.)
                self.yold.copy_(R.old_y[:,role])
                self.oldlog.copy_(density(self.yold,self.u,self.is_platform)[0])
                self.input.copy_(xs[role].transpose(0,1).reshape(M,T*B,CRIT))
                v=value(self.c,self.input).view(M,T,B).transpose(0,1)
                ret,adv=advantages(rewards,v,self.mat)
                self.adv.copy_(adv*self.weights)
                self.returns.copy_(ret.transpose(0,1).reshape(M,T*B))
            for e in range(self.epochs):
                ga=self.a_grad()
                gc=self.c_grad()
                adam_(self.a,self.am[role],self.av[role],ga,self.lr,self.steps+e)
                adam_(self.c,self.cm[role],self.cv[role],gc,self.lr,self.steps+e)
            with t.no_grad():
                self.actor[role].copy_(self.a)
                self.critic[role].copy_(self.c)
                self.a_ratios()
                # MAPPO uses exactly 1; all gradients use the same frozen batch.
                # SPC sequential correction is the product of preceding ratios.
                self.weights.mul_(t.where(self.ds.happo,self.ratios,1.))
                metrics.append(((self.ratios-1)-self.ratios.clamp_min(1e-10).log()).mean((0,2)))
        self.steps.add_(self.epochs)
        return t.stack(metrics).mean(0)
