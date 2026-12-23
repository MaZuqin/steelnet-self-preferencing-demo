"""Three-agent recurrent policies & inventory dynamics (manuscript §3–4).

Each leading batch row is a *different network*. No parameter sharing or
normalization across treatment arms, algorithms or roles. Cost unit: original.
"""
from dataclasses import dataclass
import math
import torch as t
from torch.nn import functional as F

TARGETS=(50,55,60,65,66,70,75,80,85,90,95,100)  # q=50%+delta; keep 66% too
LAMBDAS=(1,5,20,100)
LEADS={'LT1':(1,1),'LT2':(1,2),'LT3':(1,3),'LT4':(2,4),'LTR':(3,1)}
CAP=220.
CREF=10000.
HOLD=(100.,20.,20.)
BACK=(300.,200.,200.)
GAMMA=.99
OBS=32
HID=64
CRIT=48
TRACE=('demand','Q_target','Q','S_target_share','LE','SME','repl_LE','repl_SME',
       'ship_LE','ship_SME','ship_P','net_P','net_LE','net_SME','holding','backlog',
       'gap','penalty','reward')
D={x:i for i,x in enumerate(TRACE)}

@dataclass(frozen=True)
class Arm:
    algo: str
    regime: str
    q: int     # in percent; the free policy only uses a neutral context
    lam: float=0
    rule: str="minimum"

def arms(targets=TARGETS, weights=LAMBDAS):
    return ([Arm('SPC','free',50)]+[Arm('SPC','soft',q,v) for q in targets for v in weights]+
            [Arm('SPC','hard',q) for q in targets]+
            [Arm('MAPPO','free',50)]+[Arm('MAPPO','hard',q) for q in targets])

class Design:
    def __init__(self,configs,lt,device):
        self.configs=configs
        self.lt=lt
        self.lags=LEADS[lt]
        self.width=max(self.lags)
        self.m=len(configs)
        self.device=device
        self.q=t.tensor([a.q for a in configs],device=device,dtype=t.float32)[:,None]
        self.lam=t.tensor([a.lam for a in configs],device=device,dtype=t.float32)[:,None]
        self.hard=t.tensor([a.regime=='hard' for a in configs],device=device)[:,None]
        self.has_equal=any(a.rule=='equal' for a in configs)
        self.eq=t.tensor([a.rule=='equal' for a in configs],device=device)[:,None]
        self.happo=t.tensor([a.algo=='SPC' for a in configs],device=device)[:,None]
        self.cap_frac=t.where(self.hard,(100-self.q)/100,1.)
        self.ctx=t.cat([t.ones_like(self.q)*.5,(self.q-50)/100],1)[:,None,:]
        self.hcost=t.tensor(HOLD,device=device)
        self.bcost=t.tensor(BACK,device=device)
        self.insert=t.zeros((2,self.width),device=device)
        for j,lag in enumerate(self.lags):
            self.insert[j,lag-1]=1

def split_orders(design,latent_q,latent_s):
    """No clamping in soft or free arms. Shortfall is before integer rounding."""
    cont=CAP*latent_q.sigmoid()
    Q=t.floor(cont+.5)
    s=design.cap_frac*latent_s.sigmoid()
    S=t.floor(s*Q+.5)
    # Avoid floor(0.3*10)=2 caused by floating point 1-0.7.
    limit=t.floor(((100-design.q)*Q)/100.)
    S=t.where(design.hard,t.minimum(limit,S),S)
    gap=(s-(100-design.q)/100).relu()
    if design.has_equal:
        # Separate equality control: exact nearest integer split in the hard case,
        # absolute (then squared) target deviation in the soft case.
        fixed=design.eq & design.hard
        s=t.where(fixed,(100-design.q)/100,s)
        S=t.where(fixed,t.floor(((100-design.q)*Q+50)/100),S)
        gap=t.where(design.eq,(s-(100-design.q)/100).abs(),gap)
    return cont,Q,s,Q-S,S,gap

def init_state(ds,b):
    zeros=lambda *shape:t.zeros(ds.m,b,*shape,device=ds.device)
    return (zeros(3),zeros(2,ds.width),zeros(2,ds.width),zeros(2),zeros(2),
            zeros(2),zeros(),zeros())

def observe(ds,state,d):
    """(9a-c). Before arrivals. Supplier has no current order or demand.
    The platform sees its own two inbound queues and the LE observation only.
    """
    net,m_in,p_in,orders,repl,ships,prev_q,prev_s=state
    inv,back=net.relu(),(-net).relu()
    sup=t.cat([t.stack([inv[...,1:],back[...,1:],orders,repl,ships,p_in.sum(-1)],-1),
               m_in],-1)*.001
    la,sm=sup.unbind(2)
    p=t.cat([t.stack([inv[...,0]*.001,back[...,0]*.001,d*.001,
                      prev_q*0,prev_q*.001,prev_s],-1),
             p_in.flatten(2)*.001,la,ds.ctx.expand(-1,d.shape[1],-1)],-1)
    pad=lambda z:F.pad(z,(0,OBS-z.shape[-1]))
    return t.stack([pad(p),pad(la),pad(sm)],0)

def step(ds,state,d,u):
    """Synchronous actions. Queues index 0 arrives this period; no t+1 leakage."""
    net,mi,pi,*_=state
    cont,q,s,l,k,gap=split_orders(ds,u[0,...,0],u[0,...,1])
    replenish=t.floor(CAP*u[1:,...,0].transpose(0,1).transpose(1,2).sigmoid()+.5)
    orders=t.stack((l,k),-1)
    arrival=t.cat((pi[...,0].sum(-1,keepdim=True),mi[...,0]),-1)
    required=t.cat((d.unsqueeze(-1),orders),-1)
    shipped=t.minimum(net.relu()+arrival,(-net).relu()+required)
    end=net+arrival-required
    h=(end.relu()*ds.hcost).sum(-1)
    b=((-end).relu()*ds.bcost).sum(-1)
    def push(queue,new):
        return F.pad(queue[...,1:],(0,1))+new.unsqueeze(-1)*ds.insert
    new=(end,push(mi,replenish),push(pi,shipped[...,1:]),orders,replenish,
         shipped[...,1:],q,s)
    penalty=ds.lam*gap.square()
    reward=-(h+b)/CREF-penalty
    record=t.stack([d,cont,q,s,l,k,*replenish.unbind(-1),shipped[...,1],
                    shipped[...,2],shipped[...,0],*end.unbind(-1),h,b,gap,penalty,reward],-1)
    return new,record

# Flat weights make it possible to run many independent trials in parallel using bmm.
# Each role has its own input/hidden weights of an ordinary reset-update-new GRU.
ACT_SHAPES=((OBS,3*HID),(1,3*HID),(HID,3*HID),(HID,5),(1,5))
VAL_SHAPES=((CRIT,HID),(1,HID),(HID,HID),(1,HID),(HID,1),(1,1))

def unpack(theta,shapes):
    return [z.view(-1,*s) for z,s in zip(theta.split([math.prod(s) for s in shapes],-1),shapes)]

def gru(x,h,weight):
    r,z,n=x.chunk(3,-1)
    hr,hz,hn=t.bmm(h,weight).chunk(3,-1)
    gate=(z+hz).sigmoid()
    return gate*h+(1-gate)*(n+(r+hr).sigmoid()*hn).tanh()

def unroll(theta,obs):
    # Entire histories are recomputed under the current policy, h[-1]=0.
    # obs: (T, models, batch, obs_dim)
    T,M,B,_=obs.shape
    wx,b,wh,wout,bo=unpack(theta,ACT_SHAPES)
    x=t.baddbmm(b,obs.transpose(0,1).reshape(M,T*B,OBS),wx)
    h=obs.new_zeros((M,B,HID))
    hs=[]
    for xx in x.view(M,T,B,3*HID).unbind(1):
        h=gru(xx,h,wh)
        hs.append(h)
    y=t.baddbmm(bo,t.cat(hs,1),wout)
    return y.view(M,T,B,5).transpose(0,1)

def two_heads(y,u_q):
    # u_beta | u_Q. Log std of beta is a function of h, its mean also depends on u_Q.
    return y[...,2]+y[...,4]*u_q

def sample(y,noise):
    # y [3,model,path,5], noise [3,model,path,2]
    a=y[...,0]+y[...,1].clamp(-6.,-.25).exp()*noise[...,0]
    b=two_heads(y,a)+y[...,3].clamp(-6.,-.25).exp()*noise[...,1]
    return t.stack((a,b),-1)

def density(y,u,platform):
    # Constant terms in entropy and log density cancel in PPO.
    logs=y[...,1].clamp(-6.,-.25)
    logb=y[...,3].clamp(-6.,-.25)
    a=-.5*((u[...,0]-y[...,0])*(-logs).exp()).square()-logs
    b=-.5*((u[...,1]-two_heads(y,u[...,0]))*(-logb).exp()).square()-logb
    return a+platform*b,logs+platform*logb

def value(theta,obs):
    x1,b1,x2,b2,x3,b3=unpack(theta,VAL_SHAPES)
    h=t.baddbmm(b1,obs,x1).tanh()
    h=t.baddbmm(b2,h,x2).tanh()
    return t.baddbmm(b3,h,x3).squeeze(-1)

def critic_inputs(ds,obs,mask):
    # Role-specific mask (P,L see S intermittently; S sees P incl. L, and S).
    p,l,s=obs.unbind(1)
    p=p[...,:14+3*ds.width]
    l=l[...,:6+ds.width]
    s=s[...,:6+ds.width]
    def features(last_le,last_s):
        v=t.cat((p,last_le,last_s),-1)
        return F.pad(v,(0,CRIT-v.size(-1)))
    return t.stack((features(l,s*mask[0]),features(l,s*mask[1]),
                    features(l*0,s)),0)

def initialize(ds,seed,starts=None):
    """Trainable feedback initialization. No script/heuristic overrides at rollout.
    Quantity logit initially responds to current demand (suppliers: last order),
    local inventory position and actual outstanding queues via one GRU unit.
    Initial weights are paired between algorithms. All actor weights are learned.
    """
    g=t.Generator().manual_seed(seed)
    def make(shapes):
        theta=t.zeros(3,ds.m,sum(math.prod(s) for s in shapes))
        for mat,sh in zip(unpack(theta,shapes),shapes):
            if sh[0]>1:
                v=t.randn(3,1,*sh,generator=g)*(.32/math.sqrt(sh[0]))
                mat.view(3,ds.m,*sh).copy_(v)
        return theta
    act=make(ACT_SHAPES)
    val=make(VAL_SHAPES)
    wx,b,wh,wo,bo=unpack(act,ACT_SHAPES)
    wo.mul_(.12)
    wx[:,:,2*HID]=0
    wh[:,:,2*HID]=0
    b[:,0,HID]=-6.
    wo[:,0,:]=0
    wo[:,0,0]=4.0
    bo[:,0,1]=math.log(.105)
    bo[:,0,3]=math.log(.16)
    for i,arm in enumerate(ds.configs):
        cap=1-arm.q/100 if arm.regime=='hard' else 1.
        s0=min(.5,cap*.93) if starts is None else float(starts[i])
        p=min(.999,max(.001,s0/cap)) if cap>0 else .5
        bo[i,0,2]=math.log(p/(1-p))
        for role,share in enumerate((1.,1-s0,s0)):
            row=i+role*ds.m
            mean=max(.12,114*share)
            lead=ds.lags[role-1] if role else (1-s0)*ds.lags[0]+s0*ds.lags[1]
            # Small perturbation around a causal stock-position controller.
            # All quantities except the share are scaled by 1,000 at input.
            level=lead*mean+(12. if not role else 18.*share+2.)
            coeff=.68 if role==0 else .72
            react=1.23 if role==0 else .85
            gain=1/(4*max(9.,mean*(1-mean/CAP)))
            bo[row,0,0]=math.log(mean/(CAP-mean))
            if role and share<.001:
                continue
            b[row,0,2*HID]=(coeff*level-react*mean)*gain
            w=wx[row,:,2*HID]
            w[0]=-1000*gain*coeff
            w[1]=1000*gain*coeff
            w[2]=1000*gain*react
            w[6:6+ds.width*(2 if role==0 else 1)]=-1000*gain*coeff
            if role==0:
                w[6+2*ds.width+1]=-1000*gain*coeff
    return act.to(ds.device),val.to(ds.device)
