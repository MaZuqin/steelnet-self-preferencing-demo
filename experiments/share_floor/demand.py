"""Exogenous demand only. No policy has access to a future demand or jump flag."""
from pathlib import Path
import hashlib
import numpy as np

FOLDER = Path(__file__).resolve().parent
REAL_SHA = "4fe5526a21846a6970320c90755c5061c5af392b7f549383939b9b1fa379a523"

def jump(n, horizon, seed, *, demo_initial=False):
    """Equations (13a-d). Columns are paths. Match manuscript J0=0, v0=.02.
    demo_initial=True only for comparison with SteelNet's update at t=0.
    """
    rng = np.random.default_rng(seed)
    scale = np.linspace(92.,132.,n)
    dt=1./30
    v=np.full(n,0.020)
    j=np.zeros(n)
    d=np.empty((horizon,n),np.float32)
    shocks=np.empty_like(d)
    for t in range(horizon):
        if t or demo_initial:
            z=rng.standard_normal(n)
            zv=-.35*z+np.sqrt(1-.35**2)*rng.standard_normal(n)
            v=np.maximum(1e-8,v+2.2*(.030-v)*dt+.22*np.sqrt(v*dt)*zv)
            j=j-1.7*j*dt+np.sqrt(v*dt)*z
        level=scale*np.exp(j+.045*np.sin(t*2*np.pi/52)+.03*t/max(horizon-1,1))
        shock=np.where(rng.random(n)<.025,rng.normal(.22,.10,n),0.)
        d[t]=np.maximum(1,level*np.exp(shock))
        shocks[t]=shock
    return d,shocks

def poisson():
    streams=np.random.SeedSequence(3026).spawn(20)
    return np.stack([np.random.default_rng(r).poisson(m,366)
                     for r,m in zip(streams,np.linspace(92,132,20))],1).astype(np.float32)

def steel():
    path=FOLDER/'data'/'real_demand_wide.csv'
    if hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=REAL_SHA:
        raise ValueError("SteelNet Real20 failed checksum")
    raw=np.loadtxt(path,delimiter=",",skiprows=1)
    assert raw.shape==(366,21) and np.array_equal(raw[:,0],np.arange(366))
    assert np.isfinite(raw).all() and np.min(raw[:,1:])>=0
    return np.ascontiguousarray(raw[:,1:],dtype=np.float32)/np.float32(1000)

def test_banks():
    d,shock=jump(20,366,3027)
    return {'jump':(d,shock),'poisson':(poisson(),np.zeros_like(d)),
            'steel':(steel(),np.zeros_like(d))}
