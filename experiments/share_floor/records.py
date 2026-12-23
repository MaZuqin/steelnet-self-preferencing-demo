"""Load the full LT-1 held-out trajectories using only NumPy. No retraining required.
The archive stores the continuous decisions and both supplier replenishments.
Integer orders and balances are deterministic. The float32 reduction order mirrors the original GPU computation.
All 19 fields are checked against the original trajectory SHA-256.
"""
from pathlib import Path
import argparse, hashlib, csv
import numpy as np

ROOT = Path(__file__).resolve().parent
FIELDS = ['demand','Q_target','Q','S_target_share','LE','SME','repl_LE','repl_SME',
          'ship_LE','ship_SME','ship_P','net_P','net_LE','net_SME','holding','backlog',
          'gap','penalty','reward']

def calculate(a):
    # Arrays run in (period, policy, path) order, with integer decisions <=220.
    x = a['Q_target']
    b = a['S_target_share']
    rl,rs = a['repl_LE'].astype('f'),a['repl_SME'].astype('f')
    demand = np.broadcast_to(a['demand'][:,None,:], x.shape)
    cap = ((100-a['q'].astype('f'))*np.float32(.01))[None,:,None]
    h = a['hard'][None,:,None]
    eq = a['equal'][None,:,None]
    weight = a['weight'][None,:,None]
    q = np.floor(x+np.float32(.5))
    den = (100-a['q'].astype('f'))[None,:,None]
    raw = np.floor(b*q+np.float32(.5))
    s = np.where(h,np.where(eq,np.floor((den*q+50)/100),
                            np.minimum(raw,np.floor(den*q/100))),raw)
    le = q-s
    demand_nodes = np.stack([demand,le,s],-1)
    net = np.zeros_like(demand_nodes)
    shipped = np.zeros_like(net)
    for t in range(len(x)):
        incoming = np.stack([shipped[t-1,...,1]+shipped[t-1,...,2],
                             rl[t-1],rs[t-1]],-1) if t else np.zeros_like(net[0])
        before = net[t-1] if t else np.zeros_like(net[0])
        shipped[t] = np.minimum(np.maximum(0,before)+incoming,
                                np.maximum(0,-before)+demand_nodes[t])
        net[t] = (before+incoming)-demand_nodes[t]
    def costs(state, price):
        term = np.maximum(state,0)*np.asarray(price, dtype='f')
        return (term[...,0]+term[...,2])+term[...,1]
    hold = costs(net,(100,20,20))
    back = costs(-net,(300,200,200))
    gap = np.where(eq,np.abs(b-cap),np.maximum(b-cap,0))
    penalty = weight*np.square(gap)
    reward = -(hold+back)*np.float32(1/10000)-penalty
    return np.stack([demand,x,q,b,le,s,rl,rs,shipped[...,1],shipped[...,2],shipped[...,0],
                     *np.moveaxis(net,-1,0),hold,back,gap,penalty,reward],-1).astype('<f4',copy=False)

OBSERVATIONS={'demand','shock','Q_target','S_target_share','repl_LE','repl_SME'}

def archive_parts(path):
    path=Path(path)
    if path.is_file():
        return [path]
    if path.parent.name=='main' and path.stem.split('_',1)[-1] in ('jump','poisson','steel'):
        return [path.with_name(f'{path.stem}_paths{which}.npz') for which in ('01-10','11-20')]
    raise FileNotFoundError(path)

def load_file(path):
    path=Path(path)
    if '_paths' in path.stem:
        path=path.with_name(path.stem.split('_paths',1)[0]+'.npz')
    parts=archive_parts(path)
    data=[]
    for part in parts:
        with np.load(part,allow_pickle=False) as f:
            if set(f.files)!=OBSERVATIONS:
                raise ValueError('Expected only six recorded simulation fields')
            data.append(dict(f))
    rec=data[0] if len(parts)==1 else {k:np.concatenate([d[k] for d in data],axis=-1) for k in OBSERVATIONS}
    study=path.parent.name
    seed,scenario=path.stem.split('_',1)
    with (path.parents[1]/'index.csv').open(encoding='utf-8') as file:
        [match]=[r for r in csv.DictReader(file) if (r['group'],r['seed'],r['bank'])==(study,seed,scenario)]
    assert [p.name for p in parts]==match['archive_files'].split('|')
    with (path.parents[1]/'policies.csv').open(encoding='utf-8') as file:
        rows=[r for r in csv.DictReader(file) if r['group']==study and
              (not scenario.startswith('pulse') or r['algo']=='SPC')]
    assert rec['Q_target'].shape==(int(match['horizon']),len(rows),int(match['paths']))
    rec.update(model=np.asarray([r['policy_id'] for r in rows],'i4'),
               q=np.asarray([r['target_pct'] for r in rows],'u1'),
               weight=np.asarray([r['lambda_SP'] for r in rows],'<f4'),
               hard=np.asarray([r['regime']=='hard' for r in rows]),
               equal=np.asarray([r['rule']=='equal' for r in rows]),
               algo=np.asarray([r['algo'] for r in rows]),regime=np.asarray([r['regime'] for r in rows]))
    z=calculate(rec)
    actual=hashlib.sha256(z.tobytes()).hexdigest()
    if actual!=match['trace_sha256']:
        raise ValueError(f'Trace mismatch for {path} ({actual})')
    return z,rec

def bank(group,seed,scenario):
    return ROOT/'records'/group/f'{seed}_{scenario}.npz'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=['main','warm','equal','dense'],default='main')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--scenario',default='jump',help='jump, poisson, steel, or main-only pulse0/20/50/100')
    p.add_argument('--model',type=int,help='Zero-based model id in the group. Omit to select 90%% / lambda=20 for the primary study.')
    p.add_argument('--path',type=int,default=1,help='One-based path number, 1 to 20')
    p.add_argument('--out',type=Path,default=Path('trajectory.csv'))
    p.add_argument('--check-all',action='store_true')
    opt=p.parse_args()
    if opt.check_all:
        n=0
        with (ROOT/'records'/'index.csv').open(encoding='utf-8') as f:
            cases=list(csv.DictReader(f))
        for row in cases:
            z,_=load_file(bank(row['group'],row['seed'],row['bank']))
            n+=int(np.prod(z.shape[:-1]))
        if n!=21130400:raise ValueError(f'Expected 21,130,400 recorded periods. Got {n}.')
        print('All trajectory arrays matched their original float32 SHA-256:',n)
        return
    z,a=load_file(bank(opt.group,opt.seed,opt.scenario))
    cond=a['model']==opt.model if opt.model is not None else (a['q']==90)&(a['weight']==20)
    if cond.sum()!=1 or not 1<=opt.path<=20:
        p.error('Choose a valid --model id for this group and --path between 1 and 20.')
    part=z[:,np.flatnonzero(cond)[0],opt.path-1]
    np.savetxt(opt.out,np.column_stack([np.arange(len(z)),part]),delimiter=',',
               header='t,'+','.join(FIELDS),comments='',fmt=['%d']+['%.9g']*len(FIELDS))
    print('Saved',opt.out)

if __name__=='__main__':
    main()
