"""Evaluate every chosen checkpoint on the same unseen data; independent NumPy audit.
Only pre-round squared gaps enter the training objective. Main compliance uses
post-round orders. The optional fixed-target comparison uses integer matching.
"""
import json, csv, argparse, hashlib
from pathlib import Path
import numpy as np
import torch as t
import core
from core import Arm, Design, D, TRACE, HOLD, BACK, GAMMA, CREF
from demand import test_banks
from engine import Rollout
from train import validate_trace, scores, ROOT

def verify(trace, demand, ds, rule):
    """Independent balance replay from integer orders; no reuse of the torch step."""
    q=trace[...,D['Q']]; le=trace[...,D['LE']]; sm=trace[...,D['SME']]
    beta=trace[...,D['S_target_share']]
    assert np.array_equal(trace[...,D['demand']],np.broadcast_to(demand[:,None,:],q.shape))
    assert np.array_equal(np.floor(trace[...,D['Q_target']]+.5),q)
    assert (np.floor(q)==q).all() and (np.floor(sm)==sm).all()
    assert (q==le+sm).all() and (np.minimum(le,sm)>=0).all()
    q_pct=np.array([a.q for a in ds.configs])[None,:,None]
    hard=np.array([a.regime=='hard' for a in ds.configs])[None,:,None]
    lam=np.array([a.lam for a in ds.configs])[None,:,None]
    raw=(beta*q+.5).astype(np.int32)
    if rule=='minimum':
        expected=np.where(hard,np.minimum(raw,((100-q_pct)*q)//100),raw)
        assert ((~hard)|(100*le>=q_pct*q)).all()
        gap=np.maximum(0.,beta-(100-q_pct)/100.)
    else:
        expected=np.where(hard,((100-q_pct)*q+50)//100,raw)
        gap=np.abs(beta-(100-q_pct)/100.)
    assert (sm==expected).all()
    assert np.max(np.abs(trace[...,D['penalty']]-lam*gap**2))<2e-5
    # Supplier and platform queues are recreated by shifts on the time axis.
    def lag(x,n):
        z=np.zeros_like(x)
        z[n:]=x[:-n]
        return z
    pl=lag(trace[...,D['ship_LE']],ds.lags[0])+lag(trace[...,D['ship_SME']],ds.lags[1])
    demand_all=np.stack((trace[...,D['demand']],le,sm),axis=-1)
    replen=trace[...,D['repl_LE']:D['repl_SME']+1]
    assert (np.floor(replen)==replen).all() and ((replen>=0)&(replen<=core.CAP)).all()
    arrivals=np.stack((pl,lag(replen[...,0],ds.lags[0]),lag(replen[...,1],ds.lags[1])),axis=-1)
    net=trace[...,D['net_P']:D['net_SME']+1]
    initial=lag(net,1)
    assert np.array_equal(net,(initial+arrivals)-demand_all)
    shipped=np.minimum(np.maximum(0,initial)+arrivals,np.maximum(0,-initial)+demand_all)
    assert np.array_equal(shipped,trace[...,[D['ship_P'],D['ship_LE'],D['ship_SME']]])
    h=np.maximum(0.,net)@np.array(HOLD)
    b=np.maximum(0.,-net)@np.array(BACK)
    assert np.allclose(trace[...,D['holding']],h,rtol=1e-6,atol=.001)
    assert np.allclose(trace[...,D['backlog']],b,rtol=1e-6,atol=.001)
    assert np.allclose(trace[...,D['reward']],-(h+b)/CREF-lam*gap**2,rtol=1e-5,atol=2e-5)
    return dict(steps=int(q.size),positive=int((q>0).sum()),
                max_cost_error=float(np.max(np.abs(h+b-trace[...,D['holding']]-trace[...,D['backlog']]))))

def quotient(x,y):
    return float(x/y) if y else float('nan')

def stats(a,shock,q_pct,rule,weight):
    """a: time, path, feature. Pool compliance over all positive-quantity periods."""
    tmax,k=a.shape[:2]
    disc=(GAMMA**np.arange(tmax))[:,None]
    get=lambda name:a[...,D[name]].astype(np.float64)
    q=get('Q')
    l=get('LE')
    s=get('SME')
    positive=q>0
    n=int(positive.sum())
    floor_pct=l*100>=q_pct*q
    equal_int=s==((100-q_pct)*q+50)//100
    ok=floor_pct if rule=='minimum' else equal_int
    hit=ok&positive
    s_raw=get('S_target_share')
    before=s_raw-(100-q_pct)/100
    after=np.divide(q*q_pct/100-l,q,where=positive,out=np.zeros_like(q))
    # Negatives mean LEs received more than the target.
    gap=np.maximum(0.,before) if rule=='minimum' else np.abs(before)
    actual_gap=np.maximum(0.,after) if rule=='minimum' else np.abs(after)
    jump=(shock>0)&positive
    nonjump=(shock==0)&positive
    avg=lambda x:float(np.sum(disc*x)/k)
    h=avg(get('holding'))
    b=avg(get('backlog'))
    penalty=avg(gap**2)*weight
    net=a[...,D['net_P']:D['net_SME']+1].astype(float)
    r=dict(cost=h+b,hold=h,back=b,undiscounted=float((get('holding')+get('backlog')).sum()/k),
           discounted_gap2=avg(gap**2),train_objective=(h+b)/CREF+penalty,
           unit_period_backlog=float((-np.minimum(net,0)).sum()/k),
           positive=n,hits=int(hit.sum()),compliance=100*quotient(hit.sum(),n),
           meets_floor=100*quotient((positive&floor_pct).sum(),n),
           exact_match=100*quotient((positive&equal_int).sum(),n),
           match_2pp=100*quotient(((np.abs(after)<=.020000001)&positive).sum(),n),
           match_5pp=100*quotient(((np.abs(after)<=.050000001)&positive).sum(),n),
           pre_gap_pp=100*quotient(gap[positive].sum(),n),
           realised_gap_pp=100*quotient(actual_gap[positive].sum(),n),
           rms_gap_pp=100*np.sqrt(quotient((gap[positive]**2).sum(),n)),
           positive_shortfall_pp=100*quotient(np.maximum(0,after).sum(),n),
           rounding_misses=int((positive&(~ok)&(gap<1e-7)).sum()),
           le_volume_pct=100*quotient(l.sum(),q.sum()),le_mean_pct=100*quotient((l[positive]/q[positive]).sum(),n),
           total_q=float(q.sum()/k),sme_qty=float(s.sum()/k),le_qty=float(l.sum()/k),
           n_jump=int(jump.sum()),jump_hit_pct=100*quotient(hit[jump].sum(),jump.sum()),
           normal_hit_pct=100*quotient(hit[nonjump].sum(),nonjump.sum()),
           jump_sme_qty=quotient(s[jump].sum(),jump.sum()),
           jump_sme_pct=100*quotient(s[jump].sum(),q[jump].sum()),
           jump_LE_back=quotient((-np.minimum(net[...,1],0))[jump].sum(),jump.sum()))
    for j,name in enumerate(['P','LE','SME']):
        r['hold_'+name]=avg(np.maximum(net[...,j],0)*HOLD[j])
        r['back_'+name]=avg(-np.minimum(net[...,j],0)*BACK[j])
    for name,orders in [('LE',l),('SME',s)]:
        num=get('repl_'+name).var(axis=0)
        den=orders.var(axis=0)
        valid=den>0
        r['valid_'+name]=int(valid.sum())
        r['BW_'+name]=float((num[valid]/den[valid]).mean()) if valid.any() else np.nan
    return r

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def evaluate(out,device='cuda',capture=True):
    out=Path(out)
    if not (out/'done.json').exists():
        raise ValueError('Only finished training runs may be used for final testing.')
    config=json.loads((out/'training.json').read_text('utf8'))
    rule=config.get('rule','minimum')
    seed=config['seed']
    ds=Design([Arm(**a) for a in config['settings']],config['lt'],device)
    chosen=t.load(out/'actors.pt',map_location='cpu',weights_only=True)
    act=chosen['actor'].to(device)
    selected=chosen['best_it'].tolist()
    assert all(i>0 for i in selected)
    roll=Rollout(ds,act,20,366,graph=capture and device=='cuda',training=False)
    rows=[]
    paths=[]
    checks={}
    threshold=sorted({a.q for a in ds.configs if a.regime=='hard'})
    for scenario,(bank,shocks) in test_banks().items():
        trace=roll.run(t.from_numpy(bank).to(device))
        validate_trace(trace,ds)
        a=trace.cpu().numpy()
        checks[scenario]=verify(a,bank,ds,rule)
        dest=out/f'{scenario}.npz'
        np.savez_compressed(dest,trace=a,fields=np.array(TRACE),demand=bank,shock=shocks)
        checks[scenario]['sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
        for j,arm in enumerate(ds.configs):
            base=dict(rule=rule,lt=ds.lt,seed=seed,scenario=scenario,model=j,algo=arm.algo,
                      regime=arm.regime,weight=arm.lam,selected_at=selected[j])
            trial=a[:,j]
            disc=(GAMMA**np.arange(366))[:,None]
            h=(disc*trial[...,D['holding']]).sum(0)
            b=(disc*trial[...,D['backlog']]).sum(0)
            le=trial[...,D['LE']]
            qt=trial[...,D['Q']]
            for k in range(20):
                paths.append(dict(**base,path=k+1,trained_target=arm.q if arm.regime!='free' else '',
                                  hold=h[k],back=b[k],cost=h[k]+b[k],LE=float(le[:,k].sum()),
                                  Q=float(qt[:,k].sum()),positive=int((qt[:,k]>0).sum())))
            series=[]
            for q in (threshold if arm.regime=='free' else [arm.q]):
                row=dict(**base,target=q,delta=(q-50)/100,**stats(trial,shocks,q,rule,arm.lam))
                assert abs(row['cost']-np.mean(h+b))<1e-5
                assert row['positive']>0
                if arm.regime=='hard':assert row['hits']==row['positive']
                series.append(row['compliance'])
                rows.append(row)
            if arm.regime=='free' and rule=='minimum':
                assert np.all(np.diff(series)<=0)
        print(scenario,checks[scenario],flush=True)
    write_csv(out/'metrics.csv',rows)
    write_csv(out/'paths.csv',paths)
    (out/'audit.json').write_text(json.dumps(checks,indent=2),'utf8')
    print('Audited:',out,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dirs',nargs='+',type=Path)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--eager',action='store_true')
    args=ap.parse_args()
    t.set_num_threads(1)
    for path in args.dirs:
        evaluate(path,args.device,not args.eager)
