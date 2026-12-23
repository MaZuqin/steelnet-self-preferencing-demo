"""Startup diagnostic plus paired demand interventions for the chosen LT1 policies.
This supplement uses the 200-period / [80,99] timing from §6.6, but no action
transfer: same policy, same exogenous path, change demand in this window alone.
"""
from pathlib import Path
import argparse,json
import torch as t
import numpy as np
import pandas as pd
from core import Arm,Design,D
from engine import Rollout
from demand import jump
from evaluate import verify

def startup(out,cfg):
    z=np.load(out/'jump.npz')
    a=z['trace']
    jump=z['shock']>0
    rows=[]
    for j,arm in enumerate(cfg['settings']):
        if arm['algo']!='SPC':continue
        q=a[:,j,:,D['Q']]
        l=a[:,j,:,D['LE']]
        positive=q>0
        warm=np.arange(len(q))[:,None]<10
        for pct in (sorted({s['q'] for s in cfg['settings']}) if arm['regime']=='free' else [arm['q']]):
            fail=positive&(l*100<pct*q)
            at=np.where(fail)[0]
            def rate(when):
                n=(positive&when).sum()
                return 100*(1-(fail&when).sum()/n) if n else np.nan
            rows.append(dict(seed=cfg['seed'],model=j,regime=arm['regime'],target=pct,weight=arm['lam'],
                             misses=fail.sum(),miss_first5=fail[:5].sum(),miss_first10=fail[:10].sum(),
                             miss_first20=fail[:20].sum(),last_miss=int(at.max()) if at.size else -1,
                             miss_at_jump=(fail&jump).sum(),miss_at_jump_after10=(fail&jump&~warm).sum(),
                             positive=positive.sum(),R_after10=rate(~warm),R_after20=rate(np.arange(len(q))[:,None]>=20),
                             R_jump_after10=rate(jump&~warm),R_non_jump_after10=rate((~jump)&(~warm))))
    pd.DataFrame(rows).to_csv(out/'startup.csv',index=False)

def pulse(out,device):
    cfg=json.loads((out/'training.json').read_text('utf8'))
    assert cfg.get('rule','minimum')=='minimum'
    startup(out,cfg)
    checks=t.load(out/'actors.pt',map_location='cpu',weights_only=True)
    ix=[i for i,a in enumerate(cfg['settings']) if a['algo']=='SPC']
    ds=Design([Arm(**cfg['settings'][i]) for i in ix],cfg['lt'],device)
    act=checks['actor'][:,ix].contiguous().to(device)
    path,flags=jump(20,200,73981)
    rollout=Rollout(ds,act,20,200,device=='cuda',False)
    rows=[]
    traces=[]
    for boost in [0,20,50,100]:
        d=path.copy()
        d[80:100]*=np.float32(1.+boost/100)
        trace=rollout.run(t.from_numpy(d).to(device)).cpu().numpy().copy()
        verify(trace,d,ds,'minimum')
        if boost:
            assert np.array_equal(trace[:80],traces[0][:80])
        traces.append(trace)
        for j,arm in enumerate(ds.configs):
            a=trace[:,j]
            for q in (sorted({s.q for s in ds.configs}) if arm.regime=='free' else [arm.q]):
                for name,lo,hi in [('before',60,80),('during',80,100),('after',100,120)]:
                    get=lambda key:a[lo:hi,:,D[key]].astype(float)
                    total=get('Q')
                    le=get('LE')
                    sme=get('SME')
                    pos=total>0
                    hit=(le*100>=total*q)&pos
                    pp=100*np.maximum(0.,q/100-le[pos]/total[pos])
                    n=len(pp)
                    record=dict(seed=cfg['seed'],regime=arm.regime,target=q,weight=arm.lam,boost=boost,window=name,
                        hit_pct=100*hit.sum()/n,shortfall_pp=pp.mean(),SME_share=100*sme.sum()/total.sum(),
                        SME=sme.mean(),LE=le.mean(),Q=total.mean(),demand=get('demand').mean(),
                        LE_back=np.maximum(0,-get('net_LE')).mean(),LE_inv=np.maximum(0,get('net_LE')).mean(),
                        SME_back=np.maximum(0,-get('net_SME')).mean(),SME_inv=np.maximum(0,get('net_SME')).mean(),
                        P_back=np.maximum(0,-get('net_P')).mean(),holding=get('holding').mean(),
                        backlog=get('backlog').mean(),operating=(get('holding')+get('backlog')).mean())
                    rows.append(record)
    f=pd.DataFrame(rows)
    keys=['seed','regime','target','weight','window']
    data=f.columns[6:].tolist()
    base=f[f.boost==0].set_index(keys)
    f=f.join(base[data].add_prefix('base_'),on=keys)
    for name in data:
        f['change_'+name]=f[name]-f['base_'+name]
    assert np.allclose(f[f.window=='before'][['change_'+n for n in data]],0)
    f.to_csv(out/'pulse.csv',index=False)
    # Retain the intervention and unperturbed step records for repeated inspection.
    np.savez_compressed(out/'pulse.npz',trace=np.stack(traces),models=np.array(ix),
                        boost=np.array([0,20,50,100]),fields=np.array(list(D)),background=path,shock=flags)
    print('Pre-pulse equality / integer accounting passed:',out,flush=True)

def report(dirs,dest):
    dest.mkdir(exist_ok=True,parents=True)
    s=pd.concat([pd.read_csv(p/'startup.csv') for p in dirs])
    s.to_csv(dest/'startup_by_seed.csv',index=False)
    m=s.groupby(['target','regime','weight']).agg(
        misses=('misses','sum'),miss_first5=('miss_first5','sum'),miss_first10=('miss_first10','sum'),
        miss_first20=('miss_first20','sum'),last_miss_t=('last_miss','max'),
        miss_at_jump=('miss_at_jump','sum'),miss_at_jump_after10=('miss_at_jump_after10','sum'),
        R_after10=('R_after10','mean'),R_after20=('R_after20','mean'),
        R_jump_after10=('R_jump_after10','mean'),R_non_jump_after10=('R_non_jump_after10','mean'))
    m.to_csv(dest/'startup.csv')
    d=pd.concat([pd.read_csv(p/'pulse.csv') for p in dirs])
    d.to_csv(dest/'pulse_by_seed.csv',index=False)
    agg=d.groupby(['target','regime','weight','boost','window']).mean(numeric_only=True).drop(columns='seed')
    agg.to_csv(dest/'pulse.csv')
    for q in (50,70,90):
        print('q, misses and startup:',q,m.loc[(q,'soft',20)].round(2).to_dict())
        for reg,wt in [('soft',20),('hard',0)]:
            print(q,reg,agg.loc[(q,reg,wt,50,'during'),['hit_pct','change_SME','change_Q','change_LE_back']].round(3).to_dict())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dirs',nargs='+',type=Path)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--report-only',action='store_true')
    a=ap.parse_args()
    t.set_num_threads(1)
    if not a.report_only:
        for p in a.dirs:pulse(p,a.device)
    report(a.dirs,a.out)
