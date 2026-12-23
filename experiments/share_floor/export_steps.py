"""Read one main-study scenario from a saved trajectory.
All period accounting and compliance checks below use NumPy float64 or integers.
"""
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def export(seed,q,weight,scenario,path_no,dest):
    folder=HERE/'runs'/'main'/'LT1'/f'seed{seed}'
    conf=json.loads((folder/'training.json').read_text('utf8'))
    if q not in [a['q'] for a in conf['settings'] if a['regime']=='hard']:raise ValueError(q)
    regime='hard' if weight.lower()=='hard' else 'free' if float(weight)==0 else 'soft'
    lam=0 if regime!='soft' else float(weight)
    idx=[j for j,a in enumerate(conf['settings'])
        if a['algo']=='SPC' and a['regime']==regime and (a['q']==q or regime=='free') and a['lam']==lam]
    if len(idx)!=1:raise ValueError('Use one of --weight 0 / 1 / 5 / 20 / 100 / hard')
    filename=folder/f'{scenario}.npz'
    sha=json.loads((folder/'audit.json').read_text('utf8'))[scenario]['sha256']
    assert hashlib.sha256(filename.read_bytes()).hexdigest()==sha
    with np.load(filename,allow_pickle=False) as z:
        data=z['trace'][:,idx[0]].astype('float64')
        names=z['fields'].tolist()
        shock=z['shock'].astype('float64')
    assert 0<=path_no<=data.shape[1]
    head=['seed','scenario','regime','q','delta','weight','path','t']
    tail=['jump_component','actual_LE_pct','positive','compliant','shortfall_pp','discount','discounted_operating']
    # Replace a free policy's neutral internal gap by its score at the selected threshold.
    field={k:i for i,k in enumerate(names)}
    data[:,:,field['gap']]=np.maximum(data[:,:,field['S_target_share']]-(100-q)/100,0)
    if regime=='free':assert (data[:,:,field['penalty']]==0).all()
    dest=Path(dest) if dest else HERE/'results'/'traces'/f'{scenario}_seed{seed}_q{q}_{regime}_{lam:g}_path{path_no}.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(head+names+tail)
        for path in (range(data.shape[1]) if not path_no else [path_no-1]):
            for t,a in enumerate(data[:,path]):
                Q,L,S=map(lambda k:int(a[field[k]]),['Q','LE','SME'])
                assert Q==L+S
                positive=int(Q>0)
                ok=int(L*100>=q*Q) if Q else ''
                if regime=='hard' and Q:assert ok
                discount=conf['gamma']**t
                op=discount*(a[field['holding']]+a[field['backlog']])
                w.writerow([seed,scenario,regime,q/100,(q-50)/100,lam if regime!='hard' else '',path+1,t]+
                           a.tolist()+[shock[t,path],100*L/Q if Q else '',positive,ok,
                           max(0.,q-100*L/Q) if Q else '',discount,op])
    print(dest.resolve())
    return dest

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--target',type=int,default=90,help='Minimum share in percent')
    p.add_argument('--weight',default='20',help='0, 1, 5, 20, 100 or hard')
    p.add_argument('--scenario',choices=['jump','poisson','steel'],default='jump')
    p.add_argument('--path',type=int,default=1,help='1..20 or 0 for all paths')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    export(a.seed,a.target,a.weight,a.scenario,a.path,a.out)
