"""Check the archived simulation and path records, using only NumPy and the standard library."""
from pathlib import Path
import csv
import numpy as np
from records import load_file,FIELDS,bank,archive_parts

ROOT=Path(__file__).resolve().parent
INDEX={f:i for i,f in enumerate(FIELDS)}
GROUPS=('main','warm','dense','equal')
BANKS=('jump','poisson','steel')
SEEDS=range(2026,2031)
def audit():
    def csvfile(p):
        with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    index=csvfile(ROOT/'records/index.csv')
    assert len(index)==80 and len({(r['group'],r['seed'],r['bank']) for r in index})==80
    assert all(sum(p.stat().st_size for p in archive_parts(bank(r['group'],r['seed'],r['bank'])))==int(r['archive_bytes']) for r in index)
    assert len(list((ROOT/'records').glob('*/*.npz')))==95
    n_path=n_step=n_pulse=n_policy=n_arm_rows=0
    maxima=[0.,0.,0.]
    settings=csvfile(ROOT/'records'/'policies.csv')
    for study in GROUPS:
        per_seed=csvfile(ROOT/'results'/study/'per_seed.csv')
        summary=csvfile(ROOT/'results'/study/'summary.csv')
        n_methods=sum(r['group']==study for r in settings)
        for seed in SEEDS:
            paths=csvfile(ROOT/'tables'/study/f'paths_{seed}.csv')
            n_policy+=n_methods
            assert len(paths)==n_methods*60
            for sc in BANKS:
                trace,meta=load_file(bank(study,seed,sc))
                assert trace.shape==(366,n_methods,20,19)
                n_step+=int(np.prod(trace.shape[:3]))
                h=trace[...,INDEX['holding']]
                b=trace[...,INDEX['backlog']]
                d=.99**np.arange(len(trace),dtype=float)
                hd=np.einsum('t,tij->ij',d,h)
                bd=np.einsum('t,tij->ij',d,b)
                le=trace[...,INDEX['LE']].astype('int64')
                q=trace[...,INDEX['Q']].astype('int64')
                assert np.array_equal(q,le+trace[...,INDEX['SME']])
                assert np.isfinite(trace).all()
                expect={(i,j) for i in range(len(hd)) for j in range(hd.shape[1])}
                for r in paths:
                    if r['scenario']!=sc:continue
                    i,j=int(r['model']),int(r['path'])-1
                    expect.remove((i,j))
                    assert r['algo']==meta['algo'][i] and r['regime']==meta['regime'][i]
                    assert int(r['seed'])==seed and float(r['weight'])==meta['weight'][i]
                    assert q[:,i,j].sum()==float(r['Q']) and le[:,i,j].sum()==float(r['LE'])
                    assert (q[:,i,j]>0).sum()==int(r['positive'])
                    err=max(abs(float(r[k])-v) for k,v in [('hold',hd[i,j]),('back',bd[i,j]),('cost',hd[i,j]+bd[i,j])])
                    assert err<.0001,(study,seed,sc,i,j,err)
                    maxima[0]=max(maxima[0],err)
                    n_path+=1
                assert not expect
                for r in per_seed:
                    if int(r['seed'])!=seed or r['scenario']!=sc:continue
                    i,target=int(r['model']),int(r['target'])
                    pos=q[:,i]>0
                    ok=(100*le[:,i]>=target*q[:,i]) if r['rule']=='minimum' else ((q[:,i]-le[:,i])==((100-target)*q[:,i]+50)//100)
                    hits=(ok&pos).sum()
                    assert hits==int(r['hits']) and pos.sum()==int(r['positive'])
                    assert r['regime']!='hard' or hits==pos.sum()
                    assert abs(100*hits/pos.sum()-float(r['compliance']))<=1e-6
                    err=abs(float(r['cost'])-np.mean(hd[i]+bd[i]))
                    maxima[1]=max(maxima[1],err)
                    assert err<.001
                    n_arm_rows+=1
            if study=='main':
                for a in (0,20,50,100):
                    pulse,_=load_file(bank(study,seed,'pulse'+str(a)))
                    assert pulse.shape==(200,61,20,19)
                    n_pulse+=int(np.prod(pulse.shape[:3]))
        fields=['scenario','algo','regime','target','weight']
        for r in summary:
            g=[s for s in per_seed if all(s[k]==r[k] for k in fields)]
            assert len(g)==5 and {int(s['seed']) for s in g}==set(SEEDS)
            for k in ['cost','hold','back','compliance']:
                err=abs(float(r[k])-np.mean([float(s[k]) for s in g]))
                maxima[2]=max(maxima[2],err)
                assert err<.001,(k,err)
        print(study,len(per_seed),'rows checked',flush=True)
    assert (n_path,n_step,n_pulse,n_policy,n_arm_rows)==(44400,16250400,4880000,740,2700)
    print('Verified',n_path,'paths,',n_step+n_pulse,'trajectory steps,',n_policy,'trained policies.')
    print('Maximum absolute differences for paths, seed cost and summaries:',maxima)
if __name__=='__main__':audit()
