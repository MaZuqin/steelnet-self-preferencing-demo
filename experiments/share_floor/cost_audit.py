"""Independent cost decomposition from the per-node stock state, no training code.
The public release can also read the verified lossless float32 records.
"""
from pathlib import Path
import csv,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
def read(group,seed,sc):
    src=ROOT/'runs'/group/'LT1'/f'seed{seed}'/f'{sc}.npz'
    if src.is_file():
        with np.load(src,allow_pickle=False) as f:
            return f['trace'],f['fields'].tolist()
    from records import bank,load_file,FIELDS
    return load_file(bank(group,seed,sc))[0],FIELDS

def check(root):
    out=[]
    counted=[]
    maxima=[]
    for group in ('main','warm','dense','equal'):
        table=pd.read_csv(root/group/'per_seed.csv')
        for (seed,sc),v in table.groupby(['seed','scenario']):
            x,fields=read(group,seed,sc)
            T,M,K=x.shape[:3]
            assert (T,K)==(366,20)
            assert set(v.model)==set(range(M))
            counted.append(T*K*M)
            state=np.stack([x[...,fields.index('net_'+r)] for r in ('P','LE','SME')],-1).astype(np.float64)
            # Positive net stock and negative net stock are costed separately.
            h=np.maximum(state,0)@np.array([100.,20.,20.])
            b=np.maximum(-state,0)@np.array([300.,200.,200.])
            disc=.99**np.arange(T,dtype=float)
            total=lambda y:np.einsum('i,ijk->j',disc,y.astype(np.float64))/K
            H=total(h); B=total(b)
            reported_H=total(x[...,fields.index('holding')])
            reported_B=total(x[...,fields.index('backlog')])
            penalty=total(x[...,fields.index('penalty')])
            from_reward=total(-x[...,fields.index('reward')])
            assert np.max(np.abs(from_reward-(reported_H+reported_B)/10000-penalty))<.0001
            assert np.max(np.abs(H-reported_H))<.01 and np.max(np.abs(B-reported_B))<.01
            for r in v.itertuples():
                i=r.model
                assert abs(r.cost-reported_H[i]-reported_B[i])<.001
                assert abs(r.cost-H[i]-B[i])<.01
                assert abs(r.train_objective-r.cost/10000-r.weight*r.discounted_gap2)<.00002
                assert abs(r.weight*r.discounted_gap2-penalty[i])<.0001
                assert r.regime=='soft' or penalty[i]==0
                maxima.append(abs(r.cost-H[i]-B[i]))
                out.append(dict(study=group,scenario=sc,seed=seed,algo=r.algo,regime=r.regime,
                         target=r.target,weight=r.weight,model=i,JC_in_table=r.cost,JH_state=H[i],JB_state=B[i],
                         JC_state=H[i]+B[i],JC_from_cost_fields=reported_H[i]+reported_B[i],
                         abs_state_error=abs(r.cost-H[i]-B[i]),penalty_scaled=penalty[i],
                         excluded_penalty_in_cost_units=penalty[i]*10000,
                         scaled_training_objective=r.train_objective,JC_if_penalty_added=r.train_objective*10000))
    seedframe=pd.DataFrame(out)
    s=seedframe.groupby(['study','scenario','algo','regime','target','weight'],as_index=False).mean(numeric_only=True)
    for group in ('main','warm','equal','dense'):
        raw=pd.read_csv(root/group/'summary.csv')
        t=s[s.study==group].merge(raw,on=['scenario','algo','regime','target','weight'],validate='one_to_one')
        assert len(t)==len(raw)
        np.testing.assert_allclose(t.JC_from_cost_fields,t.cost,rtol=0,atol=.001)
        np.testing.assert_allclose(t.JC_state,t.cost,rtol=0,atol=.01)
    a=s[(s.study=='main')&(s.scenario=='jump')&(s.algo=='SPC')&(s.target.isin([50,66,70,90]))].copy()
    a['index']=np.where(a.regime=='hard',np.inf,a.weight)
    a=a.sort_values(['target','index'])
    display=['target','regime','weight','JH_state','JB_state','JC_state','JC_in_table','excluded_penalty_in_cost_units','JC_if_penalty_added']
    print(a[a.target.isin([70,90])][display].round(4).to_string(index=False))
    zh=a[display].copy()
    zh['target']/=100
    zh['weight']=zh.weight.where(zh.regime!='hard')
    zh['regime']=zh.regime.map({'free':'自由分配','soft':'柔性考核','hard':'刚性配额'})
    zh.columns=['LEs最低份额','制度','λ','直接按库存重算的持有成本','直接按积压重算的积压成本','两项相加','图表所用运营成本','另列的惩罚等值（未计入）','若误加惩罚的数值']
    zh.to_csv(root/'运营成本核对.csv',index=False,float_format='%.6f',encoding='utf-8-sig')
    seedframe.to_csv(root/'cost_audit_by_seed.csv',index=False,float_format='%.12g',encoding='utf-8-sig')
    s.drop(columns=['seed','model']).to_csv(root/'cost_audit.csv',index=False,float_format='%.12g',encoding='utf-8-sig')
    checkdata=dict(evaluated_periods=sum(counted),per_seed_rows=len(seedframe),summary_rows=len(s),
                   max_abs_state_cost_error=max(maxima),soft_policy_rows=int((seedframe.regime=='soft').sum()),
                   penalty_in_reported_cost=False,discount=.99,training_cost_scale=10000)
    (root/'cost_audit_check.json').write_text(json.dumps(checkdata,indent=2)+'\n','utf-8')
    print(checkdata)

if __name__=='__main__':
    check(ROOT/'results')
