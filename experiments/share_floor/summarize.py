"""Aggregate independent training seeds, never treat periods as independent fits."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import t as student
ROOT=Path(__file__).resolve().parent
COLS=['rule','lt','scenario','algo','regime','target','delta','weight']
BY=['rule','lt','scenario','algo','target','seed']
LABELS={'jump':'随机跳跃','poisson':'平稳泊松','steel':'钢铁订单'}

def load(paths):
    data=[]
    for folder in paths:
        p=Path(folder)
        if not (p/'audit.json').is_file():
            raise RuntimeError(f'Missing audit: {p}')
        audit=json.loads((p/'audit.json').read_text('utf8'))
        for key,value in audit.items():
            assert hashlib.sha256((p/(key+'.npz')).read_bytes()).hexdigest()==value['sha256']
        df=pd.read_csv(p/'metrics.csv')
        assert np.allclose(df.hold+df.back,df.cost)
        assert np.allclose(df.hits/df.positive*100,df.compliance)
        for _,g in df[df.regime=='free'].groupby(['scenario','algo']):
            assert g.cost.nunique()==1
            if g.rule.iloc[0]=='minimum':
                assert g.sort_values('target').compliance.is_monotonic_decreasing
        assert (df.loc[df.regime=='hard','compliance']==100).all()
        data.append(df)
    d=pd.concat(data,ignore_index=True)
    assert not d.duplicated(COLS+['seed']).any()
    for name in ['free','hard']:
        ref=d[d.regime==name][BY+['cost','compliance','discounted_gap2','jump_sme_qty','hold','back']]
        ref=ref.rename(columns={col:f'{name}_{col}' for col in ref.columns if col not in BY})
        d=d.merge(ref,on=BY,validate='many_to_one',how='left')
    assert d[['hard_cost','free_cost']].notna().all().all()
    d['diff_free']=d.cost-d.free_cost
    d['diff_hard']=d.cost-d.hard_cost
    d['hold_diff_hard']=d.hold-d.hard_hold
    d['back_diff_hard']=d.back-d.hard_back
    d['jump_sme_diff_hard']=d.jump_sme_qty-d.hard_jump_sme_qty
    d['pp_lost_vs_hard']=d.hard_compliance-d.compliance
    d['hard_extra_positive']=(d.hard_cost>d.free_cost).astype(float)
    d['soft_cost_win']=(d.cost<d.hard_cost).astype(float)
    # Optimization diagnostics only, comparing empirical strategies, not true optima.
    d['objective_vs_free']=d.diff_free/10000+d.weight*(d.discounted_gap2-d.free_discounted_gap2)
    d['objective_vs_hard']=d.diff_hard/10000+d.weight*(d.discounted_gap2-d.hard_discounted_gap2)
    return d

def aggregate(d):
    g=d.groupby(COLS,sort=True)
    m=g.mean(numeric_only=True).drop(columns=['model','seed'])
    m['seeds']=g.size()
    assert m.seeds.nunique()==1
    sd=g[['cost','hold','back','compliance','le_volume_pct','diff_free','diff_hard','realised_gap_pp',
          'hold_diff_hard','back_diff_hard','jump_sme_diff_hard']].std()
    mult=student.ppf(.975,m.seeds-1)/np.sqrt(m.seeds)
    m=m.join(sd.add_suffix('_sd')).join(sd.mul(mult,axis=0).add_suffix('_ci95'))
    m['excess_pct']=100*m.diff_free/m.free_cost
    m['savings_hard_pct']=-100*m.diff_hard/m.hard_cost
    # Only meaningful when the estimated hard gap is positive in all fits.
    m['excess_savings_pct']=(-100*m.diff_hard/(m.hard_cost-m.free_cost)).where(m.hard_extra_positive==1)
    m=m.reset_index()
    m['order']=np.where(m.regime=='hard',np.inf,m.weight)
    m=m.sort_values(['scenario','algo','target','order']).drop(columns='order').reset_index(drop=True)
    for _,f in m.groupby(['rule','lt','scenario','algo','target']):
        c=f.cost.to_numpy()
        r=f.compliance.to_numpy()
        # Only the empirical set for the same q, not a continuous Pareto frontier.
        dominated=((c[:,None]<=c[None,:])&(r[:,None]>=r[None,:])&
                   ((c[:,None]<c[None,:])|(r[:,None]>r[None,:]))).any(axis=0)
        m.loc[f.index,'nondominated']=(~dominated).astype(int)
    return m

def report(d,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    m=aggregate(d)
    d.to_csv(out/'per_seed.csv',encoding='utf-8-sig',index=False,float_format='%.10g')
    m.to_csv(out/'summary.csv',encoding='utf-8-sig',index=False,float_format='%.10g')
    s=m[m.algo=='SPC'].copy()
    s['制度']=s.regime.map({'soft':'柔性','hard':'刚性','free':'自由分配'})
    s['需求']=s.scenario.map(LABELS)
    s['λ_SP']=s.weight.map(lambda v:f'{v:g}').where(s.regime!='hard')
    columns={'需求':'需求','target':'LEs目标份额(%)','delta':'δ 相对0.50','制度':'制度','λ_SP':'λ_SP',
             'seeds':'训练种子数','cost':'运营总成本','hold':'持有成本','back':'积压成本',
             'cost_sd':'总成本跨种子标准差','compliance':'达标率(%)','compliance_sd':'达标率标准差(百分点)',
             'le_volume_pct':'LEs实际订单量占比(%)','le_mean_pct':'逐期LEs份额均值(%)',
             'pre_gap_pp':'取整前平均偏差(百分点)','realised_gap_pp':'取整后平均偏差(百分点)',
             'excess_pct':'相对自由分配成本变化(%)','savings_hard_pct':'相对刚性总成本节约(%)',
             'diff_hard':'成本差(本组减刚性)','diff_hard_ci95':'配对差95%区间半宽',
             'soft_cost_win':'成本低于刚性的种子比例','excess_savings_pct':'相对刚性额外成本节约(% 仅全种子分母为正)',
             'nondominated':'同目标样本非支配点','jump_hit_pct':'需求上跳期达标率(%)',
             'normal_hit_pct':'未跳跃期达标率(%)','jump_sme_qty':'需求上跳期SMEs平均承接量',
             'jump_LE_back':'需求上跳期LEs平均积压量','train_objective':'同口径含惩罚目标(测试)',
             'discounted_gap2':'折扣平方偏差和','positive':'正采购期数(均值)','hits':'达标期数(均值)',
             'unit_period_backlog':'每条路径累计积压量','match_2pp':'目标±2个百分点命中率(%)',
             'match_5pp':'目标±5个百分点命中率(%)','exact_match':'目标整数订单匹配率(%)',
             'meets_floor':'满足最低份额(%)'}
    s[list(columns)].rename(columns=columns).to_csv(out/'逐档结果.csv',encoding='utf-8-sig',
                                                 index=False,float_format='%.6f')
    c=s[(s.target.isin([50,70,90]))]
    c.to_csv(out/'panel_b.csv',index=False,encoding='utf-8-sig',float_format='%.10g')
    plotted=[50,60,66,70,80,90,100]
    a=s[(s.target.isin(plotted)) & s.regime.isin(['hard','free'])].copy()
    a.to_csv(out/'panel_a.csv',index=False,encoding='utf-8-sig',float_format='%.10g')
    cc=s[s.target.isin(plotted)].copy()
    cc['row']=cc['λ_SP'].where(cc.regime!='free','Free (0)').fillna('Hard')
    cc['display_order']=np.where(cc.regime=='hard',-1000,-cc.weight)
    cc.sort_values(['scenario','display_order','target']).drop(columns=['display_order']).to_csv(
        out/'panel_c.csv',index=False,encoding='utf-8-sig',float_format='%.10g')
    # Equality matching and threshold direction cannot be pooled in one frontier.
    benchmarks=[]
    for (sc,q),v in s.groupby(['scenario','target']):
        for limit in [80,85,90,95,99,100]:
            z=v[v.compliance>=limit].sort_values('cost').iloc[0]
            benchmarks.append(dict(scenario=sc,target=q,min_rate=limit,regime=z.regime,
                           weight=z.weight if z.regime!='hard' else None,cost=z.cost,
                           rate=z.compliance,savings_pct=z.savings_hard_pct))
    pd.DataFrame(benchmarks).to_csv(out/'descriptive_choices.csv',index=False,encoding='utf-8-sig')
    cols=['target','regime','weight','cost','compliance','le_volume_pct','savings_hard_pct','diff_hard_ci95']
    print(c[c.scenario=='jump'][cols].round(2).to_string(index=False))
    return m

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dirs',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    report(load(a.dirs),a.out)
