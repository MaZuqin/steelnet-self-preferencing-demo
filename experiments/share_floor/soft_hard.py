"""Compare positive soft weights with the Hard policy at the very same q.
The main map reports differences from Free. This optional table and map
change only the denominator, keeping the sample and all weights fixed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib import patheffects as pe
from annotated import get,rate,signed,INK,NOTE,FLOORS,NAMES
ROOT=Path(__file__).resolve().parent

def comparison(root):
    frames=[]
    for name in ('main','warm','dense','equal'):
        df=pd.read_csv(root/name/'summary.csv')
        z=df[(df.algo=='SPC')&(df.regime=='soft')].copy()
        z.insert(0,'study',name)
        z['cost_change_vs_hard_pct']=100*(z.cost/z.hard_cost-1)
        z['change_ci_low']=z.diff_hard-z.diff_hard_ci95
        z['change_ci_high']=z.diff_hard+z.diff_hard_ci95
        z['seeds_lower_cost']=(z.seeds*z.soft_cost_win).round().astype(int)
        z['lower_cost']=z.diff_hard<0
        z['le_floor']=z.target/100
        z['in_panel_c']=(z.target.isin(FLOORS))&(name=='main')
        z['missed_pp']=100-z.compliance
        z['cost_ratio_check']=100*(z.excess_pct-100*(z.hard_cost/z.free_cost-1))/(100+100*(z.hard_cost/z.free_cost-1))
        np.testing.assert_allclose(z.cost_ratio_check,z.cost_change_vs_hard_pct,atol=2e-6)
        frames.append(z)
    d=pd.concat(frames,ignore_index=True)
    use=['study','rule','scenario','le_floor','delta','weight','cost','hard_cost','diff_hard',
         'cost_change_vs_hard_pct','compliance','missed_pp','realised_gap_pp','seeds_lower_cost',
         'seeds','change_ci_low','change_ci_high','lower_cost','in_panel_c','hold_diff_hard','back_diff_hard']
    out=d[use].copy()
    out.to_csv(root/'soft_vs_hard.csv',index=False,encoding='utf-8-sig',float_format='%.9g')
    names=['实验','份额规则','测试情景','LEs目标份额','δ','柔性惩罚权重','柔性运营成本','刚性运营成本',
           '成本差（柔性减刚性）','相对同目标刚性成本变化（%）','柔性达标率（%）','相对刚性少达标（百分点）',
           '取整后平均偏差（百分点）','柔性成本更低的种子数','全部种子数','配对差95%下限','配对差95%上限',
           '柔性均值更低','图c展示','持有成本差','积压成本差']
    table=out.copy()
    table['study']=table['study'].map({'main':'主实验','warm':'改变初值','dense':'加密权重','equal':'固定比例'})
    table['scenario']=table['scenario'].map({'jump':'随机跳跃','poisson':'平稳泊松','steel':'钢铁订单'})
    table['rule']=table['rule'].map({'minimum':'最低份额','equal':'整数比例匹配'})
    table.columns=names
    table.to_csv(root/'刚柔逐项对照.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
    table[out.lower_cost].to_csv(root/'柔性均值较低的组合.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
    return d

def plot(d,sc,root):
    f=d[(d.scenario==sc)&d.study.isin(['main','warm'])]
    targets=[50,60,66,70,80,90,100]
    weights=[1,5,20,100]
    fig=plt.figure(figsize=(12.5,5.40))
    fmt=LinearSegmentedColormap.from_list('two_costs',['#0A6B64','#A6DACD','#FAFAF2','#F9BE82','#B23B24'])
    # Use a common symmetric color scale up to +/-4% and print uncapped values.
    norm=TwoSlopeNorm(vmin=-4,vcenter=0,vmax=4)
    fig.text(.07,.911,'Operating cost of Soft relative to Hard',fontsize=17,weight='bold',color=INK)
    fig.text(.07,.84,NAMES[sc]+'   /   LT-1   /   Negative values mean Soft costs less. Parentheses give compliance (%).',
             fontsize=10.4,color=NOTE)
    for num,(label,title) in enumerate([('main','a    Main initialization'),('warm','b    Alternative initialization')]):
        a=fig.add_axes([.071+.492*num,.233,.418,.475])
        samples=f[f.study==label]
        a.set_title(title,loc='left',pad=11,color=INK,weight='bold',fontsize=12)
        a.set(xlim=(-.5,6.5),ylim=(3.5,-.5))
        a.set_xticks(range(len(targets)),[f'{i/100:.2f}' for i in targets],fontsize=10)
        a.set_yticks(range(len(weights)),[str(w) for w in weights],fontsize=10)
        a.set_xlabel(r'LE share floor $q=0.50+\delta$',labelpad=5)
        if not num:a.set_ylabel(r'Penalty weight $\lambda_{\rm SP}$',fontsize=10)
        a.tick_params(length=0,pad=5)
        for sp in a.spines.values():sp.set_visible(False)
        for i,w in enumerate(weights):
            for j,q in enumerate(targets):
                t=samples[(samples.target==q)&(samples.weight==w)]
                if t.empty:
                    a.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor='#EDF1F6',edgecolor='white'))
                    a.text(j,i,'—',ha='center',va='center',color='#8192A5',fontsize=13)
                    continue
                z=t.iloc[0]
                v=z.cost_change_vs_hard_pct
                bg=fmt(norm(v))
                fg=INK if abs(v)<3.1 else 'white'
                a.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=bg,edgecolor='white',lw=1.0))
                a.text(j,i-.157,signed(v)+'%',ha='center',va='center',weight='bold',color=fg,fontsize=10)
                a.text(j,i+.181,'('+rate(z.compliance)+')',ha='center',va='center',color=fg,fontsize=9)
                if w==5 and q==70:
                    a.add_patch(Rectangle((j-.475,i-.475),.95,.95,facecolor='none',edgecolor=INK,lw=1.65))
    fig.text(.071,.063,'Outlined cells use the same 0.70 floor and a penalty weight of 5.  Each batch uses its own hard reference.  Gray cells were not tested.',
             fontsize=9.3,color=NOTE)
    fig.text(.071,.024,'Means across five training seeds.  Color intensity saturates at ±4%.  The printed numbers are not capped.',fontsize=9,color=NOTE)
    for suffix in ('.pdf','.png'):
        fig.savefig(root/('comparison_'+sc+suffix),dpi=270)
    plt.close(fig)

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
    z=comparison(root)
    for sc in NAMES:plot(z,sc,root)
    print(z.groupby(['study','scenario']).lower_cost.agg(['size','sum']).to_string())
