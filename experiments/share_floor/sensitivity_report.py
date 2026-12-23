"""Separate diagnostics. New penalty arms, changed starts and target matching never
replace the primary runs. Contrasts for each run use that run's own controls.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
from figures import INK,TEAL,GRID,NAMES,COLORS

KEYS=['lt','scenario','target','regime','weight']
TARGETS=[50,70,90]

def source(root,label):
    d=pd.read_csv(root/label/'per_seed.csv')
    d=d[(d.algo=='SPC')].copy()
    assert not d.duplicated(KEYS+['seed']).any()
    d['source']=label
    return d

def delta_compare(main,test,path,how):
    a=main.merge(test,on=KEYS+['seed'],suffixes=('_main','_test'),validate='one_to_one')
    assert len(a)==len(test)
    out=[]
    for key,v in a.groupby(KEYS):
        row=dict(zip(KEYS,key))
        row.update(comparison=how,seeds=len(v))
        for field in ['cost','compliance','le_volume_pct','meets_floor','realised_gap_pp']:
            x=v[field+'_test']-v[field+'_main']
            row.update({field+'_main':v[field+'_main'].mean(),field+'_test':v[field+'_test'].mean(),
                        'change_'+field:x.mean(),'max_abs_change_'+field:x.abs().max(),
                        'ci95_half_'+field:x.std()/np.sqrt(len(x))*t.ppf(.975,len(x)-1)})
        out.append(row)
    f=pd.DataFrame(out)
    f.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.10g')
    return f

def expanded(root,primary,dense):
    # Include the two control points from main only in the visual trajectory.
    # Additional soft comparisons retain the control costs in 'dense'.
    x=pd.concat([primary[primary.target.isin(TARGETS)],dense[dense.regime=='soft']],ignore_index=True)
    assert not x.duplicated(KEYS+['seed']).any()
    x['at']=x.weight.where(x.regime!='hard',np.inf)
    x=x.sort_values(['scenario','target','at','seed'])
    rows=[]
    for keys,g in x.groupby(KEYS+['source'],sort=False):
        row=dict(zip(KEYS+['source'],keys))
        for f in ('compliance','cost','hold','back','realised_gap_pp','le_volume_pct','diff_hard','hard_cost','free_cost'):
            row[f]=g[f].mean()
            row[f+'_sd']=g[f].std()
        row['seeds']=len(g)
        row['wins']=int((g.diff_hard<0).sum())
        row['min_compliance']=g.compliance.min()
        row['max_compliance']=g.compliance.max()
        row['diff_hard_ci95']=t.ppf(.975,len(g)-1)*row['diff_hard_sd']/np.sqrt(len(g))
        row['change_vs_own_hard_pct']=100*row['diff_hard']/row['hard_cost']
        row['at']=g['at'].iloc[0]
        rows.append(row)
    out=pd.DataFrame(rows)
    out.drop(columns='at').to_csv(root/'dense'/'extended_weights.csv',index=False,encoding='utf-8-sig')
    for sc in NAMES:
        dd=out[out.scenario==sc]
        fig,axs=plt.subplots(2,3,figsize=(16,7.3))
        fig.subplots_adjust(left=.061,right=.98,wspace=.22,top=.790,bottom=.16,hspace=.185)
        fig.text(.06,.932,'What changes between the original penalty weights?',fontsize=17,weight='bold')
        fig.text(.06,.87,f'{NAMES[sc]}    /    LT-1    /    {int(dd.seeds.iloc[0])} training seeds    /    Dots show individual runs. Lines connect means in penalty order.',
                 fontsize=10,color='#466174')
        for i,q in enumerate(TARGETS):
            g=dd[dd.target==q].sort_values('at').reset_index(drop=True)
            c,marker,hc,hm=COLORS[q]
            ticks=np.arange(len(g))
            s=g.source=='main'
            soft=g.regime!='hard'
            lab=[f'{w:g}' if r!='hard' else 'H' for w,r in zip(g.weight,g.regime)]
            sub=x[(x.target==q)&(x.scenario==sc)]
            for j,(col,div,ytitle) in enumerate([('cost',1e6,'Operating cost (million)'),('compliance',1,'Compliance (%)')]):
                a=axs[j,i]
                a.margins(y=.12)
                a.set_xlim(-.5,ticks.max()+.5)
                a.grid(axis='y',color=GRID,ls='--',lw=.75)
                if j==0:
                    a.set_title(fr'$q={q/100:.2f}$     ·     $\delta={(q-50)/100:.2f}$',loc='left',color=c,fontsize=12,pad=8)
                    a.yaxis.set_major_locator(MaxNLocator(5))
                    a.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
                else:
                    a.set_ylim(-6,106)
                    a.set_yticks([0,25,50,75,100])
                    a.set_xlabel(r'$\lambda_{\rm SP}$          H = Hard',fontsize=9.5)
                if not i: a.set_ylabel(ytitle,fontsize=10)
                a.set_xticks(ticks,lab if j else [])
                a.tick_params(axis='x',labelsize=8.7,length=3)
                for k,z in g.iterrows():
                    runs=sub[sub['at']==z['at']]
                    a.scatter([k]*len(runs),runs[col]/div,color='#92A1B4',alpha=.7,s=12,lw=.0,zorder=2)
                y=g[col]/div
                a.plot(ticks[soft],y[soft],color=c,lw=1.5,zorder=3)
                for mask,face in [(soft&s,c),(~s,'white')]:
                    a.scatter(ticks[mask],y[mask],marker=marker,facecolor=face,edgecolor=c,s=44,lw=1.25,zorder=4)
                a.scatter(ticks[~soft],y[~soft],marker=hm,color=hc,s=105,zorder=5)
        fig.text(.06,.045,'Filled markers show the primary grid. Open markers add 1.5, 2, 2.5, 3, 4 and 10. The horizontal scale is categorical. Free and Hard use the primary runs.',
                 fontsize=9.5,color='#466174')
        for ext in ['png','pdf']:
            fig.savefig(root/'dense'/f'weights_{sc}.{ext}',dpi=230)
        plt.close(fig)
    return out

def build(root):
    m=source(root,'main')
    w=source(root,'warm')
    d=source(root,'dense')
    e=source(root,'equal')
    assert set(m.seed)==set(w.seed)==set(d.seed)==set(e.seed)
    assert set(m.rule)==set(w.rule)==set(d.rule)=={'minimum'} and set(e.rule)=={'equal'}
    # No cross-rule ranking: exact compliance is not one-sided compliance.
    c=delta_compare(m,d[d.regime!='soft'],root/'dense'/'control_check.csv','duplicate controls')
    b=delta_compare(m,w,root/'warm'/'initialization_check.csv','alternate initialization minus primary')
    g=expanded(root,m,d)
    print('Largest repeated-control deviations',c[['max_abs_change_cost','max_abs_change_compliance']].max().to_dict())
    print(g[(g.scenario=='jump')&(g.target==90)][['regime','weight','cost','compliance','min_compliance','max_compliance','change_vs_own_hard_pct']].round(3).to_string(index=False))

if __name__=='__main__':build(Path(sys.argv[1]))
