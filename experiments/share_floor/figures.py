"""Publication figures drawn from audited metrics only. No old screenshot numbers."""
from pathlib import Path
import shutil
import argparse
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import pandas as pd

INK='#17263B'
NAVY='#133556'
TEAL='#167b73'
BLUE='#387FB2'
ORANGE='#DF772C'
HARD='#982838'
COLORS={50:('#226BB1','^','#133556','D'),70:(TEAL,'s','#073F40','P'),90:(ORANGE,'o','#BB2C38','*')}
GRID='#DDE4EB'
NAMES={'jump':'Stochastic jumps','steel':'Steel orders','poisson':'Stationary Poisson'}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':INK,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':INK,'text.color':INK,
    'axes.titlecolor':INK,'axes.titleweight':'bold','xtick.color':INK,'ytick.color':INK,
    'xtick.labelsize':9,'ytick.labelsize':9,'patch.linewidth':.6,'pdf.fonttype':42,
    'axes.axisbelow':True,'axes.linewidth':.8,'legend.frameon':False,'lines.linewidth':2.0,
    'savefig.facecolor':'white','axes.unicode_minus':True})

def save(fig,dest):
    for suffix in ['png','pdf']:
        fig.savefig(dest.with_suffix('.'+suffix),dpi=300 if suffix=='png' else 180)
    plt.close(fig)

def sub(fig,x,y,w,h):
    return fig.add_axes([x,y,w,h])

def grid(ax,both=False):
    ax.grid(axis='both' if both else 'y',color=GRID,linestyle='--',linewidth=.75)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(width=.8,length=3)

def panel_a(ax,d):
    a=d[(d.algo=='SPC')&(d.regime=='hard')].sort_values('target')
    if len(a)>8:
        a=a[a.target.isin([50,60,66,70,80,90,100])]
    x=np.arange(len(a))
    free=a.free_cost.iloc[0]/1e6
    ax.bar(x,a.hold/1e6,width=.70,color=BLUE,edgecolor='white',label='Holding')
    ax.bar(x,a.back/1e6,bottom=a.hold/1e6,width=.70,color=ORANGE,edgecolor='white',label='Backlog')
    ax.plot(x,a.cost/1e6,color=NAVY,marker='o',ms=5,label='SPC-HAPPO',zorder=4)
    for j,z in enumerate(a.itertuples()):
        ax.text(j,(z.hold+.55*z.back)/1e6,f'{z.excess_pct:+.2f}%',ha='center',
                color=INK,va='center',weight='bold',fontsize=8.25)
    ax.axhline(free,color=TEAL,lw=1.6,ls=':',zorder=3,label=f'Free: {free:.3f} M')
    ax.set_xticks(x,[f'{q/100:.2f}' if q<100 else "1.00" for q in a.target])
    ax.set_xlim(-.57,len(x)-.43)
    ax.set_ylim(0,ax.get_ylim()[1]*1.06)
    ax.set_xlabel('LE share floor' if a.rule.iloc[0]=='minimum' else 'Fixed LE target')
    ax.set_ylabel('Operating cost (million)')
    grid(ax)
    ax.legend(ncols=2,fontsize=8.1,bbox_to_anchor=(-.02,1.01),loc='lower left',
              columnspacing=.95,handletextpad=.5,borderpad=.2,labelspacing=.43)

def draw_trade(ax,g,q,connect=True,errors=False):
    color,marker,hcol,hmark=COLORS[q]
    soft=g[g.regime!='hard'].sort_values('weight')
    hard=g[g.regime=='hard'].iloc[0]
    xs=soft.compliance.to_numpy()
    ys=soft.cost.to_numpy()/1e6
    if errors:
        for _,row in g.iterrows():
            if np.isfinite(row.cost_sd):
                ax.errorbar(row.compliance,row.cost/1e6,yerr=row.cost_sd/1e6,color=color,
                            fmt='none',capsize=2,alpha=.5,lw=.9,zorder=2)
    if connect:
        ax.plot(xs,ys,color=color,lw=1.65,zorder=3,alpha=.9)
        ax.plot([xs[-1],100],[ys[-1],hard.cost/1e6],color=hcol,lw=1.05,zorder=2,ls=':')
    ax.scatter(xs,ys,s=40,marker=marker,color=color,edgecolors='white',linewidths=.55,zorder=4)
    assert hard.compliance==100
    ax.scatter([100],[hard.cost/1e6],s=132 if q==90 else 77,marker=hmark,color=hcol,
               edgecolor='white',lw=.7,zorder=5)
    return [Line2D([],[],color=color,marker=marker,lw=1.5,ms=5,label=f'Soft  {q}%'),
        Line2D([],[],color=hcol,ls='none',marker=hmark,ms=9 if q==90 else 6,label=f'Hard  {q}%')]

def panel_b(ax,d):
    ax.set_xlim(-5,105)
    ax.set_xticks(np.arange(0,101,20))
    ax.margins(y=.13)
    grid(ax,True)
    legend=[]
    for q in (90,50,70):
        g=d[(d.algo=='SPC')&(d.target==q)]
        legend+=draw_trade(ax,g,q)
    ax.set_xlabel('Compliance after rounding (%)')
    ax.set_ylabel('Operating cost (million)')
    ax.legend(handles=legend,ncols=3,fontsize=8.1,bbox_to_anchor=(-.025,1.206),
              loc='upper left',borderpad=.25,handlelength=1.55,handletextpad=.45,columnspacing=1.)
    ax.text(0,1.022,r'Connected in order of $\lambda_{\mathrm{SP}}=0,1,5,20,100$',transform=ax.transAxes,
            fontsize=8.4,color='#445A72')

def panel_c(fig,ax,d,standalone=False):
    # 0.10 base increments; 0.66 is one extra tested threshold, not a free label.
    f=d[(d.algo=='SPC')&d.target.isin([50,60,66,70,80,90,100])].copy()
    f['row']=np.where(f.regime=='hard',-1,f.weight)
    order=[-1,100,20,5,1,0]
    matrix=lambda name:f.pivot(index='row',columns='target',values=name).loc[order]
    ex=matrix('excess_pct')
    comp=matrix('compliance')
    n=ex.shape[1]
    norm=TwoSlopeNorm(vmin=min(-2,np.floor(ex.min().min())),vcenter=0,
                      vmax=max(2,np.ceil(ex.max().max())))
    # Keep neutral near white even when the positive and negative ranges differ.
    cmap=LinearSegmentedColormap.from_list('cost',[(0,'#14675F'),(.32,'#B6E3D6'),(.5,'#FAF9EC'),
                                                (.68,'#FACA7E'),(.88,'#D95D2E'),(1,'#8C1D38')])
    heat=ax.pcolormesh(np.arange(n+1)-.5,np.arange(7)-.5,ex.to_numpy(),
                       shading='flat',cmap=cmap,norm=norm,edgecolors='white',linewidth=.6)
    ax.invert_yaxis()
    ax.set_xticks(range(n),[f'{i/100:.2f}' for i in ex.columns],fontsize=11 if standalone else 9.5)
    ax.set_yticks(range(6),['Hard','100','20','5','1','Free (0)'],fontsize=10 if standalone else 9)
    ax.get_yticklabels()[-1].set_weight('bold')
    if 66 in ex.columns:
        idx=list(ex.columns).index(66)
        ax.get_xticklabels()[idx].set_weight('bold')
        for edge in [idx-.5,idx+.5]:
            ax.axvline(edge,ls=(0,(2,3)),color='#546477',lw=.9)
    ax.axhline(4.5,color='#546477',lw=1)
    ax.set_ylabel(r'Penalty weight $\lambda_{\mathrm{SP}}$')
    ax.set_xlabel(r'Target LE share $q = 0.50+\delta$' if f.rule.iloc[0]=='minimum' else 'Target LE share')
    for i in range(6):
        for j in range(n):
            val=ex.iloc[i,j]
            r=comp.iloc[i,j]
            light=np.dot(cmap(norm(val))[:3],[.2126,.7152,.0722])
            color=INK if light>.55 else 'white'
            es=f'{val:+.2f}' if abs(val)>=.005 else '0.00'
            rs=('100' if r==100 else '0' if r==0 else '<0.1' if r<.1 else '>99.9' if r>99.9 else f'{r:.1f}')
            ax.text(j,i-.145,es,ha='center',va='center',
                    fontsize=13 if standalone else 9.2,color=color,weight='bold')
            ax.text(j,i+.165,'('+rs+')',ha='center',va='center',
                    fontsize=11 if standalone else 8.5,color=color)
    ax.tick_params(length=0,pad=5)
    x,y,w,h=ax.get_position().bounds
    cb=fig.colorbar(heat,cax=sub(fig,x+w*.59,y+h+.062,w*.41,.024),
                    orientation='horizontal',ticks=[norm.vmin,0,norm.vmax])
    cb.ax.tick_params(labelsize=8,length=2,pad=2)
    cb.outline.set_visible(False)
    ax.text(0,1.133,'Cost vs. free (%)',weight='bold',transform=ax.transAxes,va='center')
    ax.text(0,1.049,'(Compliance, %)',color='#445A72',transform=ax.transAxes,va='center',fontsize=9)

def combined(d,sc,out,rule):
    fig=plt.figure(figsize=(17.1,5.75))
    axes=[sub(fig,x,.214,w,.552) for x,w in [(.043,.24),(.345,.239),(.648,.338)]]
    titles=['Hard-quota costs','Cost and compliance','Policy outcomes']
    if rule=='equal': titles=['Fixed-share costs','Cost and target matching','Target-matching outcomes']
    for idx,(a,title) in enumerate(zip(axes,titles)):
        fig.text(a.get_position().x0,.952,chr(97+idx)+'   '+title,weight='bold',fontsize=13,va='center')
    panel_a(axes[0],d)
    panel_b(axes[1],d)
    panel_c(fig,axes[2],d)
    typ='Sensitivity study · alternative initialization' if rule=='minimum' else 'Sensitivity study · fixed shares'
    note=('Targets set LE share floors.' if rule=='minimum' else
          'Compliance requires the nearest integer split.')
    fig.text(.043,.062,f'{typ}    /    {NAMES[sc]}    /    {d["lt"].iloc[0]}    /    {int(d.seeds.iloc[0])} training seeds, 20 paths × 366 periods',
             fontsize=9.2,weight='bold')
    fig.text(.043,.026,'Operating cost excludes penalties.  '+note+
             '  Percentages in bars use Free as the reference.  Dotted links compare the last soft point with Hard.',fontsize=8.4,color='#445A72')
    save(fig,out/('panels_'+sc))

def facets(d,sc,out,rule):
    fig=plt.figure(figsize=(15.2,6.3))
    fig.text(.055,.936,'Operating cost and compliance by LE share floor' if rule=='minimum'
             else 'Operating cost and integer target matching',fontsize=17,weight='bold')
    fig.text(.055,.88,f'{NAMES[sc]}   /   {d["lt"].iloc[0]}   /   '+('Minimum share' if rule=='minimum' else 'Integer target matching')+
             f'   /   {int(d.seeds.iloc[0])} training seeds   /   Solid lines follow the penalty weights. Larger symbols denote hard constraints.',
             fontsize=10,color='#465E73')
    for i,q in enumerate([50,70,90]):
        x=.055+.323*i
        a=sub(fig,x,.412,.286,.358)
        g=d[(d.algo=='SPC')&(d.target==q)].reset_index(drop=True)
        grid(a,True)
        a.set_xlim(-5,105)
        a.set_xticks(np.arange(0,101,20))
        err=g.cost_sd.fillna(0)
        low=(g.cost-err).min()/1e6
        high=(g.cost+err).max()/1e6
        pad=max(.0009,(high-low)*.12)
        a.set_ylim(low-pad,high+pad)
        a.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        color=COLORS[q][0]
        a.set_title((f'LE share floor {q}%     '+fr'$\delta = {(q-50)/100:.2f}$' if rule=='minimum'
                    else f'Fixed LE share {q}%'),loc='left',color=color,pad=7,fontsize=11)
        draw_trade(a,g,q,errors=True)
        a.set_xlabel('Compliance (%)',fontsize=9)
        if not i:a.set_ylabel('Operating cost (million)')
        col=['Free (0)','1','5','20','100','Hard']
        tab=sub(fig,x,.113,.286,.19)
        tab.set(xlim=(-.2,7.25),ylim=(-.5,3.5))
        tab.axis('off')
        tab.axhspan(2.5,3.5,color='#EDF3F8')
        labels=[r'$\lambda_{\mathrm{SP}}$','Rate, %','Cost, M','Gap, pp']
        for k,l in enumerate(labels):
            tab.text(-.08,3-k,l,fontsize=8.6,weight='bold',ha='left',va='center')
        for j,z in g.iterrows():
            rate=('100' if z.compliance==100 else '0' if z.compliance==0 else
                  '<0.01' if z.compliance<.01 else '>99.99' if z.compliance>99.99 else f'{z.compliance:.2f}')
            for r,v in enumerate([col[j],rate,f'{z.cost/1e6:.4f}',f'{z.realised_gap_pp:.2f}']):
                tab.text(1.66+j,3-r,v,color=color if j!=5 else INK,fontsize=8.5,
                         ha='center',va='center',weight='bold' if r==0 else 'normal')
    fig.text(.055,.042,'Each plot has its own cost scale. Whiskers show ±1 SD across seeds. Gap is the mean '+('shortfall' if rule=='minimum' else 'absolute deviation')+' in percentage points over positive orders.',
             fontsize=8.5,color='#465E73')
    save(fig,out/('tradeoff_'+sc))

def build(out):
    data=pd.read_csv(out/'summary.csv')
    assert data.rule.nunique()==data['lt'].nunique()==1
    annotated_main=(data.rule.iloc[0]=='minimum' and {50,60,66,70,80,90,100}<=set(data.target))
    for sc,d in data.groupby('scenario'):
        if not annotated_main:combined(d,sc,out,d.rule.iloc[0])
        facets(d,sc,out,d.rule.iloc[0])
        if annotated_main:continue
        fig=plt.figure(figsize=(9.4,6.8))
        study='Alternative initialization' if d.rule.iloc[0]=='minimum' else 'Integer target matching'
        fig.text(.112,.945,NAMES[sc]+'   /   '+study,fontsize=16,weight='bold')
        free=d[(d.regime=='free')&(d.algo=='SPC')].iloc[0]
        fig.text(.112,.903,f'Free policy: {free.cost/1e6:.4f} million in operating cost, {free.le_volume_pct:.2f}% of order volume allocated to LEs.',fontsize=10)
        panel_c(fig,sub(fig,.115,.164,.854,.602),d,True)
        fig.text(.112,.048,'Free (0) uses the same unconstrained policy at all thresholds.  0.66 is an additional target.',color='#445A72',fontsize=9.5)
        save(fig,out/('policy_map_'+sc))
    if annotated_main:
        import annotated
        annotated.build(out,scenarios=data.scenario.unique())
        for sc in data.scenario.unique():
            for ext in ('png','pdf','svg'):
                shutil.copyfile(out/f'panel_c_{sc}.{ext}',out/f'policy_map_{sc}.{ext}')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    build(ap.parse_args().out)
