"""One-row manuscript version. Every point is taken from the assessed policies."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter
from annotated import get,rate,series,signed,INK,NOTE,FLOORS,TEAL,NAVY,BLUE,ORANGE,COLORS,WEIGHTS,GATE

def draw(root,sc='jump'):
    data=pd.read_csv(root/'main'/'summary.csv')
    d=data[(data.scenario==sc)&(data.algo=='SPC')]
    free=get(d,50)
    h=pd.DataFrame([get(d,q,'hard') for q in FLOORS])
    x=np.arange(len(h))
    assert (h.compliance==100).all() and h.free_cost.nunique()==1
    assert np.allclose(d.cost,d.hold+d.back,rtol=0,atol=.001)
    mpl.rcParams.update({'font.size':8,'axes.labelsize':8.45,'axes.linewidth':.65,'xtick.labelsize':7.65,'ytick.labelsize':7.8,
                         'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2,'ytick.major.size':2,'pdf.fonttype':42,
                         'xtick.color':INK,'ytick.color':INK,'axes.labelcolor':INK,'axes.edgecolor':INK,'legend.frameon':False,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
    f=plt.figure(figsize=(9.72,3.80),facecolor='white')
    bottom,high=.193,.548
    a=f.add_axes([.055,bottom,.248,high])
    b=f.add_axes([.365,bottom,.240,high])
    c=f.add_axes([.665,bottom,.330,high])
    for xx,label in [(.012,'a   Hard-quota costs'),(.322,'b   Cost and compliance'),(.631,'c   Policy map')]:
        f.text(xx,.944,label,va='center',weight='bold',fontsize=10.75,color=INK)
    for ax in (a,b):
        ax.tick_params(pad=2)
        ax.grid(axis='y' if ax==a else 'both',ls=(0,(4,3)),lw=.5,color='#D6DFE5')
        ax.set_ylabel('Operating cost (million)',labelpad=1.4)
    orange='#F28B44'
    a.bar(x,h.hold/1e6,color=BLUE,width=.88,edgecolor='white',lw=.42)
    a.bar(x,h.back/1e6,bottom=h.hold/1e6,color=orange,width=.88,edgecolor='white',lw=.42)
    base=a.axhline(free.cost/1e6,color=TEAL,lw=1.25,ls=':',label=f'Free {free.cost/1e6:.4f}')
    m,=a.plot(x,h.cost/1e6,color=NAVY,lw=1.25,marker='o',ms=3.9,zorder=4,label='SPC-HAPPO')
    a.legend(handles=[m,Patch(color=BLUE,label='Holding'),base,Patch(color=orange,label='Backlog')],
             loc='center',bbox_to_anchor=(.5,1.164),ncol=2,fontsize=8.05,labelspacing=.37,
             handlelength=1.24,handletextpad=.36,columnspacing=.94,borderpad=0)
    a.set_xlim(-.56,6.56)
    a.set_ylim(0,max(h.cost)*1.23/1e6)
    a.set_yticks(np.arange(0,max(h.cost)*1.20/1e6,.15))
    a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    a.text(.5,.927,'Change vs. Free (%)',transform=a.transAxes,ha='center',va='center',fontsize=7.65,color=NOTE,
           bbox=dict(fc='white',ec='none',pad=.65))
    for k,r in enumerate(h.itertuples()):
        for value,height,col in [(r.hold,r.hold*.5,'white'),(r.back,r.hold+r.back*.43,INK)]:
            a.text(k,height/1e6,f'{value/1e6:.3f}',ha='center',va='center',color=col,fontsize=6.9)
        a.text(k,r.cost/1e6+.039,signed(r.excess_pct,2),ha='center',va='center',color=INK,fontsize=7.2,weight='bold')
    handles=[]
    b.set_xlim(-5,105)
    b.set_xticks(range(0,101,20))
    s=[series(d,q) for q in (90,50,70)]
    y=pd.concat(s).cost/1e6
    span=y.max()-y.min()
    b.set_ylim(y.min()-.22*span,y.max()+.17*span)
    b.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    for q,g in zip((90,50,70),s):
        col,mark,hc,hm=COLORS[q]
        handles.extend([Line2D([],[],lw=1,marker=mark,ms=3.7,color=col,label=f'Soft {q/100:.2f}'),
                        Line2D([],[],lw=0,marker=hm,ms=6 if hm=='*' else 4.3,color=hc,label=f'Hard {q/100:.2f}')])
        r=g.compliance.to_numpy()
        op=g.cost.to_numpy()/1e6
        assert r[-1]==100 and list(g.weight.iloc[:5])==WEIGHTS
        b.plot(r[:5],op[:5],color=col,lw=1.25)
        b.plot(r[4:],op[4:],color=hc,lw=.86,ls=':')
        b.scatter(r[:5],op[:5],s=28 if q==70 else 21,marker=mark,fc=col,ec='white',lw=.25,zorder=4 if q==70 else 5)
        b.scatter([100],op[5:],s=59 if q==90 else 30,marker=hm,fc=hc,ec='white',lw=.29,zorder=6)
    b.legend(handles=handles,loc='center',bbox_to_anchor=(.48,1.164),ncol=3,fontsize=7.7,
             labelspacing=.45,handlelength=1.06,handletextpad=.23,columnspacing=.65,borderpad=0)
    b.axvspan(GATE,100,facecolor='#DDF0EB',zorder=0)
    b.set_xlabel(r'Compliance $R_{\mathrm{SP}}$ (%)',labelpad=3.7)
    v=s[0]
    for j,(xx,yy) in enumerate([(10,-13),(9,19),(-10,12),(-14,-12),(-15,0)]):
        z=v.iloc[j]
        b.annotate((r'$\lambda_{\mathrm{SP}}=$' if j==0 else '')+f'{int(z.weight)}',xy=(z.compliance,z.cost/1e6),
                   xytext=(xx,yy),textcoords='offset points',color='#913906',fontsize=8.05,
                   ha='left' if xx>0 else 'right',va='center',zorder=8,
                   arrowprops=dict(arrowstyle='-',lw=.72,color='#788EA1',shrinkA=.6,shrinkB=2.2))
    z=v.iloc[3]
    b.text(.061,.936,r'$q=0.90,\ \lambda_{\mathrm{SP}}=20$'+'\n'+rate(z.compliance)+'% compliant\n'+signed(-z.savings_hard_pct)+'% vs. Hard',
           color='#174B78',va='top',ha='left',weight='bold',fontsize=8.12,transform=b.transAxes,
           bbox=dict(boxstyle='round,pad=.3',fc='#F1F7FA',ec='#BCDCEC',lw=.65))
    b.annotate('',xy=(z.compliance,z.cost/1e6),xytext=(.478,.737),textcoords='axes fraction',
               arrowprops=dict(arrowstyle='->',shrinkB=3.25,color='#174B78',lw=.8))
    tab=[series(d,q).iloc[::-1].reset_index(drop=True) for q in FLOORS]
    costs=np.stack([t.excess_pct for t in tab],axis=1)
    rates=np.stack([t.compliance for t in tab],axis=1)
    low=min(-5,5*np.floor(costs.min()/5));high=max(5,5*np.ceil(costs.max()/5))
    colors=LinearSegmentedColormap.from_list('free',[(0,'#25576A'),(.33,'#A8DED5'),(.5,'#FFFDE8'),(.65,'#FFD081'),(.83,'#F67C2C'),(1,'#9A122D')])
    norm=TwoSlopeNorm(vmin=low,vcenter=0,vmax=high)
    heat=c.pcolormesh(np.arange(8)-.5,np.arange(7)-.5,costs,cmap=colors,norm=norm,edgecolors='white',lw=.63)
    c.set(xlim=(-.5,6.5),ylim=(5.5,-.5))
    for i in range(6):
        for j in range(7):
            cc=INK if .14<norm(costs[i,j])<.90 else 'white'
            c.text(j,i-.185,signed(costs[i,j]),color=cc,ha='center',va='center',fontsize=7.58,weight='bold')
            c.text(j,i+.185,'('+rate(rates[i,j])+')',color=cc,ha='center',va='center',fontsize=7.43)
    c.set_yticks(range(6),['Hard','100','20','5','1','Free (0)'],fontsize=7.8)
    c.tick_params(length=0,pad=2.7)
    c.get_yticklabels()[-1].set_weight('bold')
    c.text(-.013,1.025,r'$\lambda_{\mathrm{SP}}$',transform=c.transAxes,fontsize=8.4,color=NOTE,ha='right',va='bottom')
    for edge in (1.5,2.5):c.axvline(edge,color=TEAL,ls=(0,(1,2)),lw=.68)
    c.axhline(4.5,color=NOTE,lw=.64)
    eligible={(i,j) for i in (1,2,3,4) for j in range(7) if rates[i,j]>=GATE}
    for i,j in sorted(eligible):
        for di,dj in [(0,-1),(0,1),(-1,0),(1,0)]:
            if (i+di,j+dj) in eligible:continue
            xx=[j+dj*.49+di*t for t in (-.49,.49)]
            yy=[i+di*.49+dj*t for t in (-.49,.49)]
            c.plot(xx,yy,ls=(0,(3.2,1.6)),lw=1.0,color=TEAL,zorder=4,clip_on=False)
    for ax in [a,c]:
        ax.set_xticks(x,[f'{q/100:.2f}' for q in FLOORS],fontsize=7.8)
        ax.get_xticklabels()[2].set_color(TEAL)
        ax.get_xticklabels()[2].set_weight('bold')
        for k,q in enumerate(FLOORS):
            ax.text(k,-.148,f'{(q-50)/100:.2f}',transform=ax.get_xaxis_transform(),fontsize=7.55,
                    color=TEAL if q==66 else NOTE,weight='bold' if q==66 else 'normal',ha='center',va='center')
        for yy,t in [(-.057,r'$q$'),(-.148,r'$\delta$')]:
            ax.text(-.017,yy,t,transform=ax.transAxes,fontsize=8.8,ha='right',va='center')
    cb=f.colorbar(heat,cax=f.add_axes([.821,.846,.167,.025]),orientation='horizontal',ticks=[low,0,high/2,high])
    cb.ax.tick_params(labelsize=7.45,length=1.6,pad=1.35)
    cb.outline.set_visible(False)
    if hasattr(cb,'solids'):cb.solids.set_rasterized(False)
    f.text(.666,.855,'Cost vs. Free (%)',fontsize=8.45,va='center',weight='bold',color=INK)
    f.text(.666,.792,'(Compliance, %)',fontsize=8.08,va='center',color=NOTE)
    f.add_artist(Rectangle((.803,.928),.023,.033,lw=1.0,ls=(0,(3.2,1.6)),ec=TEAL,fc='none',transform=f.transFigure))
    f.text(.833,.944,r'Soft, $R_{\mathrm{SP}}\geq 95\%$',fontsize=8.6,weight='bold',va='center',color=TEAL)
    f.text(.179,.041,r'LE share floor $q=0.50+\delta$',fontsize=8.39,ha='center',color=INK)
    f.text(.485,.041,r'$\lambda_{\mathrm{SP}}=0,\ 1,\ 5,\ 20,\ 100$   •   Hard at 100%',fontsize=7.85,ha='center',color=NOTE)
    f.text(.830,.041,r'Free uses one policy per seed.  $q=0.66$ is an extra floor.',fontsize=7.49,ha='center',color=NOTE)
    for ext in ['png','pdf','svg']:
        f.savefig(root/'main'/f'figure11_{sc}.{ext}',dpi=480 if ext=='png' else 160)
    plt.close(f)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parent/'results')
    args=parser.parse_args()
    draw(args.root)
