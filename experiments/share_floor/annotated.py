"""Minimum-share experiment, annotated from audited results only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
import matplotlib.patheffects as effects
from figures import INK, NAVY, TEAL, COLORS, NAMES
mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'spc_figure','pdf.fonttype':42,
                     'mathtext.fontset':'dejavusans','font.family':'DejaVu Sans'})
FLOORS=[50,60,66,70,80,90,100]
WEIGHTS=[0,1,5,20,100]
SCENARIOS=['jump','steel','poisson']
GRAY='#708198'
NOTE='#455972'
ORANGE='#F58334'
BLUE='#3B7CAD'
RED='#BA2739'
LIGHT='#E1E5EA'
QAX=r'LE share floor $q=\beta^L_{0,t}+\delta=0.50+\delta$'
RAX=r'Compliance rate $R_{\rm SP}$ (%)'
CAX=r'Operating cost $J_C$ (million)'
GATE=95
TITLES=['Hard-quota cost breakdown','Cost–compliance trade-off','Policy map']

def get(d,q,r='free',w=0,algo='SPC'):
    g=d[(d.algo==algo)&(d.regime==r)&(d.target==q)&(d.weight==w)]
    if len(g)!=1: raise ValueError((q,r,w,algo,len(g)))
    return g.iloc[0]

def controls(d):
    assert set(d.rule)=={'minimum'} and len(d.scenario.unique())==1
    f=d[(d.regime=='free')&(d.algo=='SPC')].sort_values('target')
    assert f.cost.nunique()==1 and f.compliance.is_monotonic_decreasing
    assert np.allclose(d.cost,d.hold+d.back,atol=1e-3,rtol=1e-8)
    assert np.allclose(d.excess_pct,100*(d.cost/d.free_cost-1),atol=2e-6,rtol=1e-6)
    assert (d[d.regime=='hard'].compliance==100).all()
    assert set(FLOORS)<=set(f.target)
    assert set(d[d.regime=='soft'].weight)==set(WEIGHTS[1:])

def rate(v,n=2):
    if v==100:return '100'
    if v==0:return '0'
    if v<10**-n:return '<'+f'{10**-n:.{n}f}'
    if v>100-10**-n:return '>'+f'{100-10**-n:.{n}f}'
    return f'{v:.{n}f}'

def signed(x,n=2):
    if abs(x)<.5*10**(-n):return f'{0:.{n}f}'
    return f'{x:+.{n}f}'.replace('-','−')

def linegrid(a,both=False):
    a.grid(axis='both' if both else 'y',ls=(0,(4,3)),color=LIGHT,lw=.85)
    a.tick_params(length=3.3,width=.85,labelsize=10)
    a.spines[['bottom','left']].set_linewidth(1.0)

def floor_ticks(a):
    a.set_xticks(np.arange(len(FLOORS)),[f'{q/100:.2f}' for q in FLOORS])
    for i,label in enumerate(a.get_xticklabels()):
        label.set_fontsize(10.7)
        if i==2: label.set_color(TEAL); label.set_weight('bold')
    for j,q in enumerate(FLOORS):
        a.text(j,-.105,f'{(q-50)/100:.2f}',color=TEAL if q==66 else NOTE,
               transform=a.get_xaxis_transform(),fontsize=9.4,weight='bold' if q==66 else 'normal',
               va='center',ha='center')
    for yy,label in [(-.048,r'$q$'),(-.105,r'$\delta$')]:
        a.text(-.014,yy,label,transform=a.transAxes,ha='right',va='center',fontsize=10.5,color=NOTE)
    a.text(.5,-.185,QAX,fontsize=11,ha='center',va='center',transform=a.transAxes)

def draw_a(a,d):
    sp=pd.DataFrame([get(d,q,'hard') for q in FLOORS]).reset_index(drop=True)
    free=get(d,50)
    x=np.arange(len(FLOORS))
    m=sp.cost.to_numpy()/1e6
    h=sp.hold.to_numpy()/1e6
    b=sp.back.to_numpy()/1e6
    base=free.cost/1e6
    top=max(max(m),base)
    a.set(xlim=(-.55,6.75),ylim=(0,top*1.435))
    linegrid(a)
    a.yaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
    a.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    a.bar(x,h,.735,color=BLUE,edgecolor='white',lw=.9)
    a.bar(x,b,.735,bottom=h,color=ORANGE,edgecolor='white',lw=.9)
    line=a.axhline(base,color=TEAL,ls=(0,(1.2,2.1)),lw=1.9,zorder=4,label='Free benchmark')
    main,=a.plot(x,m,lw=2.3,color=NAVY,marker='o',ms=6.5,mec='white',mew=.5,zorder=6,label='SPC-HAPPO')
    handles=[main,Patch(facecolor=BLUE,label=r'Holding cost $J_H$'),line,Patch(facecolor=ORANGE,label=r'Backlog cost $J_B$')]
    a.legend(handles=handles,ncols=2,loc='center',bbox_to_anchor=(.5,1.101),fontsize=10.6,
             columnspacing=1.6,handletextpad=.6,handlelength=2.1,labelspacing=.52,borderpad=0)
    a.text(.50,.951,fr'Free benchmark = {base:.4f} M   ·   LE volume share = {free.le_volume_pct:.2f}%',
           color=TEAL,weight='bold',fontsize=10.3,ha='center',va='center',transform=a.transAxes)
    a.plot([.087,.913],[.918,.918],ls=(0,(1,2)),color=TEAL,lw=1.2,transform=a.transAxes)
    for xx,arr,title,col,bg in [(.255,h,'Holding',NAVY,'#EAF4FC'),(.745,b,'Backlog','#90400B','#FFF1E2')]:
        v=100*(arr[-1]/arr[0]-1)
        a.text(xx,.846,rf'$q$  0.50 → 1.00'+'\n'+f'{title}  {signed(v,1)}%',
               ha='center',va='center',fontsize=9.5,weight='bold',color=col,linespacing=1.25,
               transform=a.transAxes,bbox=dict(boxstyle='round,pad=.32',fc=bg,ec='none'))
    a.plot([6.08,6.56],[m[-1]]*2,lw=.9,ls='--',color=RED)
    a.annotate('',xy=(6.55,m[-1]),xytext=(6.55,base),arrowprops=dict(arrowstyle='<->',
              color=RED,lw=1.35,shrinkA=.3,shrinkB=.3,mutation_scale=9))
    for i in x:
        a.annotate(f'{m[i]:.4f}',xy=(i,max(base,m[i])),xytext=(0,7.5),
                   textcoords='offset points',color=NAVY,ha='center',va='bottom',fontsize=9.1,weight='bold')
        a.text(i,h[i]/2,f'{h[i]:.3f}',c='white',ha='center',va='center',fontsize=9.1,weight='bold')
        a.text(i,h[i]+b[i]*.35,f'{b[i]:.3f}',c='#351B0E',ha='center',va='center',fontsize=9.1)
        a.text(i,h[i]+b[i]*.695,signed(sp.excess_pct.iloc[i],2)+'%',c=INK,ha='center',
               va='center',fontsize=8.9,weight='bold')
    a.set_ylabel(CAX,fontsize=11)
    floor_ticks(a)
    a.text(.5,-.254,'Bar labels give costs in millions and the total change vs. Free.',
           transform=a.transAxes,fontsize=9.15,color=NOTE,ha='center')


def series(d,q):
    return pd.DataFrame([get(d,q)]+[get(d,q,'soft',w) for w in WEIGHTS[1:]]+[get(d,q,'hard')]).reset_index(drop=True)

def draw_b(a,d):
    pts={q:series(d,q) for q in (90,50,70)}
    y=pd.concat(pts.values()).cost/1e6
    pad=max(.004,y.max()-y.min())
    a.set(xlim=(-3,103),ylim=(y.min()-.17*pad,y.max()+.23*pad))
    a.set_xticks(range(0,101,20))
    a.yaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
    a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    linegrid(a,True)
    a.axvspan(GATE,100,facecolor='#DDF2EE',zorder=0)
    a.axvline(GATE,color=TEAL,lw=.85,alpha=.9,ls=(0,(3,4)),zorder=1)
    a.annotate(rf'$R_{{\rm SP}}\geq {GATE}\%$  guide',xy=((GATE/2+50+3)/106,.938),
               xycoords='axes fraction',xytext=(.741,.938),textcoords='axes fraction',
               arrowprops=dict(arrowstyle='->',color=TEAL,lw=1.45,mutation_scale=12),
               color=TEAL,ha='center',va='center',fontsize=10.6,weight='bold')
    handles=[]
    for q,v in pts.items():
        col,mark,dark,hmark=COLORS[q]
        handles.extend([Line2D([],[],lw=1.8,marker=mark,color=col,ms=6,label=fr'Soft, $q={q/100:.2f}$'),
                        Line2D([],[],ls='none',marker=hmark,color=dark,ms=11 if q==90 else 8,
                               label=fr'Hard, $q={q/100:.2f}$')])
        xx=v.compliance.to_numpy()
        yy=v.cost.to_numpy()/1e6
        a.plot(xx[:5],yy[:5],lw=2.05,color=col,zorder=3)
        a.plot(xx[4:],yy[4:],lw=1.45,color=dark,ls=(0,(1.35,2.1)),zorder=4)
        a.scatter(xx[:5],yy[:5],marker=mark,s=83 if q==70 else 57,fc=col,ec='white',lw=.6,zorder=5 if q==70 else 6)
        assert xx[-1]==100
        a.scatter(xx[-1],yy[-1],marker=hmark,s=192 if q==90 else 101,fc=dark,ec='white',lw=.7,zorder=7)
    a.legend(handles=handles,ncols=3,loc='center',bbox_to_anchor=(.5,1.101),fontsize=10.2,
             columnspacing=.9,handletextpad=.36,handlelength=1.7,labelspacing=.52,borderpad=0)
    v=pts[90]
    # All guide endpoints come from data, with no horizontal jitter for coincident markers.
    for i,(dx,dy) in enumerate([(12,-18),(14,31),(-16,19),(-22,-17),(-26,2)]):
        z=v.iloc[i]
        a.annotate(fr'$\lambda_{{\rm SP}}={int(z.weight)}$',xy=(z.compliance,z.cost/1e6),
                   xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right',
                   va='center',fontsize=9.65,color='#9E420B',
                   bbox=dict(fc='white',alpha=.92,ec='none',pad=.4),
                   arrowprops=dict(arrowstyle='-',color='#8D9EB3',lw=1.02,shrinkA=1.5,shrinkB=3.5),
                   zorder=9)
    z=v.iloc[3]
    change=100*(z.cost/v.iloc[5].cost-1)
    msg=(rf'$q=0.90$  ·  $\lambda_{{\rm SP}}=20$'+'\n'+
         f'{rate(z.compliance,2)}% compliance\n'+f'{signed(change)}% cost vs. Hard')
    a.annotate(msg,xy=(z.compliance,z.cost/1e6),xytext=(.048,.897),textcoords='axes fraction',
               va='top',ha='left',weight='bold',color='#194C85',fontsize=10.15,linespacing=1.38,
               bbox=dict(boxstyle='round,pad=.48',fc='#F7FBFF',ec='#AED4ED',lw=1.2),
               arrowprops=dict(arrowstyle='->',color='#2769A2',connectionstyle='arc3,rad=.04',
                               lw=1.3,shrinkA=3,shrinkB=5),zorder=8)
    a.set_ylabel(CAX,fontsize=11)
    a.text(.5,-.12,RAX+'   (Hard = 100%)',transform=a.transAxes,ha='center',va='center',fontsize=11)
    a.text(.5,-.187,r'Solid lines join $\lambda_{\rm SP}=0,\,1,\,5,\,20,\,100$ in order.',
           transform=a.transAxes,ha='center',va='center',fontsize=9.4,color=NOTE)
    a.text(.5,-.254,'Dotted lines link the last soft point to its hard counterpart.',
           transform=a.transAxes,ha='center',fontsize=9.15,color=NOTE)
    return pts


def draw_c(fig,a,d):
    data=[series(d,q).iloc[::-1].reset_index(drop=True) for q in FLOORS]
    vals=np.stack([s.excess_pct for s in data],axis=1)
    r=np.stack([s.compliance for s in data],axis=1)
    assert vals.shape==(6,7) and np.all(vals[-1]==0) and np.all(r[0]==100)
    lo=min(-5,5*np.floor(vals.min()/5))
    hi=max(5,5*np.ceil(vals.max()/5))
    norm=TwoSlopeNorm(0,lo,hi)
    cmap=LinearSegmentedColormap.from_list('cost',[(0,'#185F66'),(.32,'#AADBCF'),(.5,'#FFFCE3'),
                                           (.63,'#FFCE6A'),(.78,'#EE7726'),(.9,'#CD3336'),(1,'#900529')])
    heat=a.pcolormesh(np.arange(8)-.5,np.arange(7)-.5,vals,edgecolors='white',
                      linewidth=.55,cmap=cmap,norm=norm,shading='flat')
    a.set(xlim=(-.5,6.5),ylim=(5.5,-.5))
    a.set_yticks(range(6),['Hard','100','20','5','1','Free (0)'],fontsize=10)
    a.get_yticklabels()[-1].set_weight('bold')
    a.tick_params(length=0,pad=5)
    a.spines[['top','right']].set_visible(True)
    for sp in a.spines.values():sp.set_linewidth(.85)
    a.axhline(4.5,color=NOTE,lw=1)
    for edge in (1.5,2.5):a.axvline(edge,color=TEAL,lw=1.05,ls=(0,(1,2)),alpha=.88)
    # Outline the union of eligible soft cells. Never infer a preferred range.
    mark=(r>=GATE)
    mark[[0,5]]=False
    for i,j in np.argwhere(mark):
        for di,dj in [(-1,0),(1,0),(0,-1),(0,1)]:
            ni,nj=i+di,j+dj
            if 0<=ni<6 and 0<=nj<7 and mark[ni,nj]:continue
            xx=[j+dj*.46+di*.46,j+dj*.46-di*.46]
            yy=[i+di*.46+dj*.46,i+di*.46-dj*.46]
            a.plot(xx,yy,color='#05655B',lw=1.95,ls=(0,(3,1.7)),solid_capstyle='butt',
                   path_effects=[effects.Stroke(linewidth=3.2,foreground='white'),effects.Normal()])
    for i in range(6):
        for j in range(7):
            v=vals[i,j]
            rgb=np.array(cmap(norm(v))[:3])
            lum=np.dot(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
            fg=INK if lum>.215 else 'white'
            a.text(j,i-.149,signed(v),ha='center',va='center',fontsize=10.6,weight='bold',color=fg)
            a.text(j,i+.173,'('+rate(r[i,j])+')',ha='center',va='center',fontsize=9.7,color=fg)
    floor_ticks(a)
    a.set_ylabel(r'Penalty weight $\lambda_{\rm SP}$',fontsize=11,labelpad=6)
    x,y,w,h=a.get_position().bounds
    cb=fig.colorbar(heat,cax=fig.add_axes([x+.49*w,y+h*1.114,w*.51,h*.036]),
                    orientation='horizontal',ticks=[lo,0,hi/2,hi])
    if hasattr(cb,'solids'):cb.solids.set_rasterized(False)
    cb.ax.tick_params(labelsize=9,length=2.2,width=.8,pad=2)
    cb.outline.set_visible(False)
    a.text(0,1.137,'Cost vs. Free (%)',ha='left',va='center',weight='bold',fontsize=10.8,transform=a.transAxes)
    a.text(0,1.05,'(Compliance, %)',ha='left',va='center',fontsize=10.1,color=NOTE,transform=a.transAxes)
    a.add_patch(Rectangle((.492,1.015),.047,.042,fill=False,ls=(0,(3,2)),edgecolor=TEAL,lw=1.65,transform=a.transAxes,clip_on=False))
    a.text(.553,1.038,rf'Soft with $R_{{\rm SP}}\geq {GATE}\%$',ha='left',va='center',color=TEAL,weight='bold',fontsize=9.55,transform=a.transAxes)
    a.text(.5,-.254,'0.66 is an extra floor. Free (0) uses one policy per seed across floors.',
           transform=a.transAxes,fontsize=9.1,color=NOTE,ha='center')

def save_all(fig,p,formats):
    for ext in formats:fig.savefig(p.with_suffix('.'+ext),dpi=300)
    plt.close(fig)

def draw(d,sc,out,parts='abc',formats=('png','pdf','svg')):
    controls(d)
    single=len(parts)==1
    fig=plt.figure(figsize=((7.38 if single else 21),7.4),facecolor='white')
    # A common panel height prevents shifting markers or legends between exports.
    locs=[(.045,.266),(.365,.264),(.693,.295)]
    for part in parts:
        k='abc'.index(part)
        left,width=locs[k] if not single else ((.143,.833) if k==2 else (.123,.841))
        a=fig.add_axes([left,.249,width,.533])
        fig.text(left,.937,part+'   '+TITLES[k],weight='bold',fontsize=15.5,va='center')
        if k==0:draw_a(a,d)
        if k==1:draw_b(a,d)
        if k==2:draw_c(fig,a,d)
    info=f'{NAMES[sc]}    /    LT-1    /    {int(d.seeds.iloc[0])} seeds    /    20 paths × 366 periods'
    if not single:
        fig.add_artist(Line2D([.045,.988],[.072,.072],transform=fig.transFigure,color=LIGHT,lw=.9))
        fig.text(.045,.033,info,color=NOTE,fontsize=9.6,weight='bold')
        fig.text(.988,.033,r'Means across seeds.  $J_C=J_H+J_B$ excludes penalties.  Compliance uses rounded positive orders.  The 95% guide is illustrative.',
                 color=NOTE,fontsize=9.5,ha='right')
    else:
        fig.text(.54,.039,info,color=NOTE,fontsize=9.3,ha='center')
    dest=out/(('panels_' if not single else 'panel_'+parts+'_')+sc)
    save_all(fig,dest,formats)

def build(out,scenarios=SCENARIOS,parts=('abc','a','b','c'),formats=('png','pdf','svg')):
    out=Path(out)
    table=pd.read_csv(out/'summary.csv')
    for sc in scenarios:
        d=table[table.scenario==sc]
        for part in parts:draw(d,sc,out,part,formats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--scenarios',nargs='+',default=SCENARIOS)
    p.add_argument('--parts',nargs='+',default=['abc','a','b','c'])
    p.add_argument('--formats',nargs='+',default=['png','pdf','svg'])
    args=p.parse_args()
    build(args.out,args.scenarios,args.parts,args.formats)
