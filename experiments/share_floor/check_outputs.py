"""Recheck displayed numbers from raw positive-order periods, saved panels and metadata."""
from pathlib import Path
from collections import Counter
import argparse,json,hashlib,zipfile,sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from annotated import get,series,FLOORS,WEIGHTS,SCENARIOS,draw_a,draw_b,draw_c,rate,signed
ROOT=Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def inspect_runs(root,tag,seeds,verify_raw=True):
    table=pd.read_csv(root/tag/'per_seed.csv')
    summary=pd.read_csv(root/tag/'summary.csv')
    assert set(table.seed)==set(seeds)
    assert (summary.seeds==len(seeds)).all()
    assert (summary[summary.regime=='hard'].compliance==100).all()
    period_count=0
    arms=0
    steps=0
    count=0
    archived=zipfile.ZipFile(ROOT/'main_source_v1.zip')
    keys=['scenario','algo','regime','weight','target']
    averages=table.groupby(keys)[['cost','hold','back','compliance','le_volume_pct','realised_gap_pp']].mean()
    np.testing.assert_allclose(averages.to_numpy(),summary.set_index(keys).sort_index()[list(averages.columns)].to_numpy(),rtol=1e-8,atol=.0005)
    if not verify_raw:
        return {'rows':len(summary),'raw_examined':False}
    for seed in seeds:
        path=ROOT/'runs'/tag/'LT1'/f'seed{seed}'
        cfg=json.loads((path/'training.json').read_text('utf8'))
        expected=json.loads((path/'audit.json').read_text('utf8'))
        assert cfg['steps_per_model']==4040640 and cfg['seed']==seed
        assert cfg['lt']=='LT1' and cfg['lags']==[1,1]
        assert cfg['n_models']==len(cfg['settings'])
        for filename,sha in cfg['source'].items():
            active=digest(ROOT/filename)
            assert sha==active or sha==hashlib.sha256(archived.read(filename)).hexdigest(),filename
        if tag!='main':
            assert cfg['supplement_source_sha']==digest(ROOT/'supplement.py')
        steps+=cfg['n_models']*cfg['steps_per_model']
        arms+=cfg['n_models']
        tr=pd.read_csv(path/'training.csv')
        assert not tr.duplicated(['model','iteration']).any()
        # Use first minimum eligibility convention in train.py, never test outcomes.
        eligible=tr[tr.iteration>0]
        chosen=tr.loc[eligible.groupby('model').val_obj.idxmin()].set_index('model').iteration
        for sc in SCENARIOS:
            sub=table[(table.seed==seed)&(table.scenario==sc)]
            assert sub.model.nunique()==cfg['n_models']
            assert set(sub.model)==set(chosen.index)
            assert np.array_equal(sub.selected_at.to_numpy(),chosen.loc[sub.model].to_numpy())
            fname=path/f'{sc}.npz'
            assert expected[sc]['sha256']==digest(fname)
            with np.load(fname,allow_pickle=False) as obj:
                names=obj['fields'].tolist()
                x=obj['trace']
                dem=obj['demand']
            assert x.shape[:3]==(366,cfg['n_models'],20)
            assert np.array_equal(dem,x[:,0,:,names.index('demand')])
            assert np.all(np.isfinite(x))
            period_count+=int(np.prod(x.shape[:3]))
            disc=(cfg['gamma']**np.arange(366))[:,None]
            for r in sub.itertuples():
                a=x[:,r.model]
                take=lambda key:a[:,:,names.index(key)].astype(np.float64)
                Q,L,S=[take(col).astype(np.int64) for col in ('Q','LE','SME')]
                assert ((Q==L+S)&(L>=0)&(S>=0)).all()
                positive=Q>0
                meets=L*100>=r.target*Q if r.rule=='minimum' else S==((100-r.target)*Q+50)//100
                n=positive.sum()
                hits=(positive&meets).sum()
                assert n==r.positive and hits==r.hits
                if r.regime=='hard':assert n==hits
                hold=(take('holding')*disc).sum()/20
                back=(take('backlog')*disc).sum()/20
                np.testing.assert_allclose([hold,back,hold+back,100*hits/n,100*L.sum()/Q.sum()],
                                           [r.hold,r.back,r.cost,r.compliance,r.le_volume_pct],
                                           rtol=2e-9,atol=.0001)
                count+=1
    archived.close()
    return dict(rows=len(summary),checked_seed_rows=count,raw_examined=True,models=arms,training_steps=steps,held_out_steps=period_count)

def inspect_panels(root,check_pdf):
    d=pd.read_csv(root/'main'/'summary.csv')
    checks={}
    for sc in SCENARIOS:
        g=d[d.scenario==sc]
        fig,ax=plt.subplots(1,3,figsize=(20,7))
        draw_a(ax[0],g)
        pts=draw_b(ax[1],g)
        draw_c(fig,ax[2],g)
        assert 'MAPPO' not in [v.get_text() for v in ax[0].get_legend().get_texts()]
        assert [round(x.get_x()+x.get_width()/2) for x in ax[0].patches[:7]]==list(range(7))
        for i,q in enumerate(FLOORS):
            x=get(g,q,'hard')
            for k,cost in [(0,x.hold),(7,x.back)]:
                assert np.isclose(ax[0].patches[i+k].get_height(),cost/1e6)
            assert f'{x.cost/1e6:.4f}' in [e.get_text() for e in ax[0].texts]
        for i,(q,s) in enumerate(pts.items()):
            assert int(s.target.iloc[0])==q
            for k,rows in [(2*i,s.iloc[:5]),(2*i+1,s.iloc[5:])]:
                xy=ax[1].collections[k].get_offsets()
                np.testing.assert_allclose(xy,np.stack([rows.compliance,rows.cost/1e6],axis=1))
        leaders=[v for v in ax[1].texts if v.get_text().startswith(r'$\lambda_')]
        np.testing.assert_allclose([p.xy for p in leaders],
            np.stack([pts[90].compliance.iloc[:5],pts[90].cost.iloc[:5]/1e6],axis=1))
        strings=[x.get_text() for x in ax[2].texts]
        for i in range(6):
            for j,q in enumerate(FLOORS):
                v=series(g,q).iloc[5-i]
                at=(7*i+j)*2
                assert strings[at:at+2]==[signed(v.excess_pct),'('+rate(v.compliance)+')']
        plt.close(fig)
        pdfs=[]
        for panel in ('panels','panel_a','panel_b','panel_c'):
            stem=root/'main'/(panel+'_'+sc)
            for ext in ['.pdf','.svg','.png']:
                assert stem.with_suffix(ext).stat().st_size>9000
            raw=stem.with_suffix('.svg').read_text('utf-8')
            assert 'MAPPO' not in raw and '<image ' not in raw
            if not check_pdf:continue
            import fitz
            with fitz.open(stem.with_suffix('.pdf')) as doc:
                page=doc[0]
                assert not page.get_images() and len(doc)==1
                text=page.get_text()
                assert 'MAPPO' not in text
                if panel in ['panels','panel_a']:
                    assert 'SPC-HAPPO' in text
                    for q in FLOORS:
                        z=get(g,q,'hard')
                        assert f'{z.cost/1e6:.4f}' in text and signed(z.excess_pct)+'%' in text
                if panel in ['panels','panel_b']:
                    z=get(g,90,'soft',20)
                    assert rate(z.compliance,2)+'%' in text and signed(-z.savings_hard_pct)+'%' in text
                if panel in ['panels','panel_c']:
                    assert 'Free (0)' in text and '0.66' in text and '0.16' in text
                    for q in FLOORS:
                        for x in series(g,q).itertuples():
                            assert signed(x.excess_pct) in text and '('+rate(x.compliance)+')' in text
                pdfs.append(stem.name)
        checks[sc]=dict(bars=7,point_coordinates=18,leader_anchors=5,heatmap_cells=42,vector_pdf=pdfs)
    return checks

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--all',action='store_true')
    p.add_argument('--no-raw',action='store_true')
    p.add_argument('--pdf',action='store_true')
    a=p.parse_args()
    seeds=sorted(pd.read_csv(a.out/'main'/'per_seed.csv').seed.unique().tolist())
    result={'seeds':seeds,'checks':{}}
    for tag in (['main','warm','equal','dense'] if a.all else ['main']):
        stats=inspect_runs(a.out,tag,seeds,not a.no_raw)
        result['checks'][tag]=stats
        print(tag,stats,flush=True)
    result['figures']=inspect_panels(a.out,a.pdf)
    if not a.no_raw:
        (a.out/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print('Passed main numerical and panel checks.',flush=True)
if __name__=='__main__':main()
