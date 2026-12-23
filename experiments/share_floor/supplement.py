"""Matched sensitivity studies, jointly scheduled on GPU. Each model has its own weights.
No record from any of the following groups enters the main confirmatory comparison.
"""
import json, argparse, hashlib, csv
from dataclasses import asdict
from pathlib import Path
import torch as t
from core import Arm, LAMBDAS
from train import ROOT, train, dump_pt
from evaluate import evaluate

def plan():
    def layout(targets,weights,rule):
        return ([Arm('SPC','free',50,0,rule)]+
                [Arm('SPC','soft',q,lam,rule) for q in targets for lam in weights]+
                [Arm('SPC','hard',q,0,rule) for q in targets])
    groups={'warm':layout([50,66,70,80,90,100],LAMBDAS,'minimum'),
            'equal':layout([50,66,70,90],LAMBDAS,'equal'),
            'dense':layout([50,70,90],[1.5,2,2.5,3,4,10],'minimum')}
    starts=[]
    for label,arms in groups.items():
        for arm in arms:
            cap=1-arm.q/100
            if label=='warm':
                # Alternative LE-biased start: q for soft and stricter than q for hard.
                # A free policy with a different 75/25 starting split tests sensitivity.
                s=.25 if arm.regime=='free' else .65*cap if arm.regime=='hard' else max(.01,cap)
            elif label=='equal' and arm.regime=='hard':
                s=cap
            else:
                s=min(.5,.93*cap) if arm.regime=='hard' else .5
            starts.append(s)
    return groups,starts

def split(out,device,run_eval=True):
    cfg=json.loads((out/'training.json').read_text('utf8'))
    ckpt=t.load(out/'actors.pt',map_location='cpu',weights_only=True)
    meta=json.loads((out/'done.json').read_text('utf8'))
    offset=0
    groups,starts=plan()
    for label,arms in groups.items():
        target=ROOT/'runs'/label/cfg['lt']/out.name
        target.mkdir(exist_ok=True,parents=True)
        sl=slice(offset,offset+len(arms))
        assert list(map(asdict,arms))==cfg['settings'][sl]
        child=dict(cfg,tag=label,rule=arms[0].rule,n_models=len(arms),settings=cfg['settings'][sl],
                   initial_share_sme=starts[sl],parent=cfg['tag'],parent_offset=offset)
        (target/'training.json').write_text(json.dumps(child,indent=2),'utf8')
        dump_pt({'actor':ckpt['actor'][:,sl].clone(),'best_it':ckpt['best_it'][sl].clone(),
                 'best':ckpt['best'][sl].clone()},target/'actors.pt')
        with (out/'training.csv').open('r',encoding='utf8') as f, (target/'training.csv').open('w',newline='',encoding='utf8') as g:
            reader=csv.DictReader(f)
            writer=csv.DictWriter(g,fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                model=int(row['model'])-offset
                if 0<=model<len(arms):
                    row['model']=model
                    writer.writerow(row)
        done=dict(seconds_for_entire_batch=meta['seconds'],n_models=len(arms),
                  train_steps=cfg['steps_per_model']*len(arms))
        (target/'done.json').write_text(json.dumps(done),'utf8')
        if run_eval:evaluate(target,device)
        offset+=len(arms)
    assert offset==len(cfg['settings'])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--lt',default='LT1')
    p.add_argument('--device',default='cuda')
    p.add_argument('--split-only',action='store_true')
    a=p.parse_args()
    t.set_num_threads(1)
    args=argparse.Namespace(device=a.device,lt=a.lt,seeds=[a.seed],tag='sensitivity',eager=False,
            init='see initial_share_sme',batch=24,iters=460,horizon=366,epochs=3,lr=.0005,
            entropy=.01,retain=.5,validate=10,val_seed=74028,val_paths=20,evaluate=False)
    groups,starts=plan()
    args.initial_share_sme=starts
    args.supplement_source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    arms=sum(groups.values(),[])
    assert len(arms)==74
    if a.split_only:
        out=ROOT/'runs'/args.tag/a.lt/f'seed{a.seed}'
    else:
        out=train(args,a.seed,custom_arms=arms,initial_shares=starts)
    split(out,a.device)

if __name__=='__main__':
    main()
