"""GPU trainer for the delta x lambda experiment, without test-set selection."""
from pathlib import Path
import argparse, csv, json, time, os, sys, hashlib
from dataclasses import asdict
import numpy as np
import torch as t
import core
from core import arms, Design, initialize, D, GAMMA, CREF, TARGETS, LAMBDAS
from demand import jump
from engine import Rollout,Trainer

ROOT=Path(__file__).resolve().parent

def dump_pt(data,path):
    tmp=path.with_suffix(".writing")
    t.save(data,tmp)
    os.replace(tmp,path)

def validate_trace(tr,ds):
    q=tr[...,D['Q']]
    l=tr[...,D['LE']]
    s=tr[...,D['SME']]
    ok=(q==s+l)&(q>=0)&(l>=0)&(s>=0)&(q<=220)
    meets=l*100>=q*ds.q
    if getattr(ds,'has_equal',False):
        meets=t.where(ds.eq,s==t.floor(((100-ds.q)*q+50)/100),meets)
    ok=ok&(meets|(~ds.hard))
    if not (ok.all() & t.isfinite(tr).all()).item():
        raise ArithmeticError("Invalid rollout: finite/order conservation/quota check failed")

def scores(tr):
    disc=GAMMA**t.arange(len(tr),device=tr.device,dtype=t.float64)
    total=lambda x:(x.mean(-1)*disc[:,None]).sum(0)
    h=total(tr[...,D["holding"]])
    b=total(tr[...,D["backlog"]])
    penalty=total(tr[...,D["penalty"]])
    l=tr[...,D['LE']].sum((0,2))
    q=tr[...,D['Q']].sum((0,2))
    return t.stack([(h+b)/CREF+penalty,h+b,h,b,penalty,l/q.clamp(min=1)],1)

def hashes():
    return {k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest()
            for k in ['train.py','engine.py','core.py','demand.py']}

def train(args,seed,custom_arms=None,initial_shares=None):
    gpu=args.device=='cuda'
    capture=gpu and not args.eager
    H=args.horizon
    B=args.batch
    iters=args.iters
    ds=Design(arms() if custom_arms is None else custom_arms,args.lt,args.device)
    out=ROOT/'runs'/args.tag/args.lt/f'seed{seed}'
    out.mkdir(parents=True,exist_ok=True)
    config={**vars(args),'seed':seed,'settings':list(map(asdict,ds.configs)),
            'source':hashes(),'torch':str(t.__version__),'numpy':np.__version__,
            'torch_cuda':t.version.cuda,'device_name':t.cuda.get_device_name() if gpu else 'cpu',
            'test_seeds':[3026,3027],'val_seed':args.val_seed,
            'steps_per_model':B*H*iters,'n_models':ds.m,
            'gamma':core.GAMMA,'hidden':core.HID,'cap':core.CAP,'cost_scale':CREF,
            'holding':list(core.HOLD),'backlog':list(core.BACK),'lags':list(ds.lags)}
    for key in ('seeds','evaluate'):
        config.pop(key,None)
    meta=out/'training.json'
    if meta.exists() and json.loads(meta.read_text('utf8'))!=config:
        raise ValueError(f"Run settings or source changed for {out}; choose a new --tag")
    if (out/'done.json').exists():
        print('Already finished:',out,flush=True)
        return out
    meta.write_text(json.dumps(config,indent=2,ensure_ascii=False),'utf8')
    rng=np.random.default_rng(seed)
    gen=t.Generator(device=args.device).manual_seed(seed+999)
    starts=None
    if args.init=='floor':
        # An alternative initialization. Feasibility is imposed only on hard arms.
        # Orders and shares remain endogenous for every trained policy.
        starts=[.25 if a.regime=="free" else
                (.65*(1-a.q/100) if a.regime=="hard" else max(.01,1-a.q/100))
                for a in ds.configs]
    act,val=initialize(ds,seed,starts if initial_shares is None else initial_shares)
    start=time.perf_counter()
    print(f'{time.ctime()} {args.lt} seed={seed}, device={config["device_name"]}, '
          f'{ds.m} independent models x {B*H*iters:,} train steps',flush=True)
    train_roll=Rollout(ds,act,B,H,capture,True)
    tr=Trainer(train_roll,val,capture,epochs=args.epochs,entropy=args.entropy,retain=args.retain)
    ev=Rollout(ds,act,args.val_paths,H,capture,False)
    dval=t.from_numpy(jump(args.val_paths,H,args.val_seed)[0]).to(args.device)
    best=t.full((ds.m,),float('inf'),device=args.device,dtype=t.float64)
    best_it=t.zeros(ds.m,device=args.device,dtype=t.long)
    selected=act.clone()
    tensors={'actor':act,'critic':val,'selected':selected,'best_it':best_it,'best':best,
             'am':tr.am,'av':tr.av,'cm':tr.cm,'cv':tr.cv,'steps':tr.steps}
    first=0
    ckpt=out/'resume.pt'
    elapsed=0.
    log=out/'training.csv'
    if ckpt.exists():
        obj=t.load(ckpt,map_location="cpu",weights_only=True)
        for k,v in tensors.items():v.copy_(obj[k])
        gen.set_state(obj['torch_state'])
        rng.bit_generator.state=json.loads(obj['numpy_state'])
        first=obj['iteration']+1
        elapsed=obj['elapsed']
        del obj
        # Remove stale rows past the last durable checkpoint after an interruption.
        lines=log.read_text('utf8').splitlines()
        log.write_text('\n'.join([lines[0]]+[s for s in lines[1:] if int(s.split(',')[0])<first])+'\n','utf8')
    else:
        with log.open('w',newline='',encoding='utf8') as f:
            csv.writer(f).writerow(['iteration','model','algo','regime','target_pct','lambda',
                'learning_rate','train_obj','approx_kl','val_obj','val_cost','val_hold',
                'val_back','val_penalty','val_share','selected_step'])
    for i in range(first,iters+1):
        lr=args.lr*(1-.9*max(i-1,0)/max(1,iters-1))
        if i:
            seed_d=seed*100000+i
            d=t.from_numpy(jump(B,H,seed_d)[0]).to(args.device)
            trdata=train_roll.run(d,t.randn(train_roll.noise.shape,device=args.device,generator=gen))
            mask=(t.rand(tr.mask.shape,device=args.device,generator=gen)<args.retain)
            kl=tr.update(rng.permutation(3).tolist(),lr,mask)
        if i%args.validate and i!=iters:
            continue
        data=ev.run(dval)
        validate_trace(data,ds)
        sc=scores(data)
        objective=sc[:,0]
        # Only trained checkpoints are eligible. No held-out bank is used.
        if i:
            improve=objective<best
            selected[:,improve]=act[:,improve]
            best_it[improve]=i
            best=t.minimum(best,objective,out=best)
        trainval=scores(trdata)[:,0] if i else objective*0
        kl=kl if i else objective*0
        a=t.cat([trainval[:,None],kl[:,None],sc,best_it[:,None]],1).cpu().numpy()
        if not np.isfinite(a).all() or not t.isfinite(act).all().item():
            raise ArithmeticError('Diverged')
        with log.open('a',newline='',encoding='utf8') as f:
            wr=csv.writer(f)
            for j,arm in enumerate(ds.configs):
                wr.writerow([i,j,arm.algo,arm.regime,arm.q,arm.lam,lr,*a[j].tolist()])
        duration=elapsed+time.perf_counter()-start
        mem=t.cuda.max_memory_reserved()/1e9 if gpu else 0
        print(f'[{seed} {i}/{iters}] {duration:.1f}s, validation free={a[0,3]/1e6:.3f}M '
              f'LEs={a[0,-2]:.3f}, mean_obj={a[:,2].mean():.2f}, KL={a[:,1].mean():.5f}, '
              f'peak={mem:.2f}GB',flush=True)
        if i and (i%(args.validate*5)==0 or i==iters):
            dump_pt({**tensors,'iteration':i,'torch_state':gen.get_state(),
                     'numpy_state':json.dumps(rng.bit_generator.state),'elapsed':duration},ckpt)
            dump_pt({'actor':selected,'best_it':best_it,'best':best},out/'actors.pt')
    # Verify the saved row-wise checkpoint reproduces validation before finalizing.
    act.copy_(selected)
    check=scores(ev.run(dval))[:,0]
    if not t.allclose(best,check,rtol=1e-5,atol=1e-4):
        raise ValueError('Selected validation checkpoint failed replay')
    seconds=elapsed+time.perf_counter()-start
    (out/'done.json').write_text(json.dumps(dict(seconds=seconds,
        n_models=ds.m,train_steps=ds.m*B*H*iters,peak_GB=mem)),'utf8')
    print('FINISHED',out,flush=True)
    # Drop captured closures promptly before a new seed allocates its GPU graphs.
    train_roll.runner=ev.runner=tr.a_grad=tr.a_ratios=tr.c_grad=None
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    parser.add_argument('--init',choices=['neutral','floor'],default='neutral')
    parser.add_argument('--lt',choices=core.LEADS,default='LT1')
    parser.add_argument('--seeds',type=int,nargs='+',default=[2026])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--eager',action='store_true')
    parser.add_argument('--batch',type=int,default=24)
    parser.add_argument('--iters',type=int,default=460)
    parser.add_argument('--horizon',type=int,default=366)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--lr',type=float,default=5e-4)
    parser.add_argument('--entropy',type=float,default=.01)
    parser.add_argument('--retain',type=float,default=.5)
    parser.add_argument('--validate',type=int,default=10)
    parser.add_argument('--val-seed',type=int,default=74028)
    parser.add_argument('--val-paths',type=int,default=20)
    parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    if not 0<=args.retain<=1 or min(args.epochs,args.iters,args.batch,args.validate)<1:
        parser.error('invalid training settings')
    t.set_num_threads(1)
    for seed in args.seeds:
        out=train(args,seed)
        if args.evaluate:
            from evaluate import evaluate
            evaluate(out,args.device,not args.eager)

if __name__=="__main__":
    main()
