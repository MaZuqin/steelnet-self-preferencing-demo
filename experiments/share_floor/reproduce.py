"""Rebuild or inspect this experiment from one PowerShell command.
Use a separate Python process for each seed to release all CUDA graph memory.
"""
from pathlib import Path
import argparse, subprocess, sys, json, os, hashlib
HERE=Path(__file__).resolve().parent
SEEDS=(2026,2027,2028,2029,2030)

def call(*args):
    cmd=[sys.executable,'-X','utf8','-u',*map(str,args)]
    print(' '.join(cmd),flush=True)
    subprocess.run(cmd,cwd=HERE,check=True)

def run_dirs(label,seeds):
    return [Path('runs')/label/'LT1'/f'seed{k}' for k in seeds]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('main','supplement','all','figures','audit','smoke'),default='figures')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--tag',default='main')
    args=p.parse_args()
    os.chdir(HERE)
    tag=args.tag
    target=args.out
    seeds=args.seeds
    if len(set(seeds))!=len(seeds):raise ValueError('duplicate seeds')
    if args.mode=='smoke':
        call('-m','unittest','-v','test_rules','additional_tests')
        call('train.py','--tag','smoke','--seeds',9001,'--horizon',24,'--batch',4,
             '--iters',2,'--validate',1,'--val-paths',4)
        return
    if args.mode in ('main','all','audit'):
        for seed,run in zip(seeds,run_dirs(tag,seeds)):
            if not (run/'done.json').exists():
                if args.mode=='audit':raise FileNotFoundError(run)
                call('train.py','--tag',tag,'--seeds',seed,'--evaluate')
            if not (run/'audit.json').exists() or args.mode=='audit':
                call('evaluate.py',run)
            if not (run/'pulse.csv').exists() or args.mode=='audit':
                call('pulse_check.py',run,'--out',Path("scratch")/f"pulse_{seed}")
    if args.mode in ('main','all','figures','audit'):
        dirs=run_dirs(tag,seeds)
        if all((d/'metrics.csv').exists() for d in dirs):
            call('summarize.py',*dirs,'--out',target/'main')
            if all((d/'startup.csv').exists() for d in dirs):
                call('pulse_check.py',*dirs,'--report-only','--out',target/'main')
        if not (target/'main'/'summary.csv').is_file():
            raise FileNotFoundError("Run --mode main first or restore results/main/summary.csv")
        call('figures.py',target/'main')
    if args.mode in ('supplement','all'):
        for seed in seeds:
            copies=[run_dirs(label,[seed])[0] for label in ['equal','warm','dense']]
            if all((run/'done.json').is_file() and (run/'actors.pt').is_file() for run in copies):
                for run in copies:
                    if not (run/'audit.json').is_file():call('evaluate.py',run)
                continue
            call('supplement.py','--seed',seed)
    if args.mode in ('supplement','all','figures'):
        for label in ['equal','warm','dense']:
            dirs=run_dirs(label,seeds)
            if all((d/'metrics.csv').exists() for d in dirs):
                call('summarize.py',*dirs,'--out',target/label)
            if label!='dense' and (target/label/'summary.csv').exists():
                call('figures.py',target/label)
        if all((target/tag/'summary.csv').is_file() for tag in ['main','warm','equal','dense']):
            call('sensitivity_report.py',target)
    if (target/'main'/'summary.csv').is_file():
        call('paper_figure.py',target)
    if all((target/g/'summary.csv').exists() for g in ['main','warm','dense']):
        call('soft_hard.py',target)

if __name__=='__main__':main()
