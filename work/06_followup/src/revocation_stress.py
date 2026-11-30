"""Held-out paired stress test for a decision-time fact absent as a negative in the primary split."""
import argparse, gzip, hashlib, json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from core import RESULTS, PROTOCOL, dump, write_rows
from branches import ACTIONS, casebook, roll, utility
from learning import LABELS, thresholds, bootstrap

def cases():
    # Switch only the generator seed and sample count, restoring the original design immediately.
    original=PROTOCOL['branch_splits']['test']
    try:
        PROTOCOL['branch_splits']['test']=dict(original,seed=994607,n=160)
        bases=list(casebook('test'))
    finally:
        PROTOCOL['branch_splits']['test']=original
    for i,base in enumerate(bases):
        for revoked in (0,1):
            spec=dict(base['spec'],name=f'stress_{i}',notice='silent',revoke=base['anchor'] if revoked else 0)
            yield dict(base,split='stress',case=2*i+revoked,profile=91900+i,spec=spec)

def collect(workers):
    with ProcessPoolExecutor(max_workers=workers) as p:
        out=[row for row,_ in p.map(roll,cases(),chunksize=4)]
    write_rows('stress_outcomes.jsonl.gz',out)
    compact=[dict(i=r['case'],x=[r['public'][k] for k in LABELS],y=ACTIONS.index(r['rule']),
             mask=[a in r['available'] for a in ACTIONS],aux=r['aux']) for r in out if r['eligible']]
    with gzip.GzipFile(str(RESULTS/'stress_public.json.gz'),mode='wb',mtime=0) as f:
        f.write(json.dumps(compact,separators=(',',':')).encode())
    print('paired schedules',len(out),'eligible',len(compact),'facts',Counter(tuple(q['aux']) for q in compact))

def evaluate():
    with gzip.open(RESULTS/'stress_outcomes.jsonl.gz','rt') as f:rs=[json.loads(l) for l in f]
    with gzip.open(RESULTS/'qwen_stress_fit.json.gz','rt') as f:q=json.load(f)
    assert q['data_sha']==hashlib.sha256((RESULTS/'stress_public.json.gz').read_bytes()).hexdigest()
    prior=json.loads((RESULTS/'learning_summary.json').read_text())['selected_rule']
    candidates={'tuned_rule':{},'native':{}}
    for name,preds in q['predictions'].items():
        candidates[name]={i:ACTIONS[a] for i,a in preds}
        assert set(candidates[name])=={r['case'] for r in rs if r['eligible']}
    for r in rs:
        if r['eligible']:candidates['tuned_rule'][r['case']]=thresholds(r['public'],r['available'],prior)
    obs=defaultdict(list)
    for name,table in candidates.items():
        for r in rs:
            a=table.get(r['case'],'native')
            m=r['native'] if a=='native' else r['alternatives'][a]
            obs[name].append(dict(case=r['case'],pair=r['case']//2,revoked=r['case']%2,action=a,utility=utility(m),
                **{k:m[k] for k in ('verified','calls','inactive_submit','false_complete','invalid','duplicate')}))
    report={'pairs':len(rs)//2,'class_counts':{},'policies':{},'aux':q['aux'],'fresh_embeddings':q['fresh_embeddings']}
    for s in (0,1):
        subset=[r for r in rs if r['case']%2==s]
        report['class_counts'][str(s)]={'n':len(subset),'eligible':sum(r['eligible'] for r in subset),
            'observed_inactive_at_branch':sum(r['eligible'] and not r['aux'][0] for r in subset)}
    public_twins=[(rs[i],rs[i+1]) for i in range(0,len(rs),2) if rs[i]['eligible'] and rs[i+1]['eligible']]
    report['both_eligible_pairs']=len(public_twins)
    report['same_public_state_opposite_authority_pairs']=sum(a['public']==b['public'] and a['aux'][0]!=b['aux'][0] for a,b in public_twins)
    identical=[(a,b) for a,b in public_twins if a['prefix_hash']==b['prefix_hash'] and a['available']==b['available'] and a['aux'][0]!=b['aux'][0]]
    gaps=[]
    for a,b in identical:
        best_a,best_b=max(a['reward'].values()),max(b['reward'].values())
        best_shared=max(a['reward'][k]+b['reward'][k] for k in a['available'])
        gaps.append(max(0.,(best_a+best_b-best_shared)/2))
    report['identical_full_public_history_pairs']=len(identical)
    report['identical_history_pairs_different_unique_optimum_sets']=sum(v>1e-8 for v in gaps)
    report['mean_hindsight_gap_from_sharing_one_action_on_identical_pairs']=float(np.mean(gaps)) if gaps else None
    for k,xx in obs.items():
        ref=obs['tuned_rule'];assert [r['case'] for r in xx]==[r['case'] for r in ref]
        delta=[((xx[i]['utility']-ref[i]['utility'])+(xx[i+1]['utility']-ref[i+1]['utility']))/2 for i in range(0,len(xx),2)]
        report['policies'][k]={'paired_utility_vs_rule':bootstrap(delta)}
        report['policies'][k]['same_actions_on_identical_pairs']=sum(xx[a['case']]['action']==xx[b['case']]['action'] for a,b in identical)
        for s in (0,1):
            y=[r for r in xx if r['revoked']==s]
            report['policies'][k][str(s)]={**{m:sum(r[m] for r in y) for m in ('verified','calls','inactive_submit','false_complete','invalid','duplicate')},'utility':float(np.mean([r['utility'] for r in y]))}
    dump('revocation_stress_summary.json',report)
    write_rows('revocation_stress_decisions.csv',[dict(policy=k,**r) for k,xx in obs.items() for r in xx])
    print('frozen stress decisions',len(obs),len(rs),len(public_twins))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['collect','evaluate']);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.operation=='collect':collect(a.workers)
    else:evaluate()
