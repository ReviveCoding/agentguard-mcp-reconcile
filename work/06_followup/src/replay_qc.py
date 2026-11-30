"""Re-run action alternatives and deployed test choices in fresh native databases."""
import argparse
import csv
import gzip
import json
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from core import episode,RESULTS,dump
from branches import casebook,roll,Choice
from learning import rows

def check_branches(workers):
    old=rows()
    with gzip.open(RESULTS/'action_traces.jsonl.gz','rt') as f:
        traces=defaultdict(dict)
        for line in f:
            rec=json.loads(line);traces[rec['split'],rec['case']][rec['action']]=rec['wire']
    jobs=[j for s in ('train','dev','test') for j in casebook(s)]
    n=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (r,public),ref in zip(pool.map(roll,jobs,chunksize=4),old,strict=True):
            assert r==ref
            key=(r['split'],r['case'])
            for t in public:
                assert t['wire']==traces[key][t['action']];n+=1
    dump('action_replay_qc.json',dict(cases=len(jobs),public_wires_compared=n,identical=True))
    print('independent action replays',len(jobs),n,flush=True)

def rerun(input):
    job,action,expected=input
    op=None if action=='native' else Choice(action)
    got,log,d=episode(job,op)
    assert got==expected
    return dict(case=job['case'],action=action,verified=got['verified'],public_hash=got['public_hash'],
                stop_hash=got['stop_hash'],settled_hash=got['settled_hash'])

def deployed(workers):
    references={r['case']:r for r in rows() if r['split']=='test'}
    jobs={j['case']:j for j in casebook('test')}
    with (RESULTS/'policy_actual_actions.csv').open() as f:
        decisions=list(csv.DictReader(f))
    targets=sorted({(int(r['case']),r['executed']) for r in decisions})
    args=[(jobs[i],a,references[i]['native'] if a=='native' else references[i]['alternatives'][a]) for i,a in targets]
    with ProcessPoolExecutor(max_workers=workers) as pool:audited=list(pool.map(rerun,args,chunksize=5))
    assert len({r['case'] for r in audited})==240
    dump('deployed_replay_qc.json',dict(policies=len({r['policy'] for r in decisions}),case_policy_decisions=len(decisions),
        unique_case_actions_reexecuted=len(audited),complete_matches=len(audited),coverage=len(jobs)))
    print('deployed choices audited',len(audited),len(decisions),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('which',choices=['branches','deployed']);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.which=='branches':check_branches(a.workers)
    else:deployed(a.workers)
