import csv,gzip,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import g1_directions_await_audit as W
import g1_direction_latest_api as A
from g1_improvement_direction_audit import I,specs,scenario,scoring
I.FinalService=A.WithObservedFinal;I.next_request=A.observed_policy
audit=W.audited_end
capture={}
def previous(s,path,initial,case,spec,log,terminal,limit):
    capture.update(reason=terminal.get('why',terminal['op']),public_hash=scoring.digest(log),
                   stop_hash=scoring.digest(scoring.snapshot(path)))
    val=audit(s,path,initial,case,spec,log,terminal,limit)
    capture['settled_hash']=scoring.digest(scoring.snapshot(path))
    return val
W.audited_end=previous
def check(row):
    name=row['scenario']
    if row['split']=='short_approval':
        due=int(name.split('_')[-1]);spec=scenario('revocation_two_after_%02d'%due,'delayed',due=due,revoke=due+2)
    else:spec=specs[name]
    args=(row['split'],spec,int(row['profile']),int(row['first']),row['plan_first']=='True')
    out=W.run(args,int(row['deadline']),row['block']=='True')
    compare=dict(verified=out['valid'],calls=out['calls'],ticks=out['clock'],handoff=out['handoff'],
                 receipt_checks=out['backend_lookups'],inactive_submit=out['revoked_submits'],**capture)
    for k,v in compare.items():assert row[k]==str(v),(row['split'],name,k,v,row[k])
    return {**{k:row[k] for k in ('split','scenario','profile','first','plan_first','deadline','block')},**compare}
if __name__=='__main__':
    folder=Path(__file__).resolve().parents[2]
    with (folder/'results/regression.csv').open() as f:rows=list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=2) as p:checked=list(p.map(check,rows,chunksize=7))
    with gzip.open(folder/'inputs/reference_outcomes.csv.gz','rt',newline='') as f:
        frozen=list(csv.DictReader(f))
    assert len(checked)==len(frozen) and all(all(str(v)==prior[k] for k,v in row.items()) for row,prior in zip(checked,frozen))
    print('independent prior comparison',len(checked),dict(Counter(r['split'] for r in checked)))
