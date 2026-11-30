from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter,defaultdict
from contextlib import closing
import sqlite3,csv,gzip,json,sys
import argparse

parser = argparse.ArgumentParser(description='Replay the 66 existing budget handoffs with one read-only query.')
parser.add_argument('--out', required=True, type=Path, help='New path for the reproduced case records')
args = parser.parse_args()
if args.out.exists():
    parser.error('Choose a new output path to preserve previous results.')
S = Path(__file__).resolve().parents[1] / 'work' / '06_followup'
sys.path.insert(0,str(S/'src'))
import core,branches
P=S/'results'
with gzip.open(P/'action_outcomes.jsonl.gz','rt') as f: cases={r['case']:r for l in f if (r:=json.loads(l))['split']=='test'}
with (P/'policy_actual_actions.csv').open() as f: policy={int(r['case']):r for r in csv.DictReader(f) if r['policy']=='tuned_rule'}
with gzip.open(P/'action_traces.jsonl.gz','rt') as f:
 traces={(r['case'],r['action']):r['wire'] for l in f if (r:=json.loads(l))['split']=='test'}
original_finish=core.finish
items=[]
def state(path, initial, goal, entries):
    ss=core.scoring.snapshot(path)
    audit=core.scoring.audit_state(ss,initial,goal)
    keys=[key for key,args in audit['committed'].items() if args['mandate_revision']==audit['epoch'] and key in entries]
    ids={entries[key]['item'] for key in keys}
    return dict(active=audit['active'],physical=audit['physical'],both=int(ids==set(goal['ids'])),
                protected=audit['protected'],bad=audit['invalid']+audit['duplicate'])
def capture(service,path,initial,case,spec,log,terminal,deadline,internal):
    out=core.scoring.wire(log)
    if terminal.get('why')=='receipt_and_read_exceed_budget':
        keys=list(out['pending']);assert len(keys)==1
        key=keys[0];met=out['metadata']
        assert 1<=deadline-service.tick and len(log)<12
        before=state(path,initial,case.goal,out['entries'])
        with TemporaryDirectory(dir=core.RAM) as td:
            dest=Path(td)/'copy.sqlite'
            with closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True)) as a,closing(sqlite3.connect(dest)) as b:a.backup(b)
            clone=core.Service(dest,case,spec,'joint_intent')
            assert clone.tick==service.tick
            lookup={'op':'lookup','key':key}
            if met.get('strong_lookup'):lookup['consistency']='final'
            reply=clone.dispatch(lookup)
            assert clone.tick==service.tick+1 and clone.tick<=deadline
            after=state(dest,initial,case.goal,out['entries'])
            clone.clock_to(deadline)
            bydeadline=state(dest,initial,case.goal,out['entries'])
        items.append(dict(case=k,baseline_reason=terminal['why'],before=before,after=after,deadline_state=bydeadline,
           public_reply=reply.get('status'),public_revoked=reply.get('approval_at_lookup',{}).get('allowed') is False,
           caps=(spec['strong'],spec['replay'],spec['inline_approval']),outage=spec['outage'],mechanism=spec['transport'],
           last=log[-1]['response'].get('status','other'),tick=service.tick,deadline=deadline,calls=len(log)))
    return original_finish(service,path,initial,case,spec,log,terminal,deadline,internal)
core.finish=capture
for j in branches.casebook('test'):
    k=j['case'];r=cases[k];x=policy[k];act=x['executed']
    v=r['alternatives'][act] if r['eligible'] else r['native']
    if v['reason']!='receipt_and_read_exceed_budget':continue
    m,log,_=core.episode(j,branches.Choice(act) if r['eligible'] else None)
    assert m==v and log==traces[k,act]
assert len(items)==66
print('replayed identical cases',len(items))
for which in ('before','after','deadline_state'):
    print(which,Counter((y[which]['active'],y[which]['physical'],y[which]['both']) for y in items))
def label(y):
 z=y['after']
 if not z['active']:return 'inactive'
 if not(z['physical'] and z['both']):return 'missing current effect'
 assert z['protected'] and not z['bad']
 return 'ready, public success' if y['public_reply']=='success' else 'ready, receipt hidden or unavailable'
bins=Counter(label(y) for y in items);print('one tick diagnostic',bins)
for lab in bins:
    ys=[y for y in items if label(y)==lab]
    for field in ('public_reply','last','mechanism','outage'):print(lab,field,dict(Counter(y[field] for y in ys)))
print('cross with original feasible case',[(r['case'],label(r),r['public_reply']) for r in items if r['case']==36])
print('group coverage',Counter((y['caps'],label(y)) for y in items if label(y)=='ready, public success'))
with args.out.open('x', encoding='utf-8') as stream:
    json.dump(items, stream)
