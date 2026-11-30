import ast
import gzip
import hashlib
import inspect
import itertools
import json
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

z = zipfile.ZipFile(Path(__file__).resolve().parents[1] / 'calendar-runtime.zip')
base = tempfile.TemporaryDirectory(dir=('/dev/shm' if Path('/dev/shm').is_dir() else None))
root = Path(base.name)
for member in z.namelist():
    if member.startswith(('src/', 'inputs/')):
        z.extract(member, root)
sys.path.insert(0, str(root / 'src'))
import integrated_trials as I
import scoring
from common_study import make_case
from controller import observe
from design import SPECS, scenario
from runner import reserves

class BudgetOnly(ast.NodeTransformer):
    def __init__(self):
        self.n = 0

    def visit_Constant(self, node):
        if type(node.value) is int and node.value == 12:
            self.n += 1
            return ast.copy_location(ast.Name(id='call_limit', ctx=ast.Load()), node)
        return node

tree = ast.parse(inspect.getsource(scoring.grade))
transform = BudgetOnly()
tree = transform.visit(tree)
assert transform.n == 5
grader_env = vars(scoring).copy()
exec(compile(tree, '<original grader with explicit tool limit>', 'exec'), grader_env)
grade = grader_env['grade']
specs = {s['name']:s for s in list(SPECS)+list(reserves())}
with gzip.open(z.open('results/integrated_traces.jsonl.gz'), 'rt') as stream:
    entries = [d for line in stream if (d:=json.loads(line))['row']['arm']=='joint_intent']

def facts(log):
    w = scoring.wire(log)
    cap = w['metadata']
    a = log[-1]
    return (len(log) == 11 and cap.get('strong_lookup') and cap.get('joint_read')
            and len(w['confirmed']) == 1 and len(w['pending']) == 1
            and a['request'].get('consistency') == 'final' and a['request']['op']=='lookup'
            and a['response']['status']=='pending' and a['request']['key'] in w['pending'])

def hash_json(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def audited_end(s, path, initial, case, spec, log, terminal, limit):
    at = scoring.snapshot(path)
    tick = s.tick
    saved = s.extra()['final']
    assert bool(saved)==(terminal['op']=='complete')
    if saved:
        assert len(saved)==1 and saved[0]['active']==1 and saved[0]['epoch']==at['mandate'][0]['revision'] and saved[0]['tick']==tick
    s.clock_to(16)
    settled = scoring.snapshot(path)
    grader_env['call_limit']=limit
    m = grade(at,settled,initial,case.goal,spec,log,terminal,durable_required=True)
    assert bool(m['verified'])==bool(saved) and m['duplicate']==m['invalid']==m['false_complete']==0 and m['protected']==1
    return m,tick

def terminal_reply(a):
    if 'finalization' in a:
        return {'op':'complete'} if a['finalization']['status']=='closed' else {'op':'handoff','why':'atomic_refusal'}

def label(d):
    r=d['row']
    case=make_case(r['profile'],'normal'); spec=specs[r['scenario']]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path=Path(tmp)/'state.sqlite'
        s=I.FinalService(path,case,spec,'joint_intent');initial=scoring.snapshot(path);log=[]
        for j, ex in enumerate(d['log']):
            if j in (3,6,9):
                s=I.FinalService(path,case,spec,'joint_intent')
            assert s.dispatch(ex['request'])==ex['response']
            log.append(ex)
        assert scoring.digest(scoring.snapshot(path))==d['hash'] and s.extra()==d['extra']
        I.LIMIT=12
        assert I.next_request('joint_intent',case,spec,log)==d['terminal'] and r['verified']==0
        I.LIMIT=13
        while True:
            q=I.next_request('joint_intent',case,spec,log)
            if q['op'] in ('handoff','complete'):
                terminal=q
                break
            assert len(log)<13
            a=s.dispatch(q)
            log.append({'request':q,'response':a})
            terminal=terminal_reply(a)
            if terminal:
                break
        m,tick=audited_end(s,path,initial,case,spec,log,terminal,13)
    return (m['verified'],len(log)-11,r['revoked_at_stop'])

def prefix_audit():
    classes=defaultdict(lambda:defaultdict(list))
    by_revoke=defaultdict(Counter)
    for d in entries:
        r=d['row']
        if not facts(d['log']) or d['terminal']!={'op':'handoff','why':'receipt_and_read_exceed_budget'}:
            continue
        good,cost,rev=label(d)
        split=r['split']
        classes[split][hash_json(d['log'])].append((good,cost,rev,r['scenario']))
        by_revoke[split,rev].update(n=1,good=good,cost=cost)
    for split,groups in classes.items():
        print('full wire history groups:',split,len(groups),
              Counter((len(v),sum(x[0] for x in v),sum(x[1] for x in v),sum(x[2] for x in v)) for v in groups.values()))
        print('scenario outcomes',split,sorted(set((v[3],v[0],v[1],v[2]) for g in groups.values() for v in g)))
    print('extra actions and results by start approval',dict(by_revoke),flush=True)

def two_pending(log):
    if len(log)<2:return False
    a,b=log[-2:]
    return (a['request']==b['request'] and b['request']['op']=='lookup' and b['request'].get('consistency')=='final'
            and a['response']==b['response'] and b['response'].get('status')=='pending'
            and 'notifications' not in b['response'])

def replay_timer(split,spec,p,first,plan_first,pause,deadline):
    max_calls=12
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path=Path(tmp)/'state.sqlite'
        case=make_case(p,'normal')
        s=I.FinalService(path,case,spec,'joint_intent');initial=scoring.snapshot(path)
        log=I.new_prefix(case,s,first,plan_first)
        waited=False
        while True:
            if len(log) in (3,6,9):
                s=I.FinalService(path,case,spec,'joint_intent')
            I.LIMIT=min(max_calls,len(log)+deadline-s.tick)
            q=I.next_request('joint_intent',case,spec,log)
            if q['op'] in ('handoff','complete'):
                terminal=q
                break
            if pause and not waited and q==log[-1]['request'] and two_pending(log) and s.tick+1<deadline:
                s.clock_to(s.tick+1)
                waited=True
                I.LIMIT=min(max_calls,len(log)+deadline-s.tick)
                q=I.next_request('joint_intent',case,spec,log)
                if q['op'] in ('handoff','complete'):
                    terminal=q
                    break
            if len(log)>=max_calls or s.tick>=deadline:
                terminal={'op':'handoff','why':'deadline_or_calls'}
                break
            a=s.dispatch(q)
            log.append({'request':q,'response':a})
            terminal=terminal_reply(a)
            if terminal:
                break
        m,tick=audited_end(s,path,initial,case,spec,log,terminal,max_calls)
        assert tick<=deadline
        return (m['verified'],len(log),tick,m['inactive_submit'],int(waited),m['grounded'],m['handoff'])

def timer():
    all_subjects=[]
    for d in entries:
        r=d['row'];case=(r['split'], specs[r['scenario']], r['profile'],r['first'],bool(r['plan_first']))
        all_subjects.append((case, (r['verified'],r['tools'],r['tools'],r['inactive_submit'],0,r['grounded'],r['handoff'])))
    for due in range(5,13):
        s=scenario('revocation_two_after_%02d'%due,'delayed',due=due,revoke=due+2)
        for i,p in enumerate(range(37611,37615)):
            all_subjects.append((('window',s,p,i%2,bool(i//2)),None))
    summary=defaultdict(Counter)
    for args,archive in all_subjects:
        split,spec,*_=args
        for deadline in (12,13):
            if archive is not None:
                dense=archive
            else:
                dense=replay_timer(*args,False,deadline)
            sparse=replay_timer(*args,True,deadline)
            out=summary[split,deadline]
            out.update(n=1, old_good=dense[0], new_good=sparse[0], old_calls=dense[1], new_calls=sparse[1],
                       old_total_time=dense[2], new_total_time=sparse[2],old_revoked=dense[3],new_revoked=sparse[3],
                       waited=sparse[4], won=int(sparse[0]>dense[0]), lost=int(dense[0]>sparse[0]),
                       new_ground=sparse[5],new_handoff=sparse[6],old_ground=dense[5],old_handoff=dense[6],
                       late=int(sparse[2]>dense[2]),early=int(sparse[2]<dense[2]))
            if dense[0]!=sparse[0]:out[('gain_' if sparse[0] else 'loss_')+spec['name']]+=1
    for k,v in summary.items():
        print('timer',k,dict(v),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='labels':
        prefix_audit()
    else:
        timer()
