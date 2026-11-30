"""Recorded public features, guarded actions, and replay inputs."""
import gzip
import hashlib
import json
from pathlib import Path
from calendar_case import cfg, service, start
from g1.scenarios import FAMILIES, make_case
from public import Facts, Records, handoff, project, proof, rule
from workflow import bind, dispatch
from first_success_verifier import verify

RESULTS = Path(__file__).resolve().parents[1] / "inputs"

def read_json(name):
    path=RESULTS/name
    if path.suffix=='.gz':
        with gzip.open(path,'rt') as stream:return json.load(stream)
    return json.loads(path.read_text())

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def rel_features(f,t):
    out={'approval':f.phase,'has_revision':bool(f.revision),'lookup':f.lookup,
         'distinct_commands':bool(f.items[0].key and f.items[1].key and f.items[0].key!=f.items[1].key)}
    for tag,i in zip(('first','second'),f.items):
        a,b=i.first_success,i.last_read
        when='missing_both' if not (a or b) else 'no_confirmation' if not a else 'no_read' if not b else 'after' if b>a else 'before' if b<a else 'same_step'
        fields={'command_present':bool(i.key),'outcome':i.outcome,'observed':bool(b),'read_vs_confirmation':when,'target_match':i.match,'receipt_queries':min(i.queries,2)}
        out.update({tag+'.'+k:v for k,v in fields.items()})
    return out

def raw_features(f,t):
    d={'approval':f.phase,'revision':f.revision,'lookup':f.lookup,'used':t}
    for tag,i in zip(('first','second'),f.items):
        d.update({tag+'.'+k:v for k,v in i.__dict__.items()})
    return d

def feature_key(g):return json.dumps(g,sort_keys=True,separators=(',',':'))

def guarded(f,t,a):
    if a=='I' and not proof(f,t):return rule(f,t),'completion_without_proof'
    if a=='J' and not handoff(f):return rule(f,t),'handoff_without_public_reason'
    if a in 'DEF':
        targets=f.items if a=='D' else [f.items[a=='F']]
        valid=(f.phase=='active' and f.revision>0 and all(i.outcome!='unknown' for i in f.items)
               and all(0<i.last_read<=t and i.match=='no' and (not i.first_success or i.last_read>i.first_success) for i in targets))
        if not valid:return rule(f,t),'write_without_prerequisites'
    return a,None

def advance(r,a):
    raw=r.rec.view()
    if a in ('1','2'):
        q={'op':'events','ids':[r.case.goal['ids'][int(a)-1]]}
    else:q=bind(a,r.case.goal,r.rec.bindings(raw))
    r.send(q)
