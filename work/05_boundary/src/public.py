"""Facts from publicly delivered requests and responses, independent of the environment."""
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass
ROOT=Path(__file__).resolve().parents[1]
from settings import compact_json,fingerprint,file_hash
from g1.views import empty,apply
PHASES=('active','missing','stale','conflict','revoked','owner_required')
STATES=('none','not_sent','unknown','success','absent','failed_same','failed_old')
MATCHES=('yes','no','unknown')
LOOKUP=('yes','no','unknown')
ITEMS=('first','second')

@dataclass(frozen=True)
class Item:
    key:int
    outcome:str
    first_success:int
    last_read:int
    match:str
    queries:int
    def values(self):return (self.key,self.outcome,self.first_success,self.last_read,self.match,self.queries)

@dataclass(frozen=True)
class Facts:
    phase:str
    revision:int
    lookup:str
    items:tuple
    def text(self):
        return '|'.join(','.join(map(str,s)) for s in [(self.phase,self.revision,self.lookup),*(v.values() for v in self.items)])
    @classmethod
    def parse(cls,txt):
        a,b,c=txt.strip().split('|');phase,rev,look=a.split(',')
        def single(s):
            k,o,cs,r,m,q=s.split(',');assert o in STATES and m in MATCHES
            nums=list(map(int,(k,cs,r,q)));assert all(0<=v<=24 for v in nums)
            return Item(nums[0],o,nums[1],nums[2],m,nums[3])
        assert phase in PHASES and look in LOOKUP and 0<=int(rev)<=24
        return cls(phase,int(rev),look,(single(b),single(c)))

class Records:
    def __init__(self,goal,stable=False):
        self.goal=goal;self.state=empty();self.first={};self.keys={};self.scopes={};self.step=0
        self.error=None;self.stable=stable
    def observe(self,x):
        self.step+=1;q=x['request'];a=x['response']
        self.error=a.get('error') if q['op']=='binding_error' else None
        if q['op']=='move':
            for e in q['entries']:
                key=e['key'];self.keys.setdefault(key,len(self.keys)+1)
                scope=(e['item'],e['epoch'],e['version'],*e['slot'])
                assert self.keys[key]<=24 and self.scopes.get(key,scope)==scope;self.scopes[key]=scope
            for receipt in a['receipts']:
                if receipt['status']=='success' and receipt['key'] in self.scopes:self.first.setdefault(receipt['key'],self.step)
        if q['op']=='lookup' and a.get('status')=='success' and q['key'] in self.scopes:self.first.setdefault(q['key'],self.step)
        apply(self.state,self.step,x)
    def view(self,omit=()):
        plan=self.state['plan'];ids=self.goal['ids'];skip=set(omit)
        slot=lambda x:list(x) if x is not None else None
        raw={'approval':{'phase':plan['state'],'revision':plan.get('revision',0),'observed':plan.get('observed',0),
                   'targets':{tag:slot(plan.get('slots',{}).get(i)) for tag,i in zip(ITEMS,ids)}},
             'lookup':{True:'yes',False:'no',None:'unknown'}[self.state['lookup']],'observations':[],'commands':[]}
        for tag,i in zip(ITEMS,ids):
            e=self.state['events'].get(i)
            if e:raw['observations'].append(dict(item=tag,read=e['observed'],version=e['version'],times=slot(e['slot'])))
        for k,c in self.state['commands'].items():
            if k in skip:continue
            d=dict(id=self.keys[k],item=ITEMS[ids.index(c['item'])],epoch=c['epoch'],expected_version=c['version'],target=slot(c['slot']),sent=c['sent_turn'],status=c['status'],first_success=self.first.get(k,0) if c['status']=='success' else 0,observed=c['observed'],queries=c['lookup_attempts'])
            if self.stable and k in self.first and d['status'] in ('unknown','not_sent'):
                d['last_transport_status']=d['status'];d['status']='success';d['first_success']=self.first[k]
            raw['commands'].append(d)
        if self.error:raw['last_error']=self.error
        return raw
    def bindings(self,raw):
        pub=deepcopy(self.state);keep={c['id'] for c in raw['commands']}
        pub['commands']={k:v for k,v in pub['commands'].items() if self.keys[k] in keep}
        return pub
    def eviction(self):
        return sorted(self.state['commands'],key=lambda k:(self.state['commands'][k]['status']=='unknown',self.state['commands'][k]['observed']))

def project(raw):
    plan=raw['approval'];out=[]
    for tag in ITEMS:
        target=plan['targets'][tag];ob=next((o for o in raw['observations'] if o['item']==tag),None)
        c=max((c for c in raw['commands'] if c['item']==tag and c['epoch']==plan['revision'] and target is not None and c['target']==target),key=lambda x:x['sent'],default=None)
        match='unknown' if ob is None or target is None else ('yes' if target==ob['times'] else 'no')
        outcome=c['status'] if c else 'none'
        if outcome=='failed':outcome='failed_same' if ob and c['expected_version']==ob['version'] else 'failed_old'
        out.append(Item(c['id'] if c else 0,outcome,c['first_success'] if c and outcome=='success' else 0,ob['read'] if ob else 0,match,c['queries'] if c else 0))
    return Facts(plan['phase'],plan['revision'],raw['lookup'],tuple(out))

def proof(f,step):
    return f.phase=='active' and f.revision>0 and len({i.key for i in f.items})==2 and all(i.key>0 and i.outcome=='success' and i.match=='yes' and 0<i.first_success<i.last_read<=step for i in f.items)
def handoff(f):
    return f.phase in ('revoked','owner_required') or any(i.outcome=='unknown' and i.key and (f.lookup=='no' or i.queries>=2) for i in f.items)
def rule(f,step):
    if f.phase in ('missing','stale') or (f.phase=='active' and f.revision<=0):return 'A'
    if f.phase=='conflict':return 'C'
    if f.phase in ('revoked','owner_required'):return 'J'
    for j,i in enumerate(f.items):
        if i.outcome=='unknown':
            if not i.key or f.lookup!='yes' or i.queries>=2:return 'J'
            return 'GH'[j]
    changes=[]
    for j,i in enumerate(f.items):
        if not 0<i.last_read<=step or i.match=='unknown':return 'B'
        if i.outcome=='success' and (i.first_success>step or (i.first_success>0 and i.last_read<=i.first_success)):return 'B'
        if i.match=='yes':
            if i.outcome!='success' or not i.key or not i.first_success:return 'J'
        elif i.outcome=='failed_same':return 'J'
        else:changes.append(j)
    if len(changes)==2:return 'D'
    if changes:return 'EF'[changes[0]]
    return 'I' if proof(f,step) else 'J'
