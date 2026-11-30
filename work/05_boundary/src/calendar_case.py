"""Construct an ordered, simulated calendar service and its public action log."""
from dataclasses import dataclass, field
from pathlib import Path
from public import Records
from workflow import OrderedService, dispatch
from g1.scenarios import make_case

def cfg(pi,fi):
    k=(pi+fi)%4
    return {'approval_first':k%2==0,'fault':1+k//2,'order':'forward' if k in (0,3) else 'reverse'}

def intake(goal,cfg):
    q=[{'op':'plan'},{'op':'events','ids':goal['ids']}];return q if cfg['approval_first'] else q[::-1]

def service(path,c,opts):
    s=OrderedService(path,c);s._trigger_at=opts['fault'];return s

@dataclass
class Run:
    db:Path
    case:object
    cfg:dict
    arm:str
    svc:object
    rec:Records
    log:list=field(default_factory=list)
    decisions:list=field(default_factory=list)
    terminal:object=None
    def send(self,q):
        e={'request':q,'response':dispatch(self.svc,q)}
        self.log.append(e);self.rec.observe(e)

def start(folder,p,fam,opts,a,stable=False):
    c=make_case(p,fam);db=folder/f'{p}-{fam}-{a}.sqlite'
    r=Run(db,c,opts,a,service(db,c,opts),Records(c.goal,stable))
    for q in intake(c.goal,opts):r.send(q)
    return r
