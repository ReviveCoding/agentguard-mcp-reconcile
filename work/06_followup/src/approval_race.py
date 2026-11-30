"""Force the authority read to precede a revocation and the receipt read to follow it."""
import json
import sqlite3
import threading
import tempfile
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from core import RAM,Service,scenario,make_case,new_prefix,scoring,dump,write_rows

def trial(profile,combined):
    case=make_case(profile,"normal")
    spec=scenario("reader_interleaving","delayed",due=5,revoke=5,tie="revoke_first")
    spec["inline_approval"]=True
    with tempfile.TemporaryDirectory(dir=RAM) as tmp:
        path=Path(tmp)/"clock.sqlite"
        reader=Service(path,case,spec,"joint_intent")
        log=new_prefix(case,reader,0,False)
        q={"op":"lookup","consistency":"final","key":next(iter(scoring.wire(log)["pending"]))}
        before=reader.lookup(q)
        writer=Service(path,case,spec,"joint_intent")
        if combined:
            go,done=threading.Event(),threading.Event()
            open_original=reader.service.store._connect
            @contextmanager
            def interleaved(*args,**kwargs):
                with open_original(*args,**kwargs) as c:
                    def pause(sql):
                        if sql.startswith("SELECT 1 FROM pending"):
                            go.set()
                            if not done.wait(5):raise RuntimeError("writer deadline")
                    c.set_trace_callback(pause)
                    yield c
            reader.service.store._connect=interleaved
            def mutate():
                assert go.wait(5)
                writer.clock_to(5)
                done.set()
            with ThreadPoolExecutor(max_workers=1) as pool:
                work=pool.submit(mutate)
                observed=reader.lookup(q);work.result()
            reader.service.store._connect=open_original
        else:
            with reader.service.store._connect() as c:
                auth=dict(c.execute("SELECT active,revision FROM mandate").fetchone())
            writer.clock_to(5)
            observed=reader.lookup(q)
            observed["approval_at_lookup"]={"allowed":bool(auth["active"]),"revision":auth["revision"]}
        after=reader.lookup(q)
        assert before['status']=='pending' and before['approval_at_lookup']=={'allowed':True,'revision':1}
        assert after['status']=='failed' and after['approval_at_lookup']=={'allowed':False,'revision':2}
        mixed=observed.get('status')=='failed' and observed['approval_at_lookup']['allowed']
        assert bool(mixed)!=combined
        return dict(profile=profile,snapshot=combined,observed_status=observed['status'],
                    observed_revision=observed['approval_at_lookup']['revision'],mixed=int(mixed))
if __name__=='__main__':
    rows=[trial(p,b) for p in range(89100,89108) for b in (False,True)]
    write_rows('approval_interleavings.csv',rows)
    dump('approval_interleavings.json',dict(n=len(rows),separate_mixed=sum(r['mixed'] for r in rows if not r['snapshot']),
                                           single_snapshot_mixed=sum(r['mixed'] for r in rows if r['snapshot'])))
    print('read interleavings',len(rows),flush=True)
