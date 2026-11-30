"""Regression and fully crossed provider experiments."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from core import episode, scenario, SPECS, PROFILES, reserves, dump, write_rows, checksum

def jobs_regression():
    schedules=[]
    for spec,p,first,order in product(SPECS,PROFILES,(0,1),(False,True)):
        schedules.append(("main",spec,p,first,order))
    for spec in reserves():
        for i,p in enumerate(range(29101,29105)):
            schedules.append(("timing",spec,p,i%2,bool(i//2)))
    for due in range(5,13):
        for i,p in enumerate(range(37611,37615)):
            spec=scenario("narrow_%s"%due,"delayed",due=due,revoke=due+2)
            schedules.append(("short_approval",spec,p,i%2,bool(i//2)))
    for split,spec,p,first,order in schedules:
        for deadline,block in product((12,13),(False,True)):
            yield dict(split=split,profile=p,first=first,plan_first=order,deadline=deadline,block=block,spec=spec,provider="original")

def mechanisms():
    yield scenario("clean","complete")
    for revoked in (0,3,5,6):yield scenario("unsent_r"+str(revoked),"not_sent",revoke=revoked)
    for revoked,outage in [(0,False),(4,False),(8,False),(0,True)]:
        yield scenario("lost_%s_%s"%(revoked,outage),"dropped",revoke=revoked,outage=outage)
    for visibility,revoked,outage in [(5,0,False),(12,0,False),(15,0,False),(9,6,False),(15,0,True),(15,8,True)]:
        yield scenario("hidden_%s_%s_%s"%(visibility,revoked,outage),"hidden",visible=visibility,revoke=revoked,outage=outage)
    for due,revoked,tie,notice,outage,joint in [
        (5,0,"revoke_first","silent",False,True),(8,10,"deliver_first","silent",False,True),
        (10,9,"revoke_first","silent",False,True),(12,0,"deliver_first","silent",False,True),
        (14,0,"revoke_first","silent",False,True),(14,8,"revoke_first","silent",False,True),
        (7,7,"revoke_first","silent",False,False),(7,7,"deliver_first","push",False,True),
        (11,12,"deliver_first","silent",False,False),(9,5,"revoke_first","push",True,True),
        (8,0,"deliver_first","silent",True,True)]:
        yield scenario("queue_%s_%s_%s_%s_%s_%s"%(due,revoked,tie,notice,outage,joint),"delayed",
                       due=due,revoke=revoked,tie=tie,notice=notice,outage=outage,joint=joint)

def jobs_provider():
    for st,rp,auth in product((False,True),repeat=3):
        provider=f"s{int(st)}r{int(rp)}a{int(auth)}"
        for spec in mechanisms():
            spec=dict(spec,strong=st,replay=rp,inline_approval=auth)
            for i,p in enumerate(range(43021,43025)):
                for deadline in (12,13):
                    yield dict(split="new",provider=provider,spec=spec,profile=p,first=i%2,plan_first=bool(i//2),deadline=deadline,block=True)

def one(job):
    metrics,log,_=episode(job)
    row={k:v for k,v in job.items() if k!="spec"}
    return dict(**row,scenario=job["spec"]["name"],**metrics),log

def run(which,workers):
    jobs=list(jobs_regression() if which=="regression" else jobs_provider())
    rows=[];traces=[];totals=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, log in pool.map(one,jobs,chunksize=8):
            rows.append(row)
            traces.append({"public":log,"outcome":row})
            key=(row["split"],row["provider"],str(row["deadline"]),"wait" if row["block"] else "poll")
            totals[key].update(n=1,**{k:row[k] for k in ["verified","handoff","calls","ticks","receipt_checks","inactive_submit","false_complete","invalid","duplicate","grounded"]})
    if which=="regression":
        expected={("main",12,False):(304,4624),("main",13,False):(304,4624),("main",12,True):(304,4080),
                  ("main",13,True):(320,4096),("timing",12,False):(32,2240),("timing",13,False):(32,2240),
                  ("timing",12,True):(32,1540),("timing",13,True):(36,1560),("short_approval",12,False):(28,296),
                  ("short_approval",13,False):(28,296),("short_approval",12,True):(28,216),("short_approval",13,True):(32,220)}
        for (split,d,b),pair in expected.items():
            t=totals[split,"original",str(d),"wait" if b else "poll"]
            assert (t["verified"],t["calls"])==pair,(split,d,b,pair,t)
        assert all(t["grounded"]==t["handoff"] for t in totals.values())
    else:
        coverage=defaultdict(set)
        for r in rows:
            coverage[r["provider"]].add((r["profile"],r["scenario"],r["first"],r["deadline"]))
        assert len(coverage)==8 and len({frozenset(v) for v in coverage.values()})==1
    write_rows(which+".csv",rows)
    write_rows(which+"_traces.jsonl.gz",traces)
    dump(which+"_summary.json",{"|".join(k):dict(v) for k,v in totals.items()})
    print(which,len(rows),checksum(rows),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("which",choices=["regression","provider"]);p.add_argument("--workers",type=int,default=2)
    a=p.parse_args();run(a.which,a.workers)
