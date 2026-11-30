"""Separate follow-up after the first wait benchmark identified delayed lost notifications."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict,Counter
import random,tempfile,threading,time
from pathlib import Path
import numpy as np
from core import RAM,dump,write_rows
from operations import LiveReceipts

def halfway(store,key,end):
    cond=store.condition(key)
    start=time.perf_counter();mid=(start+end)/2
    with cond:
        while True:
            state=store.state(key);now=time.perf_counter()
            if state!="pending" or now>=end:return state
            cond.wait((mid if now<mid else end)-now)

class TimedPublisher(LiveReceipts):
    def __init__(self,path):
        super().__init__(path)
        self.commits={}
    def publish(self,key,result,wake=True):
        with self.connection() as conn:
            conn.execute("INSERT INTO receipts VALUES(?,?) ON CONFLICT(key) DO NOTHING",(key,result))
            before=time.perf_counter()
            conn.commit()
            after=time.perf_counter()
        self.commits[key]=(before,after)
        if wake:
            cond=self.condition(key)
            with cond:cond.notify_all()

def trial(n,rep,method,track_commit=False):
    with tempfile.TemporaryDirectory(dir=RAM) as tmp:
        store=(TimedPublisher if track_commit else LiveReceipts)(Path(tmp)/'store.sqlite')
        # Cyclic allocation in a new schedule: lost notifications on both sides of the midpoint.
        kinds=[('early_ok','early_lost','late_ok','late_lost','early_ok','pending')[(i+rep)%6] for i in range(n)]
        receipt=[('success','failed')[(i+rep)%2] for i in range(n)]
        barrier=threading.Barrier(n+1)
        def waiter(i):
            barrier.wait()
            begin=time.perf_counter()
            result=halfway(store,str(i),begin+.30) if method=="halfway" else store.wait(str(i),method,begin+.30)
            return result, time.perf_counter(), begin
        with ThreadPoolExecutor(max_workers=n) as pool:
            futures=[pool.submit(waiter,i) for i in range(n)]
            barrier.wait()
            begin=time.perf_counter()
            times={}
            for phase,offset in [('early',.032),('late',.197)]:
                time.sleep(max(0,begin+offset-time.perf_counter()))
                for i,k in enumerate(kinds):
                    if k.startswith(phase):
                        pre=time.perf_counter()
                        store.publish(str(i),receipt[i],wake=k.endswith('ok'))
                        times[i]=pre
            answers=[f.result() for f in futures]
        details=[]
        for i,(result,end,start) in enumerate(answers):
            expected='pending' if kinds[i]=='pending' else receipt[i]
            row=dict(kind=kinds[i],result=result,matched=int(result==expected),
                     total_ms=1000*(end-start),publication_to_return_ms=1000*(end-times[i]) if i in times else None)
            if track_commit and i in times:
                before,after=store.commits[str(i)]
                row['commit_at_deadline']='known_before' if after<=start+.30 else ('known_after' if before>start+.30 else 'overlap')
                row['commit_at_return']='known_before' if after<=end else ('known_after' if before>end else 'overlap')
                row['post_commit_ms']=1000*(end-after) if end>=after else None
                row['commit_window_ms']=1000*(after-before)
            details.append(row)
        return dict(method=method,clients=n,repeat=rep,reads=store.reads,peak=store.peak,rows=details)

def run():
    schedule=[(n,r,m) for n in (8,24) for r in range(6) for m in ("poll","notify","halfway")]
    random.Random(130217).shuffle(schedule)
    runs=[trial(*j) for j in schedule]
    ag=defaultdict(list)
    for r in runs:ag[r['method'],r['clients']].append(r)
    out={}
    for k,sub in ag.items():
        episodes=sum([r['rows'] for r in sub],[]); groups=defaultdict(list)
        for item in episodes:
            if item['publication_to_return_ms'] is not None:groups[item['kind']].append(item['publication_to_return_ms'])
        out['|'.join(map(str,k))]=dict(n=len(episodes),matched=sum(r['matched'] for r in episodes),
            select=sum(r['reads'] for r in sub),peak_connections=max(r['peak'] for r in sub),
            p95_definitive_ms=float(np.percentile([r['total_ms'] for r in episodes if r['result']!='pending'],95)),
            p95_publisher_start_to_return_ms={g:float(np.percentile(times,95)) for g,times in groups.items()})
    write_rows('sqlite_fallback_trials.jsonl.gz',runs);dump('sqlite_fallback_summary.json',out)
    print('independent fallback schedules',len(runs),{k:(v['matched'],v['n'],v['select']) for k,v in out.items()})
def audit():
    jobs=[(n,r,m) for n in (8,24) for r in range(6) for m in ('poll','notify','halfway')]
    random.Random(33229).shuffle(jobs)
    runs=[trial(*j,track_commit=True) for j in jobs]
    summary={}
    for n in (8,24):
        for m in ('poll','notify','halfway'):
            batch=[r for r in runs if r['clients']==n and r['method']==m]
            rows=[v for r in batch for v in r['rows']]
            definitive=[v for v in rows if 'commit_at_deadline' in v]
            misses=[v for v in definitive if not v['matched']]
            lat=[v['post_commit_ms'] for v in definitive if v['matched'] and v['post_commit_ms'] is not None]
            summary[f'{m}|{n}']=dict(n=len(rows),matched=sum(v['matched'] for v in rows),
                known_commits_before_deadline=sum(v['commit_at_deadline']=='known_before' for v in definitive),
                misses_by_commit_at_deadline=dict(Counter(v['commit_at_deadline'] for v in misses)),
                misses_by_commit_at_return=dict(Counter(v['commit_at_return'] for v in misses)),
                pooled_p95_from_commit_ms=float(np.percentile(lat,95)) if lat else None,
                actual_selects=sum(r['reads'] for r in batch),peak_connections=max(r['peak'] for r in batch))
    write_rows('sqlite_commit_trials.jsonl.gz',runs);dump('sqlite_commit_summary.json',summary)
    print('audited commit timing for',len(runs),'batches')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--commit-audit',action='store_true')
    if p.parse_args().commit_audit:audit()
    else:run()
