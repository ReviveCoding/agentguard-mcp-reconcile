from g1_directions_await_audit import run
from g1_improvement_direction_audit import I, entries, scoring, specs
from collections import Counter,defaultdict

original_service=I.FinalService
original_policy=I.next_request

class WithObservedFinal(original_service):
    def finalize(self, q):
        with_rows={**q,'op':'events'} if q['op']=='workflow_finalize' else q
        return super().finalize(with_rows)

def observed_policy(arm,case,spec,log):
    q=original_policy(arm,case,spec,log)
    if q.get('op')=='events' and 'receipt_keys' not in q:
        proof=I.receipt_keys(case,log)
        if set(proof)==set(case.goal['ids']) and scoring.wire(log)['metadata'].get('joint_read') is False:
            return {'op':'workflow_finalize','receipt_keys':proof}
    return q

def main():
    totals=defaultdict(Counter)
    for d in entries:
        w=scoring.wire(d['log'])
        if w['metadata']['joint_read']:
            assert d['row']['separate_calls']==0
            continue
        r=d['row'];args=(r['split'], specs[r['scenario']], r['profile'], r['first'], bool(r['plan_first']))
        for D in [12,13]:
            for block in (False,True):
                I.FinalService=original_service;I.next_request=original_policy
                a=run(args,D,block)
                if not block:
                    assert a['calls']==r['tools'] and a['valid']==r['verified']
                I.FinalService=WithObservedFinal;I.next_request=observed_policy
                b=run(args,D,block)
                c=totals[r['split'],D,block]
                for k in a:
                    c[k]+=b[k]-a[k]
                c['n']+=1
                if a['valid']!=b['valid']:
                    c[('gain_' if b['valid'] else 'loss_')+r['scenario']]+=1
    for k,v in totals.items():print('combined API adjustments',k,dict(v))
if __name__=='__main__':main()
