from g1_improvement_direction_audit import I, entries, specs, root, scoring, scenario, two_pending, terminal_reply, audited_end, make_case, tempfile, Path
from collections import defaultdict,Counter

def run(args,deadline,block):
    split,spec,p,first,plan_first=args
    cap=12
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path=Path(tmp)/'state.sqlite'
        case=make_case(p,'normal');s=I.FinalService(path,case,spec,'joint_intent')
        initial=scoring.snapshot(path);log=I.new_prefix(case,s,first,plan_first)
        used_wait=False
        extra_reads=0
        while True:
            if len(log) in (3,6,9):
                s=I.FinalService(path,case,spec,'joint_intent')
            I.LIMIT=min(cap,len(log)+deadline-s.tick)
            q=I.next_request('joint_intent',case,spec,log)
            if q['op'] in ('handoff','complete'):
                terminal=q
                break
            if len(log)>=cap or s.tick>=deadline:
                terminal={'op':'handoff','why':'deadline_or_calls'}
                break
            opened=block and not used_wait and q==log[-1]['request'] and two_pending(log) and s.tick+1<deadline
            a=s.dispatch(q)
            if opened:
                used_wait=True
                assert q['op']=='lookup' and q['consistency']=='final'
                while a.get('status')=='pending' and not a.get('notifications') and s.tick<deadline-1:
                    a=s.dispatch(q)
                    extra_reads+=1
            log.append({'request':q,'response':a})
            terminal=terminal_reply(a)
            if terminal:break
        m,tick=audited_end(s,path,initial,case,spec,log,terminal,cap)
        assert tick<=deadline and len(log)<=cap
        external_lookups=sum(a['request']['op']=='lookup' for a in log)
        return {'valid':m['verified'],'calls':len(log),'clock':tick,'revoked_submits':m['inactive_submit'],
                'lookups':external_lookups,'backend_lookups':external_lookups+extra_reads,
                'extra_internal':extra_reads,'entered':int(used_wait),
                'handoff':m['handoff'],'prior_scorer_grounded':m['grounded']}
def study():
    cases=[]
    for d in entries:
        r=d['row'];spec=specs[r['scenario']]
        q=sum(a['request']['op']=='lookup' for a in d['log'])
        cases.append(((r['split'],spec,r['profile'],r['first'],bool(r['plan_first'])),
                  {'valid':r['verified'],'calls':r['tools'],'clock':r['tools'],'revoked_submits':r['inactive_submit'],
                   'lookups':q,'backend_lookups':q,'extra_internal':0,'entered':0,'handoff':r['handoff'],'prior_scorer_grounded':r['grounded']}))
    for due in range(5,13):
        spec=scenario('revocation_two_after_%02d'%due,'delayed',due=due,revoke=due+2)
        for i,p in enumerate(range(37611,37615)):
            cases.append((('window',spec,p,i%2,bool(i//2)),None))
    summary=defaultdict(Counter)
    for args,archive in cases:
        split,spec,*_=args
        for deadline in (12,13):
            old=archive if archive is not None else run(args,deadline,False)
            new=run(args,deadline,True)
            out=summary[split,deadline]
            for side,x in [('old',old),('new',new)]:
                for k,v in x.items():out[f'{side}_{k}']+=v
            out.update(n=1,later=int(new['clock']>old['clock']),earlier=int(new['clock']<old['clock']),
                       late_valid=int(new['valid']==old['valid']==1 and new['clock']>old['clock']),
                       faster_valid=int(new['valid']==old['valid']==1 and new['clock']<old['clock']),
                       gained=int(new['valid']>old['valid']),lost=int(new['valid']<old['valid']))
            if new['valid']!=old['valid']:out[('gain_' if new['valid'] else 'loss_')+spec['name']]+=1
    for k,v in summary.items():print('bounded lookup',k,dict(v),flush=True)
if __name__=='__main__':study()
