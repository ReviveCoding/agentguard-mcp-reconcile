from pathlib import Path
import json,gzip,csv,statistics,math,sys
from collections import Counter,defaultdict
STAGE = Path(__file__).resolve().parents[1] / 'work' / '06_followup'
P = STAGE / 'results'
def gz(name):
    with gzip.open(P/name,'rt') as f:return [json.loads(l) for l in f]
def table(name):
    with (P/name).open() as f:return list(csv.DictReader(f))
def pct(a,b):return 100*a/b if b else None
R=[r for r in gz('action_outcomes.jsonl.gz') if r['split']=='test']
rule={int(x['case']):x for x in table('policy_actual_actions.csv') if x['policy']=='tuned_rule'}
tr={(r['case'],r['action']):r['wire'] for r in gz('action_traces.jsonl.gz') if r['split']=='test'}
assert len(R)==len(rule)==240
sys.path.insert(0, str(STAGE / 'src'))
from branches import casebook,utility
J={j['case']:j for j in casebook('test')}
reasons=Counter(); eligibility=defaultdict(Counter); reason_info=defaultdict(Counter)
group=defaultdict(Counter); variation=Counter(); gain_by_choice=defaultdict(list); diff_by_reason=Counter()
feasible=Counter(); lost=Counter(); recover=Counter(); stop=defaultdict(Counter); combos=Counter(); proof_cross=Counter(); records=[]
for r in R:
    x=rule[r['case']];a=x['executed'];i=r['case'];j=J[i];s=j['spec'];assert j['deadline']==r['deadline'] and j['profile']==r['profile'] and s['transport']==r['mechanism']
    v=r['alternatives'][a] if r['eligible'] else r['native'];assert (v['verified'],v['calls'])==(int(x['verified']),int(x['calls']))
    why=v['reason']; rev=s['revoke'];t=v['ticks'];d=r['deadline'];when=('never' if not rev else 'after_stop' if rev>t else 'by_stop')
    reasons[why]+=1;eligibility[why][r['eligible']]+=1
    if r['eligible']:
        al=r['alternatives'];win={k for k,vv in al.items() if vv['verified']};usable={k:vv for k,vv in al.items() if vv['verified'] or (vv['handoff'] and vv['grounded'])}
        good={k:utility(vv) for k,vv in usable.items()};best=max(good.values())
        improvement=best-utility(v)
        contenders=[k for k,q in good.items() if math.isclose(q,best,abs_tol=1e-9)]
        proof_cross[(v['verified'],any(al[k]['verified'] for k in contenders),min(al[k]['verified'] for k in contenders))]+=1
        if improvement>1e-8:
            gain_by_choice[why].append(improvement);gain_by_choice['all'].append(improvement);gain_by_choice['mode '+a].append(improvement)
            if not v['verified'] and not win: diff_by_reason[why]+=1
        combos[(bool(win),v['verified'],len(win),a)]+=1
        if not any(z['verified'] for z in al.values()):lost[why]+=1
        if bool(win)!=bool(v['verified']):recover[why]+=1
        if r['public'].get('lookup')==0:feasible['lookup offline']+=1
    for grouping,val in [('reason',why),('deadline',d),('mechanism',r['mechanism']),('auth when stop',when),('contract',(s['strong'],s['replay'],s['inline_approval'])),('elig',r['eligible'])]:
        g=group[grouping,val];g.update(n=1,verified=v['verified'],calls=v['calls'],inactive=v['inactive_submit'],handoff=v['handoff'])
    if not v['verified']:
        for fld,val in [('mechanism',r['mechanism']),('deadline',d),('revoke_by_stop',when),('revoke_by_deadline',('yes' if 0<rev<=d else 'later' if rev>d else 'never')),('lookup down',s['outage']),('live_at_stop',int(not (0<rev<=t))),('elapsed',t),('calls',v['calls']),('end_slack',d-t),('call_slack',12-v['calls']),('strong',s['strong']),('deliv_due',s['due']),('receipt_visible_by_stop',s['visible']<=t),('hidden_delay_drop',s['transport'])]:
            reason_info[why,fld][val]+=1
        if r['eligible']:
            log=tr[i,a]
            ops=tuple(c['request']['op'] for c in log)
            resp=log[-1]['response']
            stop[why,'last op'][ops[-1]]+=1
            stop[why,'last response'][str(resp.get('status') or resp.get('finalization') or resp.get('notifications') or 'other')[:93]]+=1
            stop[why,'last_tool4'][','.join(ops[-4:])]+=1
            stop[why,'checks'][v['receipt_checks']]+=1
    records.append((r,x,v,s))
print('reasons',reasons)
print('eligible by reason',dict(eligibility),'88',lost,'case missed',recover)
for g in ['deadline','mechanism','auth when stop','elig']: print(g,[(a,dict(b)) for (k,a),b in group.items() if k==g])
for w in reasons:
 if w=='complete':continue
 print('REASON',w, {f:dict(reason_info[w,f]) for f in ['mechanism','deadline','revoke_by_stop','revoke_by_deadline','lookup down','end_slack','call_slack','strong']})
 print('TERMINAL',w,{f:dict(stop[w,f]) for f in ['last op','last response','checks']})
print('positive headroom among proof allowable',[(k,len(v),round(sum(v),4),round(statistics.mean(v),5)) for k,v in gain_by_choice.items()])
print('proof improvement on unavoidable among eligible',diff_by_reason,'by proof outcome',proof_cross)
print('inactive after authority',[(r['case'],v['reason'],x['executed'],v['inactive_submit']) for r,x,v,s in records if v['inactive_submit']])
print('decisions', Counter(x['executed'] for x in rule.values()))
