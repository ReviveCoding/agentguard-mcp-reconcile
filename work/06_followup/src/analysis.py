"""Recompute comparisons from case-level outcomes, without selecting on test."""
from collections import Counter,defaultdict
import csv,gzip,hashlib,json
import numpy as np
from core import RESULTS,ROOT,checksum,dump,write_rows
from branches import ACTIONS,utility
from learning import rows,eval_choices,bootstrap,METRICS

def loadcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def gzrows(name):
    with gzip.open(RESULTS/name,'rt') as f:
        for line in f:yield json.loads(line)
def regression_qc():
    with gzip.open(ROOT/'inputs/reference_outcomes.csv.gz','rt') as f:ref=list(csv.DictReader(f))
    curr=loadcsv(RESULTS/'regression.csv')
    assert len(curr)==len(ref)==3584
    for row,b in zip(curr,ref,strict=True):
        assert all(row[k]==v for k,v in b.items())
    return len(ref)
def provider_pairs():
    rr=loadcsv(RESULTS/'provider.csv')
    keyed={(r['provider'],r['deadline'],r['scenario'],r['profile']):r for r in rr}
    effects={}
    for d in ('12','13'):
        for b,a in [('s0r0a0','s1r0a0'),('s1r0a0','s1r0a1'),('s0r0a0','s0r1a0'),
                     ('s1r0a1','s1r1a1'),('s0r1a1','s1r1a1')]:
            rowsa=[(keyed[(b,dd,s,p)],r) for ((arm,dd,s,p),r) in keyed.items() if arm==a and dd==d]
            e=Counter(); patterns=Counter()
            for old,new in rowsa:
                diff=int(new['verified'])-int(old['verified'])
                e.update(n=1,win=int(diff>0),loss=int(diff<0),tie=int(diff==0))
                if diff:patterns[new['scenario']]+=diff
                for k in ['calls','ticks','receipt_checks','response_bytes','inactive_submit']:
                    e[k]+=int(new[k])-int(old[k])
            effects[f'{d}|{b}->{a}']={**e,'mechanisms':dict(patterns)}
    dump('provider_paired.json',effects)

def outcomes():
    full=rows();test=[r for r in full if r['split']=='test']
    eligible=[r for r in test if r['eligible']]
    lookup={r['case']:r for r in test}
    test_traces={}
    for t in gzrows('action_traces.jsonl.gz'):
        if t['split']=='test':test_traces[(t['case'],t['action'])]=t['wire']
    learning=json.loads((RESULTS/'learning_summary.json').read_text())
    comparator=learning['comparator']
    old=loadcsv(RESULTS/'policy_decisions.csv')
    pools=defaultdict(list)
    for r in old:
        for k in (*METRICS,'case','eligible','out_of_contract','mask_changed'):r[k]=int(r[k])
        r['reward']=float(r['reward'])
        pools[r['policy']].append(r)
    qpath=RESULTS/'qwen_fit.json.gz'
    if qpath.exists():
        with gzip.open(qpath,'rt') as f:q=json.load(f)
        assert q['data_sha']==hashlib.sha256((RESULTS/'public_policy_training.json.gz').read_bytes()).hexdigest()
        predictions=defaultdict(dict)
        for seed,arm,split,i,raw,chosen in q['predictions']:
            if split=='test':
                group=predictions[f'qwen_{arm}_s{seed}']
                assert i not in group
                group[i]=(chosen,raw)
        for name,lookupq in predictions.items():
            assert set(lookupq)=={r['case'] for r in eligible}
            choices,raw=zip(*[lookupq[r['case']] for r in eligible])
            pools[name]=eval_choices(full,'test',eligible,name,choices,raw)
        for seed in [17,37,71]:
            matches=[r for r in q['runs'] if r['seed']==seed]
            assert len(matches)==4 and len({r['starting_sft_hash'] for r in matches})==1
    paired={}; realized=[];ref=pools[comparator]
    for name,pool in pools.items():
        assert len(pool)==len(ref)==240
        for r,b in zip(pool,ref,strict=True):assert r['case']==b['case']
        subsets={'all':list(range(len(ref))),'unseen_capability':[i for i,r in enumerate(pool) if r['out_of_contract']],
                 'seen_capability_new_timing':[i for i,r in enumerate(pool) if not r['out_of_contract']],
                 'actual_opportunities':[i for i,r in enumerate(pool) if r['eligible']]}
        for split,indices in subsets.items():
            rs=[pool[i] for i in indices];bs=[ref[i] for i in indices]
            win=sum(r['verified']>b['verified'] for r,b in zip(rs,bs));loss=sum(r['verified']<b['verified'] for r,b in zip(rs,bs))
            costs=[];shape={}
            for factor in (.5,1,2):
                def value(r):
                    return r['verified']-.08*(1-r['verified'])-.08*r['inactive_submit']-factor*(.012*r['calls']+.003*r['receipt_checks']+.006*r['ticks'])
                costs.append(float(np.mean([value(r)-value(b) for r,b in zip(rs,bs)])))
            shape=dict(n=len(rs),mean_reward=float(np.mean([r['reward'] for r in rs])),reward_difference=bootstrap([r['reward']-b['reward'] for r,b in zip(rs,bs)]),
                 win=win,loss=loss,actions=dict(Counter(r['executed'] for r in rs)),cost_sensitivity=costs,
                 **{k:sum(r[k] for r in rs) for k in (*METRICS,'mask_changed')})
            paired[name+'|'+split]=shape
        for r in pool:
            item=lookup[r['case']];selected=r['executed']
            # The actual network action can be an owner check before a conditional replay.
            if selected=='native':
                first='native';sent=None
            else:
                trace=test_traces[r['case'],selected][item['anchor']:]
                first=trace[0]['request']['op'] if trace else 'handoff'
                sent=int(any(t['request'].get('mode')=='exact_replay' for t in trace[:2])) if selected=='replay' else None
            realized.append(dict(**r,first_actual_tool=first,replay_submitted_after_preflight=sent))
    target_diffs={}
    for prefix in ("","qwen_"):
        for seed in (17,37,71):
            target=prefix+f"targeted_process_s{seed}"
            if target not in pools:continue
            for other in ("outcome","generic_process","fixed_sft"):
                base=prefix+f"{other}_s{seed}"
                aa,bb=pools[target],pools[base]
                target_diffs[target+"-"+base]=dict(reward_difference=bootstrap([a["reward"]-b["reward"] for a,b in zip(aa,bb)]),
                    different_actions=sum(a["executed"]!=b["executed"] for a,b in zip(aa,bb)),
                    won=sum(a["verified"]>b["verified"] for a,b in zip(aa,bb)),lost=sum(a["verified"]<b["verified"] for a,b in zip(aa,bb)))
    dump("targeted_vs_controls.json",target_diffs)
    dump('policy_paired.json',{'reference':comparator,'selection_split':'dev','results':paired})
    write_rows('policy_actual_actions.csv',realized)
    return len(pools)
if __name__=='__main__':
    provider_pairs();n=outcomes();nr=regression_qc()
    print('paired policies',n,'independent regression references',nr)
