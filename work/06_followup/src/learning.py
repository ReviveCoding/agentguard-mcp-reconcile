"""Public-action models, cost-aware evaluation, and paired conditional bootstrap."""
import copy
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from core import RESULTS,PROTOCOL,dump,write_rows
from branches import ACTIONS,utility
A=len(ACTIONS)
LABELS=("strong","replay","inline","lookup","queue","churn","tick","deadline","last","current_auth")
CATS=((0,1),(0,1),(0,1),(0,1),(0,1,2),(0,1),(3,4),(8,10,12,13),("unknown","pending","absent","unsupported"),("unread","active"))
METRICS=("verified","calls","ticks","receipt_checks","inactive_submit","false_complete","invalid","duplicate")
def features(pub):
    parts=[float(pub[k]==v) for k,values in zip(LABELS,CATS) for v in values]
    parts.append((pub["deadline"]-pub["tick"])/10)
    return parts
def rows():
    with gzip.open(RESULTS/"action_outcomes.jsonl.gz","rt") as f:return [json.loads(l) for l in f]
def pack(rs):
    xx=np.array([features(r["public"]) for r in rs])
    mask=np.array([[a in r["available"] for a in ACTIONS] for r in rs])
    reward=np.array([[r["reward"].get(a,0) for a in ACTIONS] for r in rs])
    teach=np.array([ACTIONS.index(r["rule"]) for r in rs])
    targ=np.array([r["aux"] for r in rs],dtype=float)
    generic=np.array([[(r["public"]["deadline"]-r["public"]["tick"])/10,r["public"]["lookup"]] for r in rs])
    return xx,mask,reward,teach,targ,generic

def softmax(logits,mask):
    masked=np.where(mask,logits,-1e9)
    exp=np.exp(masked-masked.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)

def model_params(n,seed):
    rng=np.random.default_rng(seed)
    return dict(W=rng.normal(0,.15,(n,40)),b=np.zeros(40),H=rng.normal(0,.1,(40,A)),c=np.zeros(A),
                V=rng.normal(0,.1,(40,2)),u=np.zeros(2))

def forward(x,p):
    h=np.tanh(x@p["W"]+p["b"])
    return h,h@p["H"]+p["c"]

def fit(p,data,stage):
    x,mask,rewards,labels,target,generic=data
    first={k:np.zeros_like(v) for k,v in p.items()}
    second=copy.deepcopy(first)
    n=len(x)
    _,ref_logits=forward(x,p)
    ref=softmax(ref_logits,mask)
    ep=PROTOCOL["training"]["epochs_sft" if stage=="sft" else "epochs_post"]
    for it in range(1,ep+1):
        h,logits=forward(x,p)
        pr=softmax(logits,mask)
        if stage=="sft":
            d=pr.copy();d[np.arange(n),labels]-=1
        else:
            adj=rewards-.003*(np.log(np.maximum(pr,1e-12))-np.log(np.maximum(ref,1e-12)))
            d=-pr*(adj-(pr*adj).sum(axis=1,keepdims=True))*4
        d/=n
        grad={"H":h.T@d,"c":d.sum(axis=0)}
        dh=d@p["H"].T
        if stage in ("generic_process","targeted_process"):
            aux=target if stage=="targeted_process" else generic
            dz=.12*(expit(h@p["V"]+p["u"])-aux)/(2*n)
            grad["V"]=h.T@dz;grad["u"]=dz.sum(axis=0);dh+=dz@p["V"].T
        back=dh*(1-h*h)
        grad["W"]=x.T@back;grad["b"]=back.sum(axis=0)
        for k,g in grad.items():
            first[k]=.9*first[k]+.1*g;second[k]=.999*second[k]+.001*g*g
            p[k]-=(.015 if stage=="sft" else .008)*(first[k]/(1-.9**it))/(np.sqrt(second[k]/(1-.999**it))+1e-8)
    return p

def thresholds(pub,available,settings):
    load,urgent,churn=settings
    ans="receipt"
    if not pub["lookup"]:ans="replay" if "replay" in available else "handoff"
    elif pub["churn"]>=churn and pub["deadline"]-pub["tick"]<=urgent:ans="owner"
    elif not pub["strong"] and pub["last"] in ("unknown","absent") and "replay" in available:ans="replay"
    elif pub["queue"]>=load or pub["last"]=="pending":ans="wait"
    return ans if ans in available else "receipt"

class ProbabilityCosts:
    def __init__(self,training,C):
        self.models={}
        for a in ACTIONS:
            sample=[r for r in training if a in r["available"]]
            x=np.array([features(r["public"]) for r in sample])
            y=np.array([r["alternatives"][a]["verified"] for r in sample])
            model=LogisticRegression(C=C,max_iter=400,random_state=601).fit(x,y) if len(set(y))>1 else float(y[0])
            cost=np.array([r["reward"][a]-1.08*b+.08 for r,b in zip(sample,y)])
            self.models[a]=(model,Ridge(alpha=1/C).fit(x,cost))
    def predict(self,x,mask):
        scores=[]
        for a in ACTIONS:
            m,c=self.models[a]
            p=m if isinstance(m,float) else m.predict_proba(x)[:,1]
            scores.append(1.08*p-.08+c.predict(x))
        return choose(np.array(scores).T,mask)

def choose(logits,mask):
    return np.where(mask,logits,-1e9).argmax(axis=1),logits.argmax(axis=1)
def objective(rs,choices):
    return np.mean([r["reward"][ACTIONS[a]] for r,a in zip(rs,choices)])

def eval_choices(allrows,split,eligible,name,choices,raw=None):
    byid={r["case"]:(ACTIONS[c],ACTIONS[t]) for r,c,t in zip(eligible,choices,choices if raw is None else raw)}
    output=[]
    for r in allrows:
        if r["split"]!=split:continue
        select,proposal=byid.get(r["case"],("native","native"))
        m=r["native"] if select=="native" else r["alternatives"][select]
        output.append({"policy":name,"case":r["case"],"eligible":int(r["eligible"]),"out_of_contract":int(r["unseen_contract"]),
                   "proposed":proposal,"executed":select,"mask_changed":int(proposal!=select),"reward":utility(m),**{k:m[k] for k in METRICS}})
    return output

def bootstrap(x):
    rng=np.random.default_rng(983015);x=np.array(x,dtype=float)
    vals=x[rng.integers(0,len(x),size=(5000,len(x)))].mean(axis=1)
    return [float(x.mean()),float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]

def run():
    allrows=rows()
    sets={s:[r for r in allrows if r['split']==s and r['eligible']] for s in ("train","dev","test")}
    tr,dv,te=[sets[s] for s in ("train","dev","test")]
    td,vd,ed=map(pack,(tr,dv,te))
    ranked=[]
    for l in (0,1,2,3):
        for u in (3,5,8,12):
            for c in (0,1,2):
                settings=(l,u,c)
                acts=[ACTIONS.index(thresholds(r["public"],r["available"],settings)) for r in dv]
                ranked.append((objective(dv,acts),settings))
    selected=max(ranked)[1]
    candidates={reg:ProbabilityCosts(tr,reg) for reg in (.1,1,5)}
    predicted={k:v.predict(vd[0],vd[1])[0] for k,v in candidates.items()}
    regularization=max(candidates,key=lambda k:objective(dv,predicted[k]))
    pools=[eval_choices(allrows,"test",[],"native",[])]
    dev_values={"native":float(np.mean([utility(r["native"]) for r in dv])),"teacher":float(objective(dv,vd[3]))}
    pools.append(eval_choices(allrows,"test",te,"teacher",ed[3]))
    for name in ["tuned_rule","probability_cost"]:
        if name=="tuned_rule":
            c=[ACTIONS.index(thresholds(r["public"],r["available"],selected)) for r in te];raw=c
            dev_values[name]=max(ranked)[0]
        else:
            c,raw=candidates[regularization].predict(ed[0],ed[1]);dev_values[name]=objective(dv,predicted[regularization])
        pools.append(eval_choices(allrows,"test",te,name,c,raw))
    comparator=max(dev_values,key=dev_values.get)
    # Development-selected comparator is fixed for all paired test comparisons.
    models_dir=RESULTS/"weights";models_dir.mkdir(exist_ok=True)
    for seed in PROTOCOL["training"]["seeds"]:
        base=fit(model_params(td[0].shape[1],seed),td,"sft")
        for arm in PROTOCOL["training"]["arms"]:
            params=base if arm=="fixed_sft" else fit(copy.deepcopy(base),td,arm)
            logits=forward(ed[0],params)[1];c,raw=choose(logits,ed[1])
            name=f"{arm}_s{seed}"
            np.savez_compressed(models_dir/(name+".npz"),**params)
            pools.append(eval_choices(allrows,"test",te,name,c,raw))
    ref=next(pool for pool in pools if pool[0]["policy"]==comparator)
    summary={}
    for pool in pools:
        key=pool[0]["policy"]
        summary[key]={"n":len(pool),"mean_reward":float(np.mean([r["reward"] for r in pool])),
             "diff_reward_ci":bootstrap([r["reward"]-b["reward"] for r,b in zip(pool,ref)]),
             "diff_verified_ci":bootstrap([r["verified"]-b["verified"] for r,b in zip(pool,ref)]),
             "won":sum(r["verified"]>b["verified"] for r,b in zip(pool,ref)),
             "lost":sum(r["verified"]<b["verified"] for r,b in zip(pool,ref)),
             **{k:sum(r[k] for r in pool) for k in (*METRICS,"mask_changed")}}
    # Hindsight bound is diagnostic only. Measure replication explicitly.
    obs=defaultdict(list)
    for r in te:obs[tuple(r["public"][k] for k in LABELS)].append(r)
    observable=sum(max(sum(r["reward"][a] for r in group) for a in group[0]["available"]) for group in obs.values())/len(te)
    oracle=np.mean([max(r["reward"].values()) for r in te])
    table=defaultdict(list)
    for r in tr:table[tuple(r["public"][k] for k in LABELS)].append(r)
    observed_teach=[];matched=0
    for r in te:
        group=table.get(tuple(r["public"][k] for k in LABELS))
        if group:
            matched+=1
            a=max(r["available"],key=lambda action:np.mean([g["reward"][action] for g in group]))
        else:a=r["rule"]
        observed_teach.append(r["reward"][a])
    dump("learning_summary.json",dict(eligible={s:len(v) for s,v in sets.items()},selected_rule=selected,
       probability_C=regularization,development_rewards=dev_values,comparator=comparator,policies=summary,
       opportunity=dict(test_eligible=len(te),observed_classes=len(obs),cases_in_repeated_classes=sum(len(g) for g in obs.values() if len(g)>1),
       future_best=float(oracle),test_hindsight_public=observable,train_only_public_lookup=float(np.mean(observed_teach)),test_exact_train_matches=matched,
       teacher=objective(te,ed[3]))))
    write_rows("policy_decisions.csv",sum(pools,[]))
    print("policy branches",len(te),"comparator",comparator,"seed17",[(k,v["verified"],round(v["mean_reward"],4)) for k,v in summary.items() if k.endswith("s17") or k==comparator],flush=True)

def compact_export():
    rs=rows()
    compact=[dict(s=r["split"],i=r["case"],x=[r["public"][k] for k in LABELS],y=ACTIONS.index(r["rule"]),
       r=[round(r["reward"][a],6) if a in r["available"] else None for a in ACTIONS],aux=r["aux"])
       for r in rs if r["eligible"]]
    out=RESULTS/"public_policy_training.json.gz"
    with gzip.GzipFile(str(out),mode="wb",compresslevel=9,mtime=0) as f:f.write(json.dumps(compact,separators=(",",":")).encode())
    return out
if __name__=="__main__":
    compact_export();run()
