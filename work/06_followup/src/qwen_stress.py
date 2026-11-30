"""Evaluate all frozen adapters on the extra stress cohort; there is no optimizer in this program."""
import argparse, gzip, hashlib, json
from pathlib import Path
import numpy as np
import torch
from qwen_policy import Policy, state_text, generate_cache, arrhash

def run(model,training,base_data,stress_data,out):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    cache=torch.load(training/'frozen_features.pt',map_location='cpu',weights_only=True)
    data=json.loads(gzip.decompress(stress_data.read_bytes()))
    train=[r for r in json.loads(gzip.decompress(base_data.read_bytes())) if r['s']=='train']
    fitted=json.loads(gzip.decompress((training/'qwen_fit.json.gz').read_bytes()))
    old={s:(cache['h'][i],cache['z'][i]) for i,s in enumerate(cache['strings'])}
    unseen={state_text(r['x']):r for r in data if state_text(r['x']) not in old}
    if unseen:
        batch=dict(unseen)
        for r in data:
            if len(batch)>=3:break
            batch.setdefault(state_text(r['x']),r)
        extra=generate_cache(model,training/'stress_features.pt',list(batch.values()),'cpu')
        old.update({s:(extra['h'][i],extra['z'][i]) for i,s in enumerate(extra['strings'])})
    h,z=map(torch.stack,zip(*[old[state_text(r['x'])] for r in data]))
    mask=torch.tensor([r['mask'] for r in data])
    y=np.array([r['aux'] for r in data]);mu=np.mean([r['aux'] for r in train],axis=0)
    diag={'constant_train_prior_brier':np.mean((mu-y)**2,axis=0).tolist()}
    predictions={}
    with torch.no_grad():
        for info in fitted['runs']:
            key=f"{info['arm']}_s{info['seed']}"
            net=Policy(cache)
            with np.load(training/'adapters'/(key+'.npz')) as weights:
                for k,p in net.named_parameters():p.copy_(torch.from_numpy(weights[k]))
            assert arrhash(dict(net.named_parameters()))==info['trained_hash']
            logits,aux=net(h,z)
            picks=logits.masked_fill(~mask,-1e8).argmax(1).tolist()
            predictions[key]=[[r['i'],a] for r,a in zip(data,picks)]
            if info['arm']=='targeted_process':
                prob=aux.sigmoid().numpy()
                diag[key]={'brier':np.mean((prob-y)**2,axis=0).tolist(),
                           'mean_pred_active_when_inactive':float(np.mean(prob[y[:,0]==0,0])) if np.any(y[:,0]==0) else None,
                           'mean_pred_active_when_active':float(np.mean(prob[y[:,0]==1,0])) if np.any(y[:,0]==1) else None}
    with gzip.GzipFile(str(out),mode='wb',mtime=0) as f:
        f.write(json.dumps(dict(predictions=predictions,aux=diag,fresh_embeddings=len(unseen),data_sha=hashlib.sha256(stress_data.read_bytes()).hexdigest()),separators=(',',':')).encode())
    print('frozen stress',len(data),len(unseen),len(predictions),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','training','base_data','stress_data','out'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.model,a.training,a.base_data,a.stress_data,a.out)
