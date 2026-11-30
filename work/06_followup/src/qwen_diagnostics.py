"""Evaluate public action confidence and the two supervised facts on the held-out split."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
import torch
from qwen_policy import Policy,state_text
def run(cachepath,data,out):
    torch.set_num_threads(2)
    cache=torch.load(cachepath/'frozen_features.pt',map_location='cpu',weights_only=True)
    rs=json.loads(gzip.decompress(data.read_bytes()))
    ix={s:i for i,s in enumerate(cache['strings'])}
    train=[r for r in rs if r['s']=='train'];test=[r for r in rs if r['s']=='test']
    y=np.array([r['aux'] for r in test]);freq=np.mean([r['aux'] for r in train],axis=0)
    ids=[ix[state_text(r['x'])] for r in test]
    allowed=torch.tensor([[v is not None for v in r['r']] for r in test])
    result={"test_eligible":len(test),"train_only_constant_brier":np.mean((freq-y)**2,axis=0).tolist(),"runs":{}}
    for seed in [17,37,71]:
        for arm in ['fixed_sft','outcome','generic_process','targeted_process']:
            net=Policy(cache)
            with np.load(cachepath/'adapters'/f'{arm}_s{seed}.npz') as w,torch.no_grad():
                for k,p in net.named_parameters():p.copy_(torch.from_numpy(w[k]))
                logits,aux=net(cache['h'][ids],cache['z'][ids])
                pi=logits.masked_fill(~allowed,-1e8).softmax(1)
            entropy=-(pi*pi.clamp(min=1e-12).log()).sum(1)
            d={"entropy":float(entropy.mean()),"pmax_above_99":int((pi.max(1).values>.99).sum()),
               "teacher_action_agreement":int((pi.argmax(1)==torch.tensor([r['y'] for r in test])).sum())}
            if arm=='targeted_process':
                pred=aux.sigmoid().numpy()
                d["target_brier"]=np.mean((pred-y)**2,axis=0).tolist()
            result["runs"][f"{arm}_s{seed}"]=d
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.cache,a.data,a.out)
