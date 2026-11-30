"""Train real last-MLP LoRA on Qwen with exact frozen last-token activation caching.
Usage: python qwen_policy.py /path/to/model /path/to/public_policy_training.json.gz /output
"""
import argparse, copy, gc, gzip, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def state_text(x):
    strong,replay,inline,lookup,queue,churn,tick,deadline,status,auth=x
    return " ".join(("G1",("weak","final")[strong],("once","retry")[replay],("separate","inline")[inline],
                     ("offline","online")[lookup],("low","medium","high")[queue],("stable","volatile")[churn],
                     "t"+str(tick),"end"+str(deadline),status,auth,"action"))
def arrhash(items):
    h=hashlib.sha256()
    for name,v in sorted(items.items()):
        h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def generate_cache(folder,path,rows,device):
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    tok.padding_side="right"
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float32,
                                               attn_implementation="eager").to(device).eval()
    for p in model.parameters():p.requires_grad_(False)
    mlp=model.model.layers[-1].mlp.down_proj
    norm=model.model.norm
    labels=[tok.encode(a,add_special_tokens=False) for a in "ABCDE"]
    assert all(len(l)==1 for l in labels)
    ids=[l[0] for l in labels]
    captures={}
    def save(name):
        def hook(module,args): captures[name]=args[0].detach()
        return hook
    hooks=[mlp.register_forward_pre_hook(save("z")),norm.register_forward_pre_hook(save("h"))]
    strings=sorted({state_text(r["x"]) for r in rows})
    h,z=[],[]
    with torch.inference_mode():
        for i in range(0,len(strings),8):
            token=tok(strings[i:i+8],return_tensors="pt",padding=True,add_special_tokens=False).to(device)
            pos=token["attention_mask"].sum(1)-1
            out=model.model(**token,use_cache=False)
            batch=torch.arange(len(pos),device=device)
            hh=captures["h"][batch,pos].float();zz=captures["z"][batch,pos].float()
            assert torch.allclose(norm(hh),out.last_hidden_state[batch,pos],atol=1e-4,rtol=1e-4)
            h.append(hh.cpu());z.append(zz.cpu())
            if i%64==0:print("encoded",i,len(strings),flush=True)
        cache={"h":torch.cat(h),"z":torch.cat(z),"w":model.lm_head.weight[ids].detach().float().cpu(),
               "norm":norm.weight.detach().float().cpu(),"eps":float(norm.variance_epsilon),"strings":strings,"ids":ids}
        # A nonzero actual update on the online module must match the cached computation.
        g=torch.Generator().manual_seed(118)
        vec=torch.randn(cache["z"].shape[1],generator=g).to(device)*.0001
        dest=torch.randn(cache["h"].shape[1],generator=g).to(device)*.02
        def augment(module,inp,out):return out+(inp[0]@vec).unsqueeze(-1)*dest
        for hook in hooks:hook.remove()
        online=mlp.register_forward_hook(augment)
        t=tok(strings[:3],return_tensors="pt",padding=True,add_special_tokens=False).to(device)
        end=t["attention_mask"].sum(1)-1
        direct=model.model(**t,use_cache=False).last_hidden_state[torch.arange(3,device=device),end]@cache["w"].to(device).T
        reconstructed=norm(cache["h"][:3].to(device)+(cache["z"][:3].to(device)@vec).unsqueeze(1)*dest)@cache["w"].to(device).T
        err=float((direct-reconstructed).abs().max())
        online.remove()
        assert err<.0008,err
        cache["online_logit_max_error"]=err
    # A fresh inference-mode tensor cannot be saved by autograd for a backward pass.
    cache={k:(v.clone() if torch.is_tensor(v) else v) for k,v in cache.items()}
    torch.save(cache,path)
    return cache

class Policy(nn.Module):
    def __init__(self,cache):
        super().__init__()
        self.A=nn.Linear(cache["z"].shape[1],8,bias=False)
        self.B=nn.Linear(8,cache["h"].shape[1],bias=False)
        self.aux=nn.Linear(cache["h"].shape[1],2)
        nn.init.zeros_(self.B.weight)
        self.register_buffer("w",cache["w"]);self.register_buffer("norm",cache["norm"])
        self.eps=cache["eps"]
    def forward(self,h,z):
        y=h+2*self.B(self.A(z))
        v=y*torch.rsqrt(y.square().mean(1,keepdim=True)+self.eps)*self.norm
        return v@self.w.T,self.aux(v)
def main(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    torch.manual_seed(17);torch.use_deterministic_algorithms(True)
    tic=time.perf_counter()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=json.loads(gzip.decompress(Path(args.data).read_bytes()))
    cp=out/"frozen_features.pt"
    cache=torch.load(cp,map_location="cpu",weights_only=True) if cp.exists() else generate_cache(args.model,cp,rows,args.device)
    ix={s:i for i,s in enumerate(cache["strings"])}
    idx=torch.tensor([ix[state_text(r["x"])] for r in rows])
    h=cache["h"][idx];z=cache["z"][idx]
    mask=torch.tensor([[v is not None for v in r["r"]] for r in rows])
    reward=torch.tensor([[0 if v is None else v for v in r["r"]] for r in rows],dtype=torch.float32)
    lab=torch.tensor([r["y"] for r in rows])
    target=torch.tensor([r["aux"] for r in rows],dtype=torch.float32)
    generic=torch.tensor([[(r["x"][7]-r["x"][6])/10,r["x"][3]] for r in rows],dtype=torch.float32)
    tr=torch.tensor([i for i,r in enumerate(rows) if r["s"]=="train"])
    ev=torch.tensor([i for i,r in enumerate(rows) if r["s"]!="train"])
    runs=[];pred=[];weights=out/"adapters";weights.mkdir(exist_ok=True)
    # A single predeclared learning rate for all post-training arms; seed 17 is primary.
    for seed in [17,37,71]:
        torch.manual_seed(seed)
        base=Policy(cache)
        optimizer=torch.optim.AdamW(base.parameters(),lr=.001,weight_decay=.001)
        for _ in range(80):
            optimizer.zero_grad()
            logits,_=base(h[tr],z[tr])
            F.cross_entropy(logits.masked_fill(~mask[tr],-1e8),lab[tr]).backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(),1)
            optimizer.step()
        base_hash=arrhash(dict(base.named_parameters()))
        with torch.no_grad(): ref=base(h[tr],z[tr])[0].masked_fill(~mask[tr],-1e8).log_softmax(1)
        for arm in ["fixed_sft","outcome","generic_process","targeted_process"]:
            net=copy.deepcopy(base)
            assert arrhash(dict(net.named_parameters()))==base_hash
            if arm!="fixed_sft":
                opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
                for _ in range(100):
                    opt.zero_grad()
                    logits,aux=net(h[tr],z[tr])
                    lp=logits.masked_fill(~mask[tr],-1e8).log_softmax(1)
                    p=lp.exp()
                    loss=-(p*(reward[tr]-.003*(lp-ref))).sum(1).mean()*4
                    if arm in ("generic_process","targeted_process"):
                        loss=loss+.12*F.binary_cross_entropy_with_logits(aux,(target if arm=="targeted_process" else generic)[tr])
                    loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
            with torch.no_grad():
                logits,aux=net(h[ev],z[ev])
                picks=logits.masked_fill(~mask[ev],-1e8).argmax(1)
                raw=logits.argmax(1)
                for rr,j in enumerate(ev.tolist()):
                    pred.append([seed,arm,rows[j]["s"],rows[j]["i"],int(raw[rr]),int(picks[rr])])
            state={k:v.detach().cpu() for k,v in net.named_parameters()}
            np.savez_compressed(weights/f"{arm}_s{seed}.npz",**{k:v.numpy() for k,v in state.items()})
            entry=dict(seed=seed,arm=arm,starting_sft_hash=base_hash,trained_hash=arrhash(state),parameters=sum(v.numel() for v in state.values()))
            runs.append(entry)
            print("fit",seed,arm,flush=True)
    payload=dict(runs=runs,predictions=pred,cache_check=cache["online_logit_max_error"],unique=len(ix),dtype="float32",
                 frozen_layers="all original parameters frozen; additive rank-8 update on last MLP down projection",labels=cache["ids"],
                 torch=torch.__version__,device=args.device,threads=args.threads,seconds=time.perf_counter()-tic,
                 data_sha=hashlib.sha256(Path(args.data).read_bytes()).hexdigest())
    with gzip.open(out/"qwen_fit.json.gz","wt") as f:json.dump(payload,f,separators=(",",":"))
    print("DONE",len(pred),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("data");p.add_argument("output")
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=2);main(p.parse_args())
