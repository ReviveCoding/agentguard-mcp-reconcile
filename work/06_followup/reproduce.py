"""Verify the distributed evidence or re-run the full experimental sequence."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
SRC=ROOT/"src"
def verify():
    hashes=ROOT/"SHA256SUMS"
    for line in hashes.read_text().splitlines():
        sha,rel=line.split("  ",1)
        path=ROOT/rel
        if not path.resolve().is_relative_to(ROOT) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise SystemExit("Checksum mismatch: "+rel)
    print("All distributed files match SHA256SUMS")

def verify_base(folder):
    for entry in (ROOT/"inputs/qwen_model_assets.sha256").read_text().splitlines():
        digest,filename=entry.split("  ",1)
        with (folder/filename).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise SystemExit("Base-model asset differs from the recorded revision: "+filename)
def main():
    p=argparse.ArgumentParser();p.add_argument("--run",action="store_true")
    p.add_argument("--workers",type=int,default=2);p.add_argument("--model-dir",type=Path)
    p.add_argument("--qwen-python",type=Path,help="Python with PyTorch and Transformers")
    a=p.parse_args()
    verify()
    if not a.run:return
    if a.model_dir:
        a.model_dir=a.model_dir.resolve()
        verify_base(a.model_dir)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    def step(name,*args,python=sys.executable):
        subprocess.run([str(python),str(SRC/name),*map(str,args)],cwd=ROOT,check=True,env=env)
    workers=["--workers",str(a.workers)]
    step("provider_study.py","regression",*workers)
    step("provider_study.py","provider",*workers)
    step("branches.py",*workers)
    step("learning.py")
    step("operations.py","events",*workers)
    step("operations.py","handoff",*workers)
    step("operations.py","live")
    step("approval_race.py")
    step("wait_sensitivity.py")
    step("wait_sensitivity.py","--commit-audit")
    step("revocation_stress.py","collect",*workers)
    step("replay_qc.py","branches",*workers)
    if a.model_dir:
        out=ROOT/"qwen_rerun"
        # This directory can only be reused with inputs whose recorded hashes match.
        fingerprint=hashlib.sha256((ROOT/"results/public_policy_training.json.gz").read_bytes()+(ROOT/"inputs/qwen_model_assets.sha256").read_bytes()).hexdigest()
        stamp=out/"inputs.sha256"
        if (out/"frozen_features.pt").exists() and (not stamp.is_file() or stamp.read_text()!=fingerprint):
            raise SystemExit("An incompatible activation cache exists in qwen_rerun. Extract a fresh copy to rerun.")
        out.mkdir(exist_ok=True)
        stamp.write_text(fingerprint)
        step("qwen_policy.py",a.model_dir,ROOT/"results/public_policy_training.json.gz",out,"--threads","2",python=a.qwen_python or sys.executable)
        shutil.copyfile(out/"qwen_fit.json.gz",ROOT/"results/qwen_fit.json.gz")
        step("qwen_diagnostics.py",out,ROOT/"results/public_policy_training.json.gz",ROOT/"results/qwen_diagnostics.json",python=a.qwen_python or sys.executable)
        step("qwen_stress.py",a.model_dir,out,ROOT/"results/public_policy_training.json.gz",ROOT/"results/stress_public.json.gz",ROOT/"results/qwen_stress_fit.json.gz",python=a.qwen_python or sys.executable)
    else:
        print("Using the included Qwen action predictions for evaluation; --model-dir re-fits all 12 adapters.")
    step("analysis.py")
    step("revocation_stress.py","evaluate")
    step("replay_qc.py","deployed",*workers)
if __name__=="__main__":main()
