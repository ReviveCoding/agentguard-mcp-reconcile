"""Check shipped adapters and predictions against independently computed content hashes."""
import csv
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
def json_file(name):
    with (gzip.open(R/name,'rt') if name.endswith('.gz') else (R/name).open()) as f:return json.load(f)

def main():
    result=json_file('qwen_fit.json.gz')
    assert result['data_sha']==hashlib.sha256((R/'public_policy_training.json.gz').read_bytes()).hexdigest()
    assert result['cache_check']<.0008
    expected={f"adapters/{i['arm']}_s{i['seed']}.npz":i for i in result['runs']}
    assert len(expected)==12 and len(result['predictions'])==12*(111+193)
    for seed in (17,37,71):
        assert len({i['starting_sft_hash'] for i in expected.values() if i['seed']==seed})==1
    with tarfile.open(R/'qwen_adapters.tar.gz','r:gz') as t:
        files=[m for m in t.getmembers() if m.isfile()]
        assert set(expected)=={m.name for m in files} and len(files)==len(expected)
        for m in files:
            info=expected[m.name];buf=t.extractfile(m)
            with np.load(io.BytesIO(buf.read()),allow_pickle=False) as w:
                assert set(w.files)=={'A.weight','B.weight','aux.weight','aux.bias'}
                assert sum(w[k].size for k in w.files)==info['parameters']
                sha=hashlib.sha256()
                for k in sorted(w.files):
                    sha.update(k.encode());sha.update(w[k].tobytes())
                assert sha.hexdigest()==info['trained_hash']
    paired=json_file('policy_paired.json')['results']
    assert len(paired)==28*4
    for d in paired.values():
        assert d['invalid']==0 and d['duplicate']==0 and d['false_complete']==0
    qa=json_file('deployed_replay_qc.json')
    assert qa['complete_matches']==qa['unique_case_actions_reexecuted']==649 and qa['case_policy_decisions']==6720
    assert json_file('action_replay_qc.json')=={'cases':800,'identical':True,'public_wires_compared':2760}
    with (R/'regression.csv').open() as f:assert sum(1 for _ in csv.DictReader(f))==3584
    with (R/'provider.csv').open() as f:assert sum(1 for _ in csv.DictReader(f))==1664
    with (R/'event_replay.csv').open() as f:assert sum(1 for _ in csv.DictReader(f))==3456
    st=json_file('revocation_stress_summary.json')
    assert st['pairs']==160 and st['identical_full_public_history_pairs']==93
    assert st['identical_history_pairs_different_unique_optimum_sets']==69
    assert len(st['policies'])==14
    sfit=json_file('qwen_stress_fit.json.gz')
    assert sfit['data_sha']==hashlib.sha256((R/'stress_public.json.gz').read_bytes()).hexdigest()
    assert len(sfit['predictions'])==12 and all(len(l)==220 for l in sfit['predictions'].values())
    assert len(list((R/'weights').glob('*.npz')))==12
    print('Validated all 12 language-model adapter hashes, 12 compact policy files and the shipped evaluation records.')
if __name__=='__main__':main()
