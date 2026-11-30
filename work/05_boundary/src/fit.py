"""Deduplicate supervised examples by their public state."""
from common_study import Facts, feature_key

def unique_examples(rows,feature):
    out={}
    for e in rows:
        f,t=Facts.parse(e['facts']),e['turn']
        d=feature(f,t);key=feature_key(d)
        if key in out and out[key][1]!=e['target']:raise AssertionError(('conflicting labels',key))
        out[key]=(d,e['target'],f,t)
    return [out[k] for k in sorted(out)]
