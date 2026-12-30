"""Paired comparisons, reporting of every temperature and chain slope."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
base = ROOT/'dev_artifacts/physics'

gen = ROOT/'paper/generated'
out = base/'analysis'
out.mkdir(exist_ok=True)
def load(name,n):
    p = base/name
    r = json.loads((p/'runtime.json').read_text())
    data = (p/'raw.jsonl').read_bytes()
    assert hashlib.sha256(data).hexdigest()==r['raw_sha256']
    df = pd.DataFrame(map(json.loads,data.splitlines()))
    assert len(df)==r['scheduled']==n and not r['failed'] and (df.status=='ok').all()
    return df

def table(name,rows):
    (gen/(name+'.tex')).write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows))

