"""Offline research comparison on the same labels. No tuning or distillation."""
import os
for key in ("HF_HUB_OFFLINE","HF_HUB_DISABLE_TELEMETRY","TABPFN_DISABLE_TELEMETRY",
            "TABPFN_DISABLE_VERSION_CHECK","DO_NOT_TRACK"):
    os.environ[key]="1"

from study import HERE, ROOT, digest, jobs, metadata, metrics
from hashlib import file_digest
from importlib.metadata import version
import json
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.special import logit
import torch
from tabpfn import TabPFNClassifier

WEIGHTS=ROOT/"outputs/pfn061/tabpfn-v3.5-20260909.safetensors"
SHA="ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
REVISION="06bf2ba35c80a92a3b9abb436b99cf49e7a0365e"


def infer(x,y,xt,seed,folds):
    if not folds:
        return np.full(len(xt),np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
    clf=TabPFNClassifier(model_path=str(WEIGHTS),device="cuda",n_estimators=4,
                         random_state=seed,auto_scale_n_estimators=False)
    clf.fit(x,y)
    p=clf.predict_proba(xt)[:,1].astype(float)
    assert np.isfinite(p).all() and np.all((0.<=p)&(p<=1.))
    return logit(np.clip(p,1.e-12,1.-1.e-12))


def run():
    with WEIGHTS.open("rb") as f:
        assert file_digest(f,"sha256").hexdigest()==SHA
    assert torch.cuda.is_available()
    spec=dict(model=WEIGHTS.name,weights_sha256=SHA,revision=REVISION,
              device=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
              versions={k:version(k) for k in ("torch","tabpfn","numpy","scikit-learn")},
              sha256_lf={f.name:digest(f) for f in (HERE/"pfn.py",HERE/"study.py",HERE/"novel.py")})
    data=HERE/"pfn.csv"
    meta=HERE/"pfn_inputs.json"
    records=[]
    if data.exists():
        assert json.loads(meta.read_text())==spec
        records=pd.read_csv(data).to_dict("records")
    else:
        meta.write_text(json.dumps(spec,indent=2)+"\n",encoding="utf-8",newline="\n")
    for j,item in enumerate(jobs("new")):
        m=metadata(item)
        if j<len(records):
            assert all(records[j][k]==v for k,v in m.items())
            continue
        _,_,_,_,x,y,tr,te,folds,seed=item
        start=perf_counter()
        z=infer(x[tr],y[tr],x[te],seed+24576,folds)
        records.append(dict(**m,model="TabPFN",seconds=perf_counter()-start,
                            **{"raw_"+k:v for k,v in metrics(y[te],z).items()}))
        if j==0 or len(records)%6==0:
            tmp=data.with_suffix(".tmp")
            pd.DataFrame(records).to_csv(tmp,index=False,lineterminator="\n")
            tmp.replace(data)
            print("TabPFN",len(records),"/144",flush=True)
    assert len(records)==144


if __name__=="__main__":
    run()
