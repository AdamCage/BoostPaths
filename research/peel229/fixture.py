"""Independently regenerate all 72 test laws, input hashes and Bayes risks.

Does not import the estimators, benchmark runners or their training outputs.
The data hashes include floating-point logits, so we retain the generator's
order of operations as well as a separate integral check on the sign vectors.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit,ndtri

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT/"results/229/design.json"


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape,a.dtype.str)).encode())
        checksum.update(a.tobytes(order="C"))
    return checksum.hexdigest()


def generate():
    data = {}
    for seed in range(229011,229035):
        random = np.random.default_rng([228,seed])
        cols = random.permutation(24)[:14]
        x = random.standard_normal((9216,24))
        x[:,cols[:4]] -= ndtri(random.uniform(.25,.75,4))
        draws = random.random(9216)
        sign = 2*(x[:,cols]>0).astype(np.int32)-1
        u = np.prod(sign[:,:4],axis=1)
        v,w = sign[:,4],sign[:,5]
        main = 1.4*np.where(u==1,v,w)
        terms = 14*(v+w+u*(v-w))
        row = dict(columns=cols.tolist())
        for name,n in (("mixed",0),("dominant",1),("twins",2)):
            z = sign[:,6:]
            if n==2:
                exact = main+1.65*(z[:,0]+z[:,1])+.35*np.sum(z[:,2:],axis=1)
            else:
                exact = main+.35*np.sum(z,axis=1)
                if n:
                    exact += 1.30*z[:,0]
            integer = terms+7*z.sum(axis=1)+26*z[:,:n].sum(axis=1)
            np.testing.assert_allclose(exact,integer/20,atol=2e-15,rtol=0.)
            y = (draws<expit(integer/20)).astype(int)
            a = np.abs(integer[5120:])/20
            entropy = np.log1p(np.exp(-a))+a*expit(-a)
            stamp = digest(x[:5120],y[:5120],x[5120:],y[5120:],np.arange(4096),
                           np.arange(4096,5120),np.arange(24),exact[5120:])
            row[name] = dict(data=stamp,bayes=float(entropy.mean()))
        data[str(seed)] = row
    return data


if __name__=="__main__":
    data = (json.dumps(generate(),indent=2,sort_keys=True)+"\n").encode()
    if sys.argv[1:]==["--build"]:
        with TARGET.open("xb") as f:
            f.write(data)
    if TARGET.read_bytes()!=data:
        raise ValueError("Generator changed")
    print("72 designs matched independently generated label and feature digests.")
