"""In-process single-threaded probability estimates from diversityForest."""
import ctypes as c
from functools import lru_cache
import weakref
import numpy as np
from research.common250 import native
from research.common250.ledger import require,integer


@lru_cache(maxsize=1)
def core():
    lib = c.CDLL(str(native.DLL))
    ptr = c.c_void_p
    data = np.ctypeslib.ndpointer(np.float64,flags="F_CONTIGUOUS,ALIGNED")
    lib.bp_fit.argtypes = [data,c.c_size_t,c.c_size_t]+[c.c_uint]*5
    lib.bp_fit.restype = ptr
    lib.bp_predict.argtypes = [ptr,data,c.c_size_t,c.c_uint,c.c_int,data]
    lib.bp_predict.restype = c.c_int
    lib.bp_delete.argtypes = [ptr]
    lib.bp_delete.restype = None
    return lib


def matrix(x,y):
    a = np.asarray(x,dtype="float64")
    require(a.ndim==2 and len(a)>0 and 2<=a.shape[1]<=64 and np.isfinite(a).all(),"Input")
    out = np.empty((len(x),a.shape[1]+1),order="F")
    out[:,0],out[:,1:] = y,a
    return out


class Forest:
    def __init__(self,x,y,*,trees,minimum,pairs,depth,seed):
        labels = np.asarray(y)
        require(labels.shape==(len(x),) and np.array_equal(np.unique(labels),[0,1]),"Binary labels")
        arr = matrix(x,labels.astype(float)+1.)
        self.p = arr.shape[1]-1
        require(integer(trees,1,4096) and integer(minimum,1,10**6) and integer(seed,1,2**31-1)
                and integer(pairs,0,100) and integer(depth,0,128),"Forest settings")
        self.n_estimators_ = trees
        lib = core()
        self.addr = lib.bp_fit(arr,len(arr),self.p,trees,minimum,pairs,depth,seed)
        if not self.addr:
            raise RuntimeError("Interaction forest training failed")
        self.close = weakref.finalize(self,lib.bp_delete,self.addr)

    def probability(self,x,*,trees=None,reload=False,dummy=1.):
        n = self.n_estimators_ if trees is None else trees
        z = matrix(x,dummy)
        require(z.shape[1]==self.p+1 and self.close.alive and integer(n,1,self.n_estimators_),
                "Bad prediction request")
        prob = np.empty(len(z))
        if core().bp_predict(self.addr,z,len(z),n,int(reload),prob):
            raise RuntimeError("Interaction forest prediction failed")
        require(np.isfinite(prob).all() and (prob>=0.).all() and (prob<=1.).all(),"Invalid probability")
        return prob

    def decision_function(self,x):
        p = self.probability(x)
        n = self.n_estimators_
        # Add half a vote per class so even unanimous pure leaves yield finite log loss.
        return np.log(n*p+.5)-np.log(n*(1.-p)+.5)
