"""Second, explicitly exploratory grid prompted by near-separable training episodes."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from research.pooled248 import pilot as p


GRID = {
    "shared_l2": dict(mode="shared",logit_l2=.05),
    "pooled_l2": dict(mode="pooled",logit_l2=.05),
    "joint_l2": dict(logit_l2=.05),
    "slow_l2": dict(logit_l2=.05,learning_rate=.05,l2=6.),
    "slow_strict": dict(logit_l2=.05,learning_rate=.05,l2=6.,exception=3.),
    "slow_common": dict(logit_l2=.05,learning_rate=.05,l2=6.,mode="pooled"),
    "strict_l2": dict(logit_l2=.05,exception=3.),
    "strict_low": dict(logit_l2=.01,exception=3.),
    "strict_high": dict(logit_l2=.2,exception=3.),
    "strict_wide": dict(logit_l2=.05,exception=3.,max_depth=9,min_leaf=2),
    "strict_small": dict(logit_l2=.05,exception=3.,max_depth=6,learning_rate=.12),
    "strict_base": dict(exception=3.),
    "robust": dict(logit_l2=.1,exception=4.,l2=4.),
    "sparse": dict(logit_l2=.05,exception=6.),
    "sparse_slow": dict(logit_l2=.05,exception=6.,learning_rate=.05,l2=6.),
    "sparse_soft": dict(logit_l2=.05,exception=6.,coupling=1.),
}

FILE = p.OUT/"regularize.jsonl"

if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--build",action="store_true")
    group.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    if args.replay or args.build:
        p.calculate(FILE,args.workers,args.replay,GRID)
    else:
        print("Verified",len(p.verify(FILE,GRID)))
