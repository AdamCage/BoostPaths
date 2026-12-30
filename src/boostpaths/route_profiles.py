"""Named, immutable research profiles for RouteEvidenceBoost."""
from .route_evidence import RouteRule, RouteEvidenceBoost

# Columns 0, 2 and 4 have only axis predicates. Paths 1, 3 and 5 also
# consider multivariate predicates. Permit one shared transformation by
# setting second=False. Local code maps still depend on the parent.
BALANCED = (
    RouteRule("reuse",0.,second=False,prior=.25,scale=.65),
    RouteRule("gaussian",.5,4,second=False),
    RouteRule("gaussian",0.,second=False,prior=.75),
    RouteRule("reuse",0.,prior=.25,scale=.65),
    RouteRule("swap",0.,second=False,prior=.65,scale=.6),
    RouteRule("swap",.5,4),
)
SHARED = (
    RouteRule("gaussian",0.,second=False,prior=.65),
    RouteRule("gaussian",.5,4,second=False),
    RouteRule("reuse",0.,second=False),
    RouteRule("gaussian",0.,second=False,prior=.65),
    RouteRule("gaussian",0.,second=False,prior=.65),
    RouteRule("gaussian",.5,4,second=False),
)
PROFILES = {"balanced":BALANCED, "shared":SHARED}


def estimator(profile, random_state=0, n_estimators=768):
    """Build the exact six-path profile, without training it."""
    if profile not in PROFILES:
        raise ValueError("Unknown evidence profile")
    return RouteEvidenceBoost(n_estimators=n_estimators,random_state=random_state,rules=PROFILES[profile])
