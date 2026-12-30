"""Six-path classifier with adaptive centered splits."""
from .adaptive_paths import AdaptiveTableBase


class AdaptiveTableBoost(AdaptiveTableBase):
    """Combine adaptive multivariate tables with five validation-weighted paths.

    Accepts a finite numeric matrix and binary labels. For grouped observations,
    pass validation_indices to fit. Set groups and reference in explain for a
    fixed-reference Shapley game on the logit of classes_[1].
    """

    def __init__(self, *, n_estimators=768, patience=50, random_state=0, mode="single",
                 depth=4, shrink=.10, temperature=1., pairs=16, amplitude=1., coverage=.5,
                 detail_shrink=.65, penalty=.35):
        super().__init__(n_estimators=n_estimators,patience=patience,random_state=random_state,
                         mode=mode,depth=depth,shrink=shrink,temperature=temperature,
                         pairs=pairs,amplitude=amplitude,coverage=coverage,
                         detail_shrink=detail_shrink,penalty=penalty)
