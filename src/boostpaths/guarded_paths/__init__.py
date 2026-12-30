"""Validation-robust pooling with local two-field predicates."""
from .model import GuardBoost
from .pool import solve, characterize, default_pairs

__all__ = ["GuardBoost","solve","characterize","default_pairs"]
