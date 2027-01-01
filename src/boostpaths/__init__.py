"""BoostPaths binary classification and historical research estimators."""

__all__ = ["BoostPathsClassifier"]


def __getattr__(name):
    # Keep historical imports and command-line startup independent of the classifier.
    if name == "BoostPathsClassifier":
        from .consolidated._classifier import BoostPathsClassifier

        return BoostPathsClassifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
