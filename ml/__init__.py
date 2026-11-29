# ml/__init__.py
"""Machine Learning package — text classification pipelines, training, and inference."""

from .classifier import (
    build_pipeline,
    train_classifier,
    predict_single,
    predict_with_confidence,
    save_model,
    load_model,
    train_both_classifiers,
)

__all__ = [
    "build_pipeline",
    "train_classifier",
    "predict_single",
    "predict_with_confidence",
    "save_model",
    "load_model",
    "train_both_classifiers",
]
