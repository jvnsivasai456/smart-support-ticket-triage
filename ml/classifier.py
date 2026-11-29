"""
ml/classifier.py
================
Machine Learning classification module for the Smart Customer Support Ticket Triage System.

Features
--------
- TF-IDF feature extraction combined with Logistic Regression
- Cross-validation evaluation
- Hyperparameter optimization via GridSearchCV
- Prediction functions with confidence probability scoring
- Model persistence (serialization and loading) via joblib
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from db.database import DEFAULT_DB_PATH, get_connection
from nlp.cleaner import clean_text

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = Path(__file__).parent / "models"


# ---------------------------------------------------------------------------
# Pipeline Construction
# ---------------------------------------------------------------------------

def build_pipeline(
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int = 5000,
    c_param: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42,
) -> Pipeline:
    """Construct a scikit-learn Pipeline with TF-IDF Vectorizer and Logistic Regression.

    Args:
        ngram_range: Lower and upper boundary of the range of n-values for n-grams.
        max_features: Number of top features ordered by term frequency across the corpus.
        c_param: Inverse of regularization strength for Logistic Regression.
        max_iter: Maximum number of iterations taken for the solvers to converge.
        random_state: Seed used by the random number generator.

    Returns:
        Configured :class:`sklearn.pipeline.Pipeline` instance.
    """
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=ngram_range,
                max_features=max_features,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                C=c_param,
                max_iter=max_iter,
                random_state=random_state,
                solver="lbfgs",
            ),
        ),
    ])
    logger.debug("Built TF-IDF + LogisticRegression pipeline")
    return pipeline


# ---------------------------------------------------------------------------
# Model Training & Tuning
# ---------------------------------------------------------------------------

def train_classifier(
    texts: list[str],
    labels: list[str],
    param_grid: Optional[dict[str, list[Any]]] = None,
    cv_folds: int = 3,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train a classifier with train/test split, cross-validation, and optional GridSearchCV.

    Args:
        texts: Raw or preprocessed ticket strings.
        labels: Corresponding ground-truth target classes.
        param_grid: Dictionary with parameters names as keys and lists of parameter settings
            to try as values. If None, default grid is used.
        cv_folds: Number of folds for cross-validation.
        test_size: Proportion of the dataset to include in the test split.
        random_state: Seed for reproducibility.

    Returns:
        Tuple containing:
            - Best trained :class:`Pipeline` estimator.
            - Dictionary of measured metrics (test accuracy, macro precision/recall/F1,
              cv_mean, cv_std, and best_params).
    """
    if len(texts) == 0 or len(labels) == 0:
        raise ValueError("Cannot train classifier on empty input data.")

    num_classes = len(set(labels))
    counts = pd.Series(labels).value_counts()
    min_class_count = int(counts.min()) if not counts.empty else 0
    test_count = int(len(texts) * test_size)

    # Stratified split requires test_count >= num_classes and at least 2 samples per class
    can_stratify = (
        num_classes > 1
        and min_class_count >= 2
        and test_count >= num_classes
        and (len(texts) - test_count) >= num_classes
    )

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels if can_stratify else None,
    )

    base_pipe = build_pipeline(random_state=random_state)

    if param_grid is None:
        param_grid = {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "clf__C": [0.5, 1.0, 5.0],
        }

    # Minimum class count in y_train dictates max cv folds
    class_counts = pd.Series(y_train).value_counts()
    min_count = int(class_counts.min()) if not class_counts.empty else 1
    can_stratify_cv = min_count >= 2
    actual_cv = max(2, min(cv_folds, min_count)) if can_stratify_cv else 2
    cv_splitter: Any = (
        StratifiedKFold(n_splits=actual_cv, shuffle=True, random_state=random_state)
        if can_stratify_cv
        else actual_cv
    )

    logger.info("Starting GridSearchCV with %d folds over %s", actual_cv, param_grid)
    grid_search = GridSearchCV(
        base_pipe,
        param_grid=param_grid,
        cv=cv_splitter,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_estimator: Pipeline = grid_search.best_estimator_
    best_params: dict[str, Any] = grid_search.best_params_

    # Cross-validation scores on train set
    cv_scores = cross_val_score(
        best_estimator,
        X_train,
        y_train,
        cv=cv_splitter,
        scoring="accuracy",
    )

    # Evaluate on held-out test set
    y_pred = best_estimator.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    metrics = {
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "classes": sorted(list(set(labels))),
        "best_params": best_params,
        "cv_mean_accuracy": round(float(np.mean(cv_scores)), 4),
        "cv_std_accuracy": round(float(np.std(cv_scores)), 4),
        "test_accuracy": round(test_acc, 4),
        "test_precision": round(float(precision), 4),
        "test_recall": round(float(recall), 4),
        "test_f1": round(float(f1), 4),
    }

    logger.info(
        "Trained model — Test Accuracy: %.4f, CV Mean: %.4f (+/- %.4f)",
        metrics["test_accuracy"],
        metrics["cv_mean_accuracy"],
        metrics["cv_std_accuracy"],
    )
    return best_estimator, metrics


# ---------------------------------------------------------------------------
# Prediction & Inference
# ---------------------------------------------------------------------------

def predict_single(model: Pipeline, text: str) -> str:
    """Predict the class label for a single ticket text.

    Args:
        model: Trained scikit-learn Pipeline.
        text: Input ticket text.

    Returns:
        Predicted class label string.
    """
    clean = clean_text(text)
    input_text = clean if clean else text
    prediction = model.predict([input_text])[0]
    return str(prediction)


def predict_with_confidence(model: Pipeline, text: str) -> tuple[str, float]:
    """Predict the class label along with its probability confidence score.

    Args:
        model: Trained scikit-learn Pipeline with predict_proba.
        text: Input ticket text.

    Returns:
        Tuple of (predicted_class, confidence_score_between_0_and_1).
    """
    clean = clean_text(text)
    input_text = clean if clean else text
    probs = model.predict_proba([input_text])[0]
    best_idx = int(np.argmax(probs))
    pred_class = str(model.classes_[best_idx])
    confidence = float(probs[best_idx])
    return pred_class, round(confidence, 4)


# ---------------------------------------------------------------------------
# Model Persistence
# ---------------------------------------------------------------------------

def save_model(model: Pipeline, output_path: Path | str) -> Path:
    """Serialize and save a trained Pipeline to disk via joblib.

    Args:
        model: Trained scikit-learn Pipeline.
        output_path: Target filesystem path for the serialized model (.joblib).

    Returns:
        Path to the saved model file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    logger.info("Saved model to %s", output_path)
    return output_path


def load_model(model_path: Path | str) -> Pipeline:
    """Load a previously serialized scikit-learn Pipeline from disk.

    Args:
        model_path: Path to the .joblib model file.

    Returns:
        Deserialized :class:`Pipeline` instance.

    Raises:
        FileNotFoundError: If *model_path* does not exist.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model: Pipeline = joblib.load(model_path)
    logger.debug("Loaded model from %s", model_path)
    return model


# ---------------------------------------------------------------------------
# High-Level Orchestrator
# ---------------------------------------------------------------------------

def train_both_classifiers(
    db_path: Path | str = DEFAULT_DB_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Train, evaluate, and save both Category and Urgency classifiers from SQLite data.

    Args:
        db_path: Path to the SQLite database.
        models_dir: Directory where trained models will be saved.

    Returns:
        Dictionary containing measured evaluation metrics for both models
        and paths to saved model files.
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    sql = """
        SELECT
            t.ticket_id,
            t.subject,
            t.body,
            t.urgency,
            c.name AS category_name
        FROM tickets t
        JOIN categories c ON t.category_id = c.category_id
        WHERE t.urgency IS NOT NULL AND c.name IS NOT NULL
    """
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(sql, conn)
    finally:
        conn.close()

    if df.empty:
        raise ValueError(f"No ticket records found in database at {db_path} to train classifiers.")

    # Combine subject and body for text features
    texts = (df["subject"].fillna("") + " " + df["body"].fillna("")).tolist()
    categories = df["category_name"].tolist()
    urgencies = df["urgency"].tolist()

    logger.info("Loaded %d samples for classifier training from %s", len(texts), db_path)

    # 1. Train Category Classifier
    logger.info("--- Training Category Classifier ---")
    cat_model, cat_metrics = train_classifier(texts, categories)
    cat_path = save_model(cat_model, models_dir / "category_model.joblib")

    # 2. Train Urgency Classifier
    logger.info("--- Training Urgency Classifier ---")
    urg_model, urg_metrics = train_classifier(texts, urgencies)
    urg_path = save_model(urg_model, models_dir / "urgency_model.joblib")

    result = {
        "total_samples": len(texts),
        "category_model": {
            "model_path": str(cat_path),
            "metrics": cat_metrics,
        },
        "urgency_model": {
            "model_path": str(urg_path),
            "metrics": urg_metrics,
        },
    }

    logger.info(
        "Classifier training complete. Category Acc=%.4f, Urgency Acc=%.4f",
        cat_metrics["test_accuracy"],
        urg_metrics["test_accuracy"],
    )
    return result
