"""
tests/test_ml.py
================
pytest suite for the Machine Learning classification module (Step 5).

Tests:
- build_pipeline structure
- train_classifier with cross-validation and GridSearchCV
- predict_single and predict_with_confidence
- save_model and load_model serialization round-trip
- train_both_classifiers end-to-end integration with SQLite
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.pipeline import Pipeline

from db.crud import create_category, create_ticket
from db.database import get_connection, initialise_database
from ml.classifier import (
    build_pipeline,
    load_model,
    predict_single,
    predict_with_confidence,
    save_model,
    train_both_classifiers,
    train_classifier,
)


@pytest.fixture()
def sample_training_data() -> tuple[list[str], list[str]]:
    """Return balanced sample text inputs and labels for fast testing."""
    texts = [
        # Billing
        "I need a refund for my subscription charge",
        "Why was I billed twice this month?",
        "Incorrect credit card transaction for invoice",
        "Payment failed but money was deducted from bank",
        "Requesting payment receipt for order",
        # Technical
        "Application crashes on launch with error 500",
        "API returning internal server error on endpoint",
        "Cannot connect to the server database",
        "System freeze when uploading attachment file",
        "Bug in software update causes blank screen",
        # Shipping
        "Where is my package and delivery tracking",
        "Order has not arrived after two weeks",
        "Delivery tracking status shows delivered but missing",
        "Damaged item received in transit shipment",
        "Courier lost the package during shipping transit",
    ]
    labels = [
        "Billing", "Billing", "Billing", "Billing", "Billing",
        "Technical", "Technical", "Technical", "Technical", "Technical",
        "Shipping", "Shipping", "Shipping", "Shipping", "Shipping",
    ]
    return texts, labels


@pytest.fixture()
def temp_ml_db(tmp_path: Path) -> Path:
    """Create a temporary SQLite DB populated with tickets for both category & urgency."""
    db_file = tmp_path / "test_ml.db"
    initialise_database(db_file)
    conn = get_connection(db_file)

    cat_billing = create_category(conn, "Billing")
    cat_tech = create_category(conn, "Technical")
    cat_shipping = create_category(conn, "Shipping")

    # Add sufficient tickets with both category and urgency
    tickets_data = [
        ("Charge dispute", "I was charged twice", cat_billing, "high"),
        ("Refund issue", "Need refund for billing", cat_billing, "low"),
        ("Overcharge", "Invoice amount incorrect", cat_billing, "medium"),
        ("Billing question", "Question about payment receipt", cat_billing, "low"),
        ("Duplicate charge", "Two deductions on statement", cat_billing, "high"),
        ("Server error", "500 internal server error", cat_tech, "critical"),
        ("App crashed", "App crashes on start", cat_tech, "high"),
        ("Bug found", "Button does not click", cat_tech, "medium"),
        ("Login issue", "Cannot login to user account", cat_tech, "high"),
        ("Crash report", "Exception thrown on submit", cat_tech, "critical"),
        ("Package delay", "Where is my parcel", cat_shipping, "low"),
        ("Lost order", "Shipping courier lost item", cat_shipping, "critical"),
        ("Damaged goods", "Item arrived broken in mail", cat_shipping, "high"),
        ("Wrong address", "Need to change shipment address", cat_shipping, "medium"),
        ("Delivery status", "When will order be delivered", cat_shipping, "low"),
    ]

    for subj, body, cat_id, urg in tickets_data:
        create_ticket(conn, subject=subj, body=body, category_id=cat_id, urgency=urg)

    conn.close()
    return db_file


# ===========================================================================
# Pipeline & Training Tests
# ===========================================================================

class TestClassifierPipeline:
    def test_build_pipeline_structure(self) -> None:
        """build_pipeline should return a Pipeline with tfidf and clf steps."""
        pipe = build_pipeline()
        assert isinstance(pipe, Pipeline)
        assert "tfidf" in pipe.named_steps
        assert "clf" in pipe.named_steps

    def test_train_classifier_returns_metrics(
        self, sample_training_data: tuple[list[str], list[str]]
    ) -> None:
        """train_classifier should perform GridSearchCV, cross-validation, and return metrics."""
        texts, labels = sample_training_data
        model, metrics = train_classifier(
            texts,
            labels,
            param_grid={"clf__C": [1.0]},
            cv_folds=2,
            test_size=0.2,
            random_state=42,
        )

        assert isinstance(model, Pipeline)
        assert "test_accuracy" in metrics
        assert "cv_mean_accuracy" in metrics
        assert "cv_std_accuracy" in metrics
        assert "best_params" in metrics
        assert 0.0 <= metrics["test_accuracy"] <= 1.0
        assert 0.0 <= metrics["cv_mean_accuracy"] <= 1.0

    def test_train_classifier_empty_input_raises(self) -> None:
        """train_classifier should raise ValueError on empty input."""
        with pytest.raises(ValueError, match="Cannot train classifier"):
            train_classifier([], [])


# ===========================================================================
# Inference Tests
# ===========================================================================

class TestClassifierInference:
    def test_predict_single(
        self, sample_training_data: tuple[list[str], list[str]]
    ) -> None:
        """predict_single should return a valid string class label."""
        texts, labels = sample_training_data
        model, _ = train_classifier(
            texts, labels, param_grid={"clf__C": [1.0]}, cv_folds=2, random_state=42
        )

        pred = predict_single(model, "My credit card was charged erroneously")
        assert isinstance(pred, str)
        assert pred in set(labels)

    def test_predict_with_confidence(
        self, sample_training_data: tuple[list[str], list[str]]
    ) -> None:
        """predict_with_confidence should return a label and confidence between 0 and 1."""
        texts, labels = sample_training_data
        model, _ = train_classifier(
            texts, labels, param_grid={"clf__C": [1.0]}, cv_folds=2, random_state=42
        )

        pred, conf = predict_with_confidence(model, "The app keeps crashing on startup")
        assert pred in set(labels)
        assert 0.0 <= conf <= 1.0


# ===========================================================================
# Model Persistence Tests
# ===========================================================================

class TestModelPersistence:
    def test_save_and_load_model(
        self, sample_training_data: tuple[list[str], list[str]], tmp_path: Path
    ) -> None:
        """Saved model should serialize and deserialize identically."""
        texts, labels = sample_training_data
        model, _ = train_classifier(
            texts, labels, param_grid={"clf__C": [1.0]}, cv_folds=2, random_state=42
        )

        model_path = tmp_path / "test_model.joblib"
        saved_path = save_model(model, model_path)
        assert saved_path.exists()

        loaded_model = load_model(saved_path)
        query = "Delivery is delayed and missing package"

        original_pred = predict_single(model, query)
        loaded_pred = predict_single(loaded_model, query)
        assert original_pred == loaded_pred

    def test_load_nonexistent_model_raises(self, tmp_path: Path) -> None:
        """load_model on nonexistent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_model(tmp_path / "missing_model.joblib")


# ===========================================================================
# End-to-End Orchestrator Integration Tests
# ===========================================================================

class TestTrainBothClassifiers:
    def test_train_both_classifiers_success(
        self, temp_ml_db: Path, tmp_path: Path
    ) -> None:
        """train_both_classifiers should train and save both category and urgency models."""
        models_dir = tmp_path / "models"
        results = train_both_classifiers(db_path=temp_ml_db, models_dir=models_dir)

        assert results["total_samples"] == 15
        assert "category_model" in results
        assert "urgency_model" in results

        cat_path = Path(results["category_model"]["model_path"])
        urg_path = Path(results["urgency_model"]["model_path"])
        assert cat_path.exists()
        assert urg_path.exists()

        assert "test_accuracy" in results["category_model"]["metrics"]
        assert "test_accuracy" in results["urgency_model"]["metrics"]
