"""Unit and integration tests for the computer vision and OCR screenshot module."""

from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np
import pytest

from vision.ocr import (
    configure_tesseract,
    create_sample_screenshot,
    denoise_image,
    deskew_image,
    extract_data_from_screenshot,
    extract_text_from_image,
    find_tesseract_binary,
    is_ocr_available,
    load_image,
    preprocess_screenshot,
    resize_image,
    threshold_image,
    to_grayscale,
)


@pytest.fixture
def sample_synthetic_image() -> np.ndarray:
    """Fixture providing a crisp synthetic image with known support text."""
    lines = [
        "Payment Failed for Order #84729",
        "Customer email: billing-help@example.com",
        "Transaction Date: 2026-04-12",
        "Charged Amount: $149.50",
    ]
    return create_sample_screenshot(lines, width=700, height=300)


@pytest.fixture
def sample_image_file(sample_synthetic_image: np.ndarray, tmp_path: Path) -> Path:
    """Fixture providing a saved PNG image file path."""
    file_path = tmp_path / "test_screenshot.png"
    cv2.imwrite(str(file_path), sample_synthetic_image)
    return file_path


# ===========================================================================
# Configuration & Availability Tests
# ===========================================================================

class TestTesseractConfiguration:
    def test_find_tesseract_binary(self) -> None:
        """find_tesseract_binary should locate tesseract binary if installed."""
        binary = find_tesseract_binary()
        # When installed on the system, binary should not be empty
        if binary is not None:
            assert Path(binary).is_file()

    def test_configure_tesseract(self) -> None:
        """configure_tesseract should succeed when tesseract binary exists."""
        binary = find_tesseract_binary()
        if binary:
            assert configure_tesseract(binary) is True
        else:
            assert configure_tesseract("/nonexistent/binary") is False

    def test_is_ocr_available(self) -> None:
        """is_ocr_available should return a boolean status."""
        status = is_ocr_available()
        assert isinstance(status, bool)


# ===========================================================================
# Preprocessing Unit Tests (OpenCV)
# ===========================================================================

class TestImagePreprocessing:
    def test_load_image_numpy(self, sample_synthetic_image: np.ndarray) -> None:
        """load_image with numpy array should return an equivalent copy."""
        loaded = load_image(sample_synthetic_image)
        assert isinstance(loaded, np.ndarray)
        assert loaded.shape == sample_synthetic_image.shape

    def test_load_image_from_path(self, sample_image_file: Path) -> None:
        """load_image with file path should load valid BGR image."""
        loaded = load_image(sample_image_file)
        assert isinstance(loaded, np.ndarray)
        assert len(loaded.shape) == 3
        assert loaded.shape[2] == 3

    def test_load_image_missing_raises_file_not_found(self) -> None:
        """load_image with missing path must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_image("non_existent_image_12345.png")

    def test_load_image_empty_array_raises_value_error(self) -> None:
        """load_image with empty numpy array must raise ValueError."""
        with pytest.raises(ValueError, match="empty"):
            load_image(np.array([]))

    def test_to_grayscale(self, sample_synthetic_image: np.ndarray) -> None:
        """to_grayscale should return a 2D single-channel 8-bit array."""
        gray = to_grayscale(sample_synthetic_image)
        assert len(gray.shape) == 2
        assert gray.dtype == np.uint8

        # Passing already grayscale image should return copy without errors
        gray_again = to_grayscale(gray)
        assert gray_again.shape == gray.shape

    def test_resize_image_upscale_small(self) -> None:
        """resize_image should upscale image whose height is below min_dimension."""
        small = np.zeros((100, 200, 3), dtype=np.uint8)
        resized = resize_image(small, min_dimension=400)
        assert resized.shape[0] >= 400
        assert resized.shape[1] >= 800

    def test_resize_image_noop_for_sufficient_dimension(self) -> None:
        """resize_image should not alter image already meeting minimum dimension."""
        large = np.zeros((500, 800, 3), dtype=np.uint8)
        resized = resize_image(large, scale_factor=1.0, min_dimension=400)
        assert resized.shape == large.shape

    def test_denoise_image_methods(self, sample_synthetic_image: np.ndarray) -> None:
        """denoise_image should execute gaussian, median, and bilateral filters."""
        gray = to_grayscale(sample_synthetic_image)
        g_blur = denoise_image(gray, method="gaussian", kernel_size=3)
        assert g_blur.shape == gray.shape

        m_blur = denoise_image(gray, method="median", kernel_size=3)
        assert m_blur.shape == gray.shape

        b_blur = denoise_image(gray, method="bilateral")
        assert b_blur.shape == gray.shape

    def test_threshold_image_methods(self, sample_synthetic_image: np.ndarray) -> None:
        """threshold_image should produce binary arrays consisting only of 0 and 255."""
        gray = to_grayscale(sample_synthetic_image)
        for method in ("otsu", "adaptive", "binary"):
            thresh = threshold_image(gray, method=method)
            assert thresh.shape == gray.shape
            unique_vals = set(np.unique(thresh))
            assert unique_vals.issubset({0, 255})

    def test_deskew_image(self, sample_synthetic_image: np.ndarray) -> None:
        """deskew_image should return an image array without altering dimensions."""
        gray = to_grayscale(sample_synthetic_image)
        deskewed = deskew_image(gray)
        assert deskewed.shape == gray.shape

    def test_preprocess_screenshot_end_to_end(self, sample_synthetic_image: np.ndarray) -> None:
        """preprocess_screenshot pipeline should produce clean 2D binary image."""
        binary = preprocess_screenshot(sample_synthetic_image)
        assert len(binary.shape) == 2
        assert binary.shape[0] >= 400  # min dimension check
        assert set(np.unique(binary)).issubset({0, 255})


# ===========================================================================
# Synthetic Generation & OCR Integration Tests
# ===========================================================================

class TestOCRAndExtraction:
    def test_create_sample_screenshot_file_and_array(self, tmp_path: Path) -> None:
        """create_sample_screenshot should render and save an image to disk."""
        out_file = tmp_path / "saved_sample.png"
        img = create_sample_screenshot(
            ["Ticket #1001", "Customer logged out"],
            output_path=out_file,
            width=500,
            height=250,
            title="ALERT",
        )
        assert isinstance(img, np.ndarray)
        assert out_file.exists()
        assert out_file.stat().st_size > 0

    @pytest.mark.skipif(not is_ocr_available(), reason="Tesseract OCR binary not available")
    def test_extract_text_from_image_accuracy(self, sample_synthetic_image: np.ndarray) -> None:
        """extract_text_from_image should extract words from synthetic screenshot."""
        text = extract_text_from_image(sample_synthetic_image, preprocess=True)
        assert len(text) > 0
        assert "Payment" in text or "Order" in text
        assert "#84729" in text or "84729" in text

    @pytest.mark.skipif(not is_ocr_available(), reason="Tesseract OCR binary not available")
    def test_extract_data_from_screenshot_entities(self, sample_synthetic_image: np.ndarray) -> None:
        """extract_data_from_screenshot should extract structured entities from screenshot."""
        data = extract_data_from_screenshot(sample_synthetic_image, preprocess=True)
        assert data["ocr_available"] is True
        assert data["char_count"] > 0
        assert any("84729" in o for o in data["order_ids"])
        assert any("billing-help@example.com" in e for e in data["emails"])
        assert isinstance(data["sentiment_score"], float)

    def test_extract_data_from_screenshot_missing_ocr_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When OCR is unavailable, function should gracefully return empty fields without crashing."""
        monkeypatch.setattr("vision.ocr.is_ocr_available", lambda: False)
        empty_img = np.zeros((100, 100, 3), dtype=np.uint8)
        data = extract_data_from_screenshot(empty_img)
        assert data["ocr_available"] is False
        assert data["text"] == ""
        assert data["char_count"] == 0
        assert data["order_ids"] == []
