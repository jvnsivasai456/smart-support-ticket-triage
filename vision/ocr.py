"""Computer vision and OCR module for screenshot attachment preprocessing and entity extraction.

Uses OpenCV for image cleanup (grayscale, denoising, adaptive thresholding, deskewing)
and pytesseract for optical character recognition and downstream entity parsing.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    import pytesseract  # type: ignore[import-not-found]
except ImportError:
    pytesseract = None  # type: ignore[assignment]

from nlp.extractor import extract_all
from nlp.sentiment import score_compound

logger = logging.getLogger(__name__)

# Common installation candidates for Tesseract across platforms
_TESSERACT_CANDIDATES: list[str] = [
    shutil.which("tesseract") or "",
    os.environ.get("TESSERACT_CMD", ""),
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
]


def find_tesseract_binary() -> str | None:
    """Locate the Tesseract executable path on the system.

    Returns:
        Absolute string path to tesseract binary if found, else None.
    """
    for candidate in _TESSERACT_CANDIDATES:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            logger.debug("Found Tesseract binary at %s", candidate)
            return candidate
    return None


def configure_tesseract(custom_path: str | Path | None = None) -> bool:
    """Configure pytesseract to use the local Tesseract executable.

    Args:
        custom_path: Optional explicit path to the tesseract executable.

    Returns:
        True if Tesseract was successfully detected and configured, False otherwise.
    """
    binary_path = str(custom_path) if custom_path else find_tesseract_binary()
    if pytesseract is not None and binary_path and os.path.isfile(binary_path):
        pytesseract.pytesseract.tesseract_cmd = binary_path
        logger.info("Configured pytesseract binary: %s", binary_path)
        return True

    logger.warning("Tesseract binary not found; OCR functionality will operate in degraded mode.")
    return False


# Auto-configure upon module import
_IS_OCR_AVAILABLE = configure_tesseract()


def is_ocr_available() -> bool:
    """Check if Tesseract OCR is available and functional.

    Returns:
        True if pytesseract can run Tesseract engine, False otherwise.
    """
    if pytesseract is None or cv2 is None:
        return False
    try:
        ver = pytesseract.get_tesseract_version()
        return bool(ver)
    except Exception as exc:
        logger.debug("Tesseract check failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Image Preprocessing Functions (OpenCV)
# ---------------------------------------------------------------------------

def load_image(source: Path | str | np.ndarray) -> np.ndarray:
    """Load an image from a filepath or validate an in-memory numpy array.

    Args:
        source: File path (Path/str) or already-loaded numpy BGR/grayscale image.

    Returns:
        Numpy array representing the image.

    Raises:
        FileNotFoundError: If the specified image path does not exist.
        ValueError: If the file cannot be decoded as an image or array is empty.
    """
    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise ValueError("Provided image numpy array is empty.")
        return source.copy()

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        raise ValueError(f"OpenCV could not decode image at: {path}")

    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert a BGR or RGB image to single-channel grayscale.

    Args:
        img: Input image array.

    Returns:
        Grayscale single-channel 8-bit image array.
    """
    if len(img.shape) == 2:
        return img.copy()
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_image(
    img: np.ndarray,
    scale_factor: float = 1.0,
    min_dimension: int = 400,
) -> np.ndarray:
    """Upscale small images or apply scaling to improve OCR character recognition.

    Args:
        img: Input image array.
        scale_factor: Multiplier for image width and height.
        min_dimension: Minimum target height; if current height is smaller, upscale.

    Returns:
        Resized image array.
    """
    h, w = img.shape[:2]
    target_scale = scale_factor

    if h < min_dimension and h > 0:
        dim_scale = min_dimension / float(h)
        target_scale = max(target_scale, dim_scale)

    if abs(target_scale - 1.0) < 1e-3:
        return img.copy()

    new_w = max(1, int(w * target_scale))
    new_h = max(1, int(h * target_scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def denoise_image(
    img: np.ndarray,
    method: str = "gaussian",
    kernel_size: int = 3,
) -> np.ndarray:
    """Remove background noise and compression artifacts from screenshot image.

    Args:
        img: Input grayscale image array.
        method: Denoising algorithm: 'gaussian', 'median', or 'bilateral'.
        kernel_size: Aperture linear size for filtering (must be odd).

    Returns:
        Denoised image array.
    """
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    if method == "median":
        return cv2.medianBlur(img, k)
    if method == "bilateral":
        return cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
    return cv2.GaussianBlur(img, (k, k), 0)


def threshold_image(img: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Binarize grayscale image to separate dark text from light backgrounds.

    Args:
        img: Input grayscale image array.
        method: Binarization method: 'otsu', 'adaptive', or 'binary'.

    Returns:
        Binary black-and-white image array (0 and 255).
    """
    gray = to_grayscale(img)
    if method == "adaptive":
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2,
        )
    if method == "binary":
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        return binary

    # Default: Otsu's thresholding
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return otsu


def deskew_image(img: np.ndarray) -> np.ndarray:
    """Correct slight rotation / tilt in scanned screenshots or photos.

    Args:
        img: Input image array.

    Returns:
        Deskewed (straightened) image array.
    """
    gray = to_grayscale(img)
    # Invert so text is white on black background
    thresh = cv2.bitwise_not(threshold_image(gray, method="otsu"))
    coords = np.column_stack(np.where(thresh > 0))

    if coords.shape[0] < 20:
        return img.copy()

    angle = cv2.minAreaRect(coords)[-1]
    # OpenCV minAreaRect returns angles in [-90, 0] or [0, 90] depending on version
    if angle < -45:
        angle = -(90 + angle)
    elif angle > 45:
        angle = 90 - angle

    # Only rotate if tilt is noticeable (> 0.5 degrees and < 30 degrees)
    if abs(angle) < 0.5 or abs(angle) > 30:
        return img.copy()

    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def preprocess_screenshot(source: Path | str | np.ndarray) -> np.ndarray:
    """Complete image preprocessing pipeline optimized for screenshot text OCR.

    Pipeline stages:
    1. Load image and validate dimensions
    2. Upscale if image is smaller than OCR target height (400px)
    3. Convert to single-channel Grayscale
    4. Apply Gaussian denoising to remove compression artifacts
    5. Deskew slight orientation angles
    6. Apply Otsu's thresholding to yield crisp high-contrast binary text

    Args:
        source: Image path or numpy array.

    Returns:
        Cleaned binary image ready for Tesseract OCR.
    """
    img = load_image(source)
    scaled = resize_image(img, min_dimension=400)
    gray = to_grayscale(scaled)
    denoised = denoise_image(gray, method="gaussian", kernel_size=3)
    deskewed = deskew_image(denoised)
    binary = threshold_image(deskewed, method="otsu")
    return binary


# ---------------------------------------------------------------------------
# OCR and Entity Extraction
# ---------------------------------------------------------------------------

def extract_text_from_image(
    source: Path | str | np.ndarray,
    preprocess: bool = True,
    psm: int = 3,
) -> str:
    """Extract raw text from a screenshot image using Tesseract OCR.

    Args:
        source: Image path or numpy array.
        preprocess: If True, executes full OpenCV preprocessing pipeline first.
        psm: Page segmentation mode for Tesseract (default: 3 = fully automatic).

    Returns:
        Extracted text string, stripped of leading/trailing whitespace.
    """
    if not is_ocr_available():
        logger.warning("Tesseract engine not available; returning empty OCR string.")
        return ""

    img = preprocess_screenshot(source) if preprocess else load_image(source)
    config = f"--psm {psm}"
    try:
        text = pytesseract.image_to_string(img, config=config)
        return text.strip()
    except Exception as exc:
        logger.error("OCR extraction failed: %s", exc)
        return ""


def extract_data_from_screenshot(
    source: Path | str | np.ndarray,
    preprocess: bool = True,
) -> dict[str, Any]:
    """Preprocess screenshot, perform OCR, and extract structured business entities.

    Extracts:
    - Raw OCR text and character count
    - Order IDs (e.g. #12345, ORDER-9876)
    - Customer emails
    - Relevant dates
    - Currency amounts
    - Sentiment compound score of the OCR text

    Args:
        source: Image path or numpy array.
        preprocess: If True, applies OpenCV cleanup pipeline before OCR.

    Returns:
        Dictionary of extracted data and metadata.
    """
    raw_text = extract_text_from_image(source, preprocess=preprocess)
    entities = extract_all(raw_text)
    sentiment = score_compound(raw_text) if raw_text else 0.0

    result = {
        "text": raw_text,
        "char_count": len(raw_text),
        "entities": entities,
        "order_ids": entities.get("order_ids", []),
        "emails": entities.get("emails", []),
        "dates": entities.get("dates", []),
        "amounts": entities.get("amounts", []),
        "sentiment_score": sentiment,
        "preprocessed": preprocess,
        "ocr_available": is_ocr_available(),
    }
    logger.info(
        "Screenshot parsed: %d characters, orders=%s, emails=%s, amounts=%s",
        len(raw_text),
        result["order_ids"],
        result["emails"],
        result["amounts"],
    )
    return result


# ---------------------------------------------------------------------------
# Synthetic Screenshot Generation for Testing and Demos
# ---------------------------------------------------------------------------

def create_sample_screenshot(
    text_lines: list[str],
    output_path: Path | str | None = None,
    width: int = 700,
    height: int = 350,
    title: str = "SYSTEM ERROR REPORT",
) -> np.ndarray:
    """Generate a realistic mock customer support screenshot attachment.

    Renders a UI modal box with a header bar, title, and crisp typography.

    Args:
        text_lines: List of text strings to print inside the screenshot.
        output_path: Optional path to save the generated PNG image to disk.
        width: Image width in pixels.
        height: Image height in pixels.
        title: Header modal title.

    Returns:
        Numpy array representing the generated BGR image.
    """
    # Create white canvas
    img = np.full((height, width, 3), 248, dtype=np.uint8)

    # Outer border
    cv2.rectangle(img, (10, 10), (width - 10, height - 10), (200, 200, 200), 2)

    # Header bar (dark slate blue)
    cv2.rectangle(img, (10, 10), (width - 10, 50), (60, 40, 40), -1)
    cv2.putText(
        img,
        title,
        (25, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Window control dots (macOS/dialogue style)
    cv2.circle(img, (width - 30, 30), 6, (70, 70, 220), -1)
    cv2.circle(img, (width - 50, 30), 6, (70, 200, 220), -1)
    cv2.circle(img, (width - 70, 30), 6, (70, 200, 70), -1)

    # Content card background
    cv2.rectangle(img, (30, 70), (width - 30, height - 30), (255, 255, 255), -1)
    cv2.rectangle(img, (30, 70), (width - 30, height - 30), (220, 220, 220), 1)

    # Render body text lines
    y_start = 110
    line_spacing = 38
    for i, line in enumerate(text_lines):
        y = y_start + (i * line_spacing)
        if y > height - 40:
            break
        cv2.putText(
            img,
            line,
            (45, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        logger.info("Saved sample screenshot to %s", out)

    return img
