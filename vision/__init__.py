"""Computer vision and OCR module package for screenshot preprocessing and entity extraction."""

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

__all__ = [
    "configure_tesseract",
    "create_sample_screenshot",
    "denoise_image",
    "deskew_image",
    "extract_data_from_screenshot",
    "extract_text_from_image",
    "find_tesseract_binary",
    "is_ocr_available",
    "load_image",
    "preprocess_screenshot",
    "resize_image",
    "threshold_image",
    "to_grayscale",
]
