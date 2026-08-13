"""
Core OCR engine: preprocessing + text extraction with confidence scoring.

Pipeline: grayscale -> denoise -> deskew -> adaptive threshold -> pytesseract
"""

import cv2
import numpy as np
import pytesseract
from pytesseract import Output


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Collapse the 3-channel RGB matrix into a single intensity channel."""
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray) -> np.ndarray:
    """Smooth out sensor noise and small artifacts before thresholding."""
    return cv2.GaussianBlur(gray, (5, 5), 0)


def deskew(gray: np.ndarray) -> np.ndarray:
    """
    Detect the dominant text angle and rotate the image so lines are
    horizontal. Falls back to the original image if no clear angle
    is found (e.g. blank or very sparse images).
    """
    inverted = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))

    if coords.shape[0] < 20:
        return gray

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5:
        return gray

    (h, w) = gray.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        gray, matrix, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    """Force each pixel to pure black/white using Otsu's method."""
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def preprocess(image: np.ndarray) -> np.ndarray:
    """Run the full preprocessing pipeline and return the cleaned image."""
    gray = to_grayscale(image)
    blurred = denoise(gray)
    straightened = deskew(blurred)
    binary = adaptive_threshold(straightened)
    return binary


PSM_MODES = {
    "Automatic (mixed layout)": 3,
    "Single uniform block": 6,
    "Single line": 7,
    "Sparse text (scattered)": 11,
}


def extract_text(
    processed_image: np.ndarray,
    psm: int = 3,
    confidence_threshold: float = 80.0,
):
    """
    Run pytesseract on a preprocessed image and return structured results.

    Returns a dict with:
      - full_text: all accepted words joined together
      - words: list of {text, confidence, accepted, bbox}
      - avg_confidence: mean confidence across accepted words
    """
    config = f"--psm {psm}"
    data = pytesseract.image_to_data(
        processed_image, config=config, output_type=Output.DICT
    )

    words = []
    accepted_words = []
    accepted_confidences = []

    n_boxes = len(data["text"])
    for i in range(n_boxes):
        text = data["text"][i].strip()
        if not text:
            continue

        conf = float(data["conf"][i])
        if conf < 0:
            continue

        accepted = conf >= confidence_threshold
        word_entry = {
            "text": text,
            "confidence": conf,
            "accepted": accepted,
            "bbox": {
                "x": data["left"][i],
                "y": data["top"][i],
                "w": data["width"][i],
                "h": data["height"][i],
            },
        }
        words.append(word_entry)

        if accepted:
            accepted_words.append(text)
            accepted_confidences.append(conf)

    avg_confidence = (
        sum(accepted_confidences) / len(accepted_confidences)
        if accepted_confidences else 0.0
    )

    return {
        "full_text": " ".join(accepted_words),
        "words": words,
        "avg_confidence": avg_confidence,
        "total_words_detected": len(words),
        "words_accepted": len(accepted_words),
    }


def draw_confidence_boxes(image: np.ndarray, words: list) -> np.ndarray:
    """
    Draw bounding boxes over each detected word, green for accepted
    (>= threshold), red for rejected. Useful for visual confirmation.
    """
    output = image.copy()
    if len(output.shape) == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)

    for word in words:
        box = word["bbox"]
        color = (0, 200, 0) if word["accepted"] else (0, 0, 220)
        pt1 = (box["x"], box["y"])
        pt2 = (box["x"] + box["w"], box["y"] + box["h"])
        cv2.rectangle(output, pt1, pt2, color, 2)

    return output