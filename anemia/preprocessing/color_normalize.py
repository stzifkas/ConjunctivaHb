"""
Color normalization preprocessing for anemia detection.
Critical for preserving color information (pallor) while normalizing lighting.
"""
import logging
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from fastai.vision.core import PILImage
from fastai.vision.data import Transform

logger = logging.getLogger('anemia.preprocessing')


def detect_eye_region(image: np.ndarray) -> Optional[np.ndarray]:
    """Detect eye region using Haar cascade."""
    eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
    eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
    
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
    eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(eyes) > 0:
        eye = max(eyes, key=lambda x: x[2] * x[3])
        x, y, w, h = eye
        padding = 20
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        return image[y:y+h, x:x+w]
    
    return None


def normalize_lighting(image: np.ndarray) -> np.ndarray:
    """
    Normalize lighting while preserving color information.
    Uses LAB color space - only normalizes L (lightness), preserves a* and b* (color).
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_normalized = clahe.apply(l)
    
    lab_normalized = cv2.merge([l_normalized, a, b])
    return cv2.cvtColor(lab_normalized, cv2.COLOR_LAB2RGB)


def white_balance(image: np.ndarray) -> np.ndarray:
    """
    White balance correction to normalize color temperature.
    Critical for anemia detection - ensures consistent color representation.
    """
    img = image.astype(np.float32)
    
    mean_r = np.mean(img[:, :, 0])
    mean_g = np.mean(img[:, :, 1])
    mean_b = np.mean(img[:, :, 2])
    
    mean_gray = (mean_r + mean_g + mean_b) / 3.0
    
    if mean_r > 0 and mean_g > 0 and mean_b > 0:
        img[:, :, 0] = np.clip(img[:, :, 0] * (mean_gray / mean_r), 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] * (mean_gray / mean_g), 0, 255)
        img[:, :, 2] = np.clip(img[:, :, 2] * (mean_gray / mean_b), 0, 255)
    
    return img.astype(np.uint8)


def enhance_conjunctiva(image: np.ndarray) -> np.ndarray:
    """
    Enhance conjunctiva color visibility while preserving color accuracy.
    Preserves hue (color) and only adjusts saturation/brightness minimally.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    
    s = cv2.multiply(s, 1.15)
    s = np.clip(s, 0, 255).astype(np.uint8)
    
    v = cv2.multiply(v, 1.05)
    v = np.clip(v, 0, 255).astype(np.uint8)
    
    hsv = cv2.merge([h, s, v])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def normalize_color_space(image: np.ndarray) -> np.ndarray:
    """
    Normalize color space to match dataset conditions.
    Ensures consistent color representation across different cameras.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    a_mean = np.mean(a)
    b_mean = np.mean(b)
    
    a_normalized = a.astype(np.float32) - a_mean + 128
    b_normalized = b.astype(np.float32) - b_mean + 128
    
    a_normalized = np.clip(a_normalized, 0, 255).astype(np.uint8)
    b_normalized = np.clip(b_normalized, 0, 255).astype(np.uint8)
    
    lab_normalized = cv2.merge([l, a_normalized, b_normalized])
    return cv2.cvtColor(lab_normalized, cv2.COLOR_LAB2RGB)


def resize_to_dataset_format(image: np.ndarray, target_size: tuple = (1067, 800)) -> np.ndarray:
    """Resize to match dataset image dimensions."""
    return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)


def preprocess_image(
    image_path: Path,
    output_path: Optional[Path] = None,
    detect_eye: bool = True,
    normalize: bool = True,
    white_balance_enabled: bool = True,
    enhance: bool = True,
    resize: bool = True,
    normalize_color: bool = True
) -> np.ndarray:
    """
    Preprocess an image for inference.
    
    Args:
        image_path: Path to input image
        output_path: Optional path to save preprocessed image
        detect_eye: Whether to detect and crop eye region
        normalize: Whether to normalize lighting
        white_balance_enabled: Whether to apply white balance
        enhance: Whether to enhance conjunctiva visibility
        resize: Whether to resize to dataset format
        normalize_color: Whether to normalize color space
        
    Returns:
        Preprocessed image as numpy array
    """
    logger.debug(f"Preprocessing image: {image_path}")
    
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    if detect_eye:
        eye_region = detect_eye_region(img)
        if eye_region is not None:
            img = eye_region
        else:
            logger.warning("Could not detect eye region, using full image")
    
    if white_balance_enabled:
        img = white_balance(img)
    
    if normalize_color:
        img = normalize_color_space(img)
    
    if normalize:
        img = normalize_lighting(img)
    
    if enhance:
        img = enhance_conjunctiva(img)
    
    if resize:
        img = resize_to_dataset_format(img)
    
    if output_path:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), img_bgr)
        logger.info(f"Preprocessed image saved to: {output_path}")
    
    return img


def preprocess_for_segmented_model(
    image_path: Path,
    output_path: Optional[Path] = None
) -> np.ndarray:
    """
    Preprocess segmented conjunctiva image.
    Focuses on color normalization - critical for pallor detection.
    """
    logger.debug(f"Preprocessing segmented image: {image_path}")
    
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    img = white_balance(img)
    img = normalize_color_space(img)
    img = normalize_lighting(img)
    img = enhance_conjunctiva(img)
    img = resize_to_dataset_format(img)
    
    if output_path:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), img_bgr)
        logger.info(f"Preprocessed segmented image saved to: {output_path}")
    
    return img


class ColorNormalize(Transform):
    """Transform to normalize color during training - matches inference preprocessing."""
    
    def encodes(self, x: PILImage) -> PILImage:
        """Apply color normalization to PILImage."""
        img_np = np.array(x)
        
        img_np = white_balance(img_np)
        img_np = normalize_color_space(img_np)
        img_np = normalize_lighting(img_np)
        img_np = enhance_conjunctiva(img_np)
        
        return PILImage.create(img_np)

