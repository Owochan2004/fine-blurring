# core/masker.py
import cv2
import numpy as np


def apply_blur(roi: np.ndarray, sigma: float = 15.0) -> np.ndarray:
    """Desenfoque gaussiano isotrópico G_sigma * I (Ecuación 19, sigma = 15)."""
    return cv2.GaussianBlur(roi, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))


def apply_pixelation(roi: np.ndarray, block_size: int = 16) -> np.ndarray:
    """Pixelado adaptativo por bloques P_N(I) (Ecuación 19, N = 16 px)."""
    h, w = roi.shape[:2]
    b = max(1, int(block_size))
    grid_w = max(1, w // b)
    grid_h = max(1, h // b)
    temp = cv2.resize(roi, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)


def apply_selective_mask(frame: np.ndarray, boxes: list, masks: list, policy: dict) -> np.ndarray:
    """
    Composición matricial dual selectiva in-memory (Ecuaciones 17, 18 y 19 / CU-04).
    """
    if len(boxes) == 0 or len(masks) == 0:
        return frame

    filter_type = policy.get("filter_type", "solid")
    mask_geometry = policy.get("mask_geometry", "polygon")
    blur_sigma = float(policy.get("blur_sigma", 15.0))
    pixelate_block = int(policy.get("pixelate_block", 16))
    dilate_px = int(policy.get("dilate_px", 11))
    kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        if dilate_px > 1 and mask_geometry == "polygon"
        else None
    )

    h_img, w_img = frame.shape[:2]

    for (x1, y1, x2, y2), mask_binary in zip(boxes, masks):
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue

        if mask_geometry == "bbox":
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            if filter_type == "solid":
                roi[:] = 0
            elif filter_type == "pixelate":
                roi[:] = apply_pixelation(roi, pixelate_block)
            else:
                roi[:] = apply_blur(roi, blur_sigma)
            frame[y1:y2, x1:x2] = roi
            continue

        pad = (dilate_px // 2 + 2) if kernel is not None else 0
        rx1 = max(0, x1 - pad)
        ry1 = max(0, y1 - pad)
        rx2 = min(w_img, x2 + pad)
        ry2 = min(h_img, y2 + pad)
        if rx2 <= rx1 or ry2 <= ry1:
            continue

        roi_mask = mask_binary[ry1:ry2, rx1:rx2].astype(np.uint8)
        if kernel is not None:
            roi_mask = cv2.dilate(roi_mask, kernel, iterations=1)

        if not np.any(roi_mask):
            continue

        roi = frame[ry1:ry2, rx1:rx2]
        mask_bool = roi_mask.astype(bool)

        if filter_type == "solid":
            roi[mask_bool] = 0
        elif filter_type == "pixelate":
            obfuscated_roi = apply_pixelation(roi, pixelate_block)
            roi[mask_bool] = obfuscated_roi[mask_bool]
        else:
            obfuscated_roi = apply_blur(roi, blur_sigma)
            roi[mask_bool] = obfuscated_roi[mask_bool]

        frame[ry1:ry2, rx1:rx2] = roi

    return frame