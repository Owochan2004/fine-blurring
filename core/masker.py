# core/masker.py
import cv2
import numpy as np


def apply_blur(roi: np.ndarray, kernel_size: int = 31) -> np.ndarray:
    h, w = roi.shape[:2]
    if h < 16 or w < 16:
        return cv2.GaussianBlur(roi, (15, 15), 0)
    small = cv2.resize(roi, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    blurred_small = cv2.GaussianBlur(small, (15, 15), 0)
    return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_pixelation(roi: np.ndarray, scale: float = 0.06) -> np.ndarray:
    h, w = roi.shape[:2]
    small_w = max(1, int(w * scale))
    small_h = max(1, int(h * scale))
    temp = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)


def apply_selective_mask(frame: np.ndarray, boxes: list, masks: list, policy: dict) -> np.ndarray:
    """
    Aplica la ofuscacion destructiva in-memory unicamente sobre las regiones
    acotadas por las coordenadas espaciales, sin procesar el fondo neutro.
    """
    if len(boxes) == 0 or len(masks) == 0:
        return frame

    filter_type = policy.get("filter_type", "blur")
    blur_k = policy.get("blur_kernel", 31)
    pix_scale = policy.get("pixelate_scale", 0.06)
    dilate_px = int(policy.get("dilate_px", 7))
    kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        if dilate_px > 1
        else None
    )

    h_img, w_img = frame.shape[:2]

    for (x1, y1, x2, y2), mask_binary in zip(boxes, masks):
        mask_work = mask_binary.astype(np.uint8)
        if kernel is not None:
            mask_work = cv2.dilate(mask_work, kernel, iterations=1)
            pad = dilate_px // 2 + 1
            x1, y1 = x1 - pad, y1 - pad
            x2, y2 = x2 + pad, y2 + pad

        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))

        if x2 <= x1 or y2 <= y1:
            continue

        roi = frame[y1:y2, x1:x2]
        roi_mask = mask_work[y1:y2, x1:x2]

        if roi.size == 0 or not np.any(roi_mask):
            continue

        if filter_type == "pixelate":
            obfuscated_roi = apply_pixelation(roi, pix_scale)
        else:
            obfuscated_roi = apply_blur(roi, blur_k)

        mask_bool = roi_mask.astype(bool)
        roi[mask_bool] = obfuscated_roi[mask_bool]
        frame[y1:y2, x1:x2] = roi

    return frame