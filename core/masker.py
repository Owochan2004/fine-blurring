# core/masker.py
import cv2
import numpy as np

def apply_blur(roi: np.ndarray, kernel_size: int = 31) -> np.ndarray:
    h, w = roi.shape[:2]
    if h < 16 or w < 16:
        return cv2.GaussianBlur(roi, (15, 15), 0)
    # INTER_AREA promedia bloques de píxeles sin aliasing ni destellos de brillo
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

    h_img, w_img = frame.shape[:2]

    for (x1, y1, x2, y2), mask_binary in zip(boxes, masks):
        # Asegurar limites dentro del fotograma
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        # 1. Extraer exclusivamente la ROI del fotograma
        roi = frame[y1:y2, x1:x2]
        roi_mask = mask_binary[y1:y2, x1:x2]

        if roi.size == 0 or not np.any(roi_mask):
            continue

        # 2. Ofuscar unicamente la ROI pequena (ultrarrápido)
        if filter_type == "pixelate":
            obfuscated_roi = apply_pixelation(roi, pix_scale)
        else:
            obfuscated_roi = apply_blur(roi, blur_k)

        # 3. Fusión condicional directa en memoria uint8 (sin conversiones float pesadas)
        mask_bool = roi_mask.astype(bool)
        roi[mask_bool] = obfuscated_roi[mask_bool]
        frame[y1:y2, x1:x2] = roi

    return frame