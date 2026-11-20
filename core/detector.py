# core/detector.py
import cv2
import torch
import numpy as np
from ultralytics import YOLO

class InstanceSegmenter:
    def __init__(self, model_path: str = "yolov8n-seg.pt"):
        # Detectar aceleración por hardware NVIDIA
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"[*] Inicializando motor de inferencia en dispositivo: {self.device}")
        self.model = YOLO(model_path)
        # Precalentar el modelo en GPU si está disponible
        if self.device.startswith("cuda"):
            self.model.to(self.device)

    def infer(self, frame: np.ndarray, target_classes: list, conf_thresh: float = 0.45):
        h, w = frame.shape[:2]
        matched_boxes = []
        matched_masks = []

        # Inferencia con aceleración GPU (device configurado)
        results = self.model.predict(
            source=frame,
            conf=conf_thresh,
            device=self.device,
            verbose=False,
        )
        result = results[0]

        if result.masks is None or len(result.masks) == 0:
            return matched_boxes, matched_masks

        classes = result.boxes.cls.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        masks = result.masks.data.cpu().numpy()

        for cls_id, box, mask in zip(classes, boxes, masks):
            if cls_id in target_classes:
                x1, y1, x2, y2 = box
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                # Escalar coordenadas de la caja al tamaño nativo de la máscara (ej. 160x160)
                mh, mw = mask.shape[:2]
                mx1 = max(0, int(x1 * mw / w))
                my1 = max(0, int(y1 * mh / h))
                mx2 = min(mw, max(mx1 + 1, int(x2 * mw / w)))
                my2 = min(mh, max(my1 + 1, int(y2 * mh / h)))

                # Redimensionar solo el recorte de la ROI en lugar de todo el fotograma 1080p/720p
                roi_mask_small = mask[my1:my2, mx1:mx2]
                roi_mask_resized = cv2.resize(
                    roi_mask_small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR
                )

                binary_mask = np.zeros((h, w), dtype=np.uint8)
                binary_mask[y1:y2, x1:x2] = (roi_mask_resized > 0.5).astype(np.uint8)

                matched_boxes.append([x1, y1, x2, y2])
                matched_masks.append(binary_mask)

        return matched_boxes, matched_masks