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
            verbose=False
        )
        result = results[0]

        if result.masks is None or len(result.masks) == 0:
            return matched_boxes, matched_masks

        classes = result.boxes.cls.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        masks = result.masks.data.cpu().numpy()

        for cls_id, box, mask in zip(classes, boxes, masks):
            if cls_id in target_classes:
                # Redimensionar la mascara binaria al tamaño del fotograma
                mask_full = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                binary_mask = (mask_full > 0.5).astype(np.uint8)

                matched_boxes.append(box)
                matched_masks.append(binary_mask)

        return matched_boxes, matched_masks