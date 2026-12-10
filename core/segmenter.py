# core/segmenter.py
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = {
    0: "screen",
    1: "document",
    2: "credential",
    3: "face",
}


@dataclass
class SensitiveRegion:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    mask: np.ndarray  # Máscara binaria uint8 (0 o 255) en resolución nativa del cuadro


class PrivacySegmenter:
    def __init__(
        self,
        engine_path: str = "weights/best.engine",
        onnx_fallback: str = "weights/best.onnx",
        conf: float = 0.45,
        iou: float = 0.50,
        imgsz: int = 640,
        device: int = 0,
    ):
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

        eng = Path(engine_path)
        onx = Path(onnx_fallback)
        if eng.exists():
            self.backend = "TensorRT"
            self.model = YOLO(str(eng), task="segment")
        elif onx.exists():
            self.backend = "ONNXRuntime"
            self.model = YOLO(str(onx), task="segment")
        else:
            raise FileNotFoundError(f"No se encontró ni {eng} ni {onx}.")

    def segment(self, frame_bgr: np.ndarray) -> list[SensitiveRegion]:
        h, w = frame_bgr.shape[:2]
        results = self.model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )

        res = results[0]
        if res.boxes is None or res.masks is None or len(res.boxes) == 0:
            return []

        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy().astype(int)
        raw_masks = res.masks.data.cpu().numpy()

        regions: list[SensitiveRegion] = []
        for cls_id, conf_val, box, rmask in zip(cls_ids, confs, boxes, raw_masks):
            x1 = max(0, min(w - 1, int(box[0])))
            y1 = max(0, min(h - 1, int(box[1])))
            x2 = max(0, min(w, int(box[2])))
            y2 = max(0, min(h, int(box[3])))

            # Filtrar detecciones diminutas (< 24x24 px según Sección 3.3.3)
            if (x2 - x1) < 24 or (y2 - y1) < 24:
                continue

            resized = cv2.resize(rmask, (w, h), interpolation=cv2.INTER_LINEAR)
            bin_mask = (resized > 0.5).astype(np.uint8) * 255

            regions.append(
                SensitiveRegion(
                    class_id=int(cls_id),
                    class_name=CLASS_NAMES.get(int(cls_id), f"class_{cls_id}"),
                    confidence=float(conf_val),
                    bbox_xyxy=(x1, y1, x2, y2),
                    mask=bin_mask,
                )
            )

        return regions