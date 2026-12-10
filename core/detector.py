# core/detector.py
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from config.policies import DEFAULT_POLICY


@dataclass
class _TrackedMask:
    cls_id: int
    conf: float
    box: tuple[int, int, int, int]
    mask: np.ndarray
    ttl: int


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


class InstanceSegmenter:
    def __init__(self, model_path: str = "weights/best.engine", imgsz: int = 640):
        self.model_path = str(model_path)
        self.imgsz = imgsz
        self.use_cuda = torch.cuda.is_available()
        self.device = 0 if self.use_cuda else "cpu"
        self.is_exported = Path(self.model_path).suffix.lower() in {".engine", ".onnx"}
        self._tracks: list[_TrackedMask] = []

        dev_label = f"cuda:{self.device}" if self.use_cuda else "cpu"
        print(f"[*] Inicializando motor de inferencia ({Path(self.model_path).name}) en dispositivo: {dev_label}")

        if self.is_exported:
            self.model = YOLO(self.model_path, task="segment")
        else:
            self.model = YOLO(self.model_path)
            self.model.to(f"cuda:{self.device}" if self.use_cuda else "cpu")

    def infer(
        self,
        frame: np.ndarray,
        target_classes: list[int] | None = None,
        conf_thresh: float = 0.34,
        iou_thresh: float = 0.65,
    ) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray]]:
        if target_classes is not None and len(target_classes) == 0:
            self._tracks.clear()
            return [], []

        class_thresholds: dict[int, float] = DEFAULT_POLICY.get("class_thresholds", {})
        class_holds: dict[int, int] = DEFAULT_POLICY.get("class_hold_frames", {})
        hyst_ratio: float = float(DEFAULT_POLICY.get("hysteresis_ratio", 0.70))

        active_thresholds = [class_thresholds.get(c, conf_thresh) for c in (target_classes or [0, 1, 2, 3])]
        min_query_conf = max(0.14, min(active_thresholds) * hyst_ratio)

        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=min_query_conf,
            iou=iou_thresh,
            agnostic_nms=False,
            classes=target_classes,
            device=self.device,
            verbose=False,
        )

        h, w = frame.shape[:2]
        res = results[0]

        current_detections: list[tuple[int, float, tuple[int, int, int, int], np.ndarray]] = []
        if res.boxes is not None and res.masks is not None and len(res.boxes) > 0:
            raw_cls = res.boxes.cls.cpu().numpy().astype(int)
            raw_conf = res.boxes.conf.cpu().numpy()
            raw_boxes = res.boxes.xyxy.cpu().numpy().astype(int)
            polys = res.masks.xy

            for cid, cval, box, poly in zip(raw_cls, raw_conf, raw_boxes, polys):
                if poly is None or len(poly) < 3:
                    continue
                x1 = max(0, min(w - 1, int(box[0])))
                y1 = max(0, min(h - 1, int(box[1])))
                x2 = max(0, min(w, int(box[2])))
                y2 = max(0, min(h, int(box[3])))
                if x2 <= x1 or y2 <= y1:
                    continue

                mask_bin = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask_bin, [poly.astype(np.int32)], 1)
                current_detections.append((int(cid), float(cval), (x1, y1, x2, y2), mask_bin))

        matched_track_indices = set()
        updated_tracks: list[_TrackedMask] = []

        # Permitir emparejamiento cruzado entre rectángulos de mano (screen=0 y credential=2)
        handheld_group = {0, 2}

        for cid, cval, box, mask_bin in current_detections:
            base_th = class_thresholds.get(cid, conf_thresh)

            best_idx = -1
            best_iou = 0.22
            for idx, tr in enumerate(self._tracks):
                if idx in matched_track_indices:
                    continue
                same_family = (tr.cls_id == cid) or (tr.cls_id in handheld_group and cid in handheld_group)
                if not same_family:
                    continue
                score = _box_iou(box, tr.box)
                if score > best_iou:
                    best_iou = score
                    best_idx = idx

            if best_idx != -1:
                tr = self._tracks[best_idx]
                if cval >= base_th * hyst_ratio:
                    matched_track_indices.add(best_idx)
                    # Mantener clase previa si la nueva no la supera por margen claro (evita parpadeo card<->screen)
                    locked_cls = cid if (cid == tr.cls_id or cval > tr.conf + 0.15) else tr.cls_id
                    hold_ttl = int(class_holds.get(locked_cls, 5))
                    updated_tracks.append(
                        _TrackedMask(cls_id=locked_cls, conf=cval, box=box, mask=mask_bin, ttl=hold_ttl)
                    )
            else:
                if cval >= base_th:
                    hold_ttl = int(class_holds.get(cid, 5))
                    updated_tracks.append(
                        _TrackedMask(cls_id=cid, conf=cval, box=box, mask=mask_bin, ttl=hold_ttl)
                    )

        for idx, tr in enumerate(self._tracks):
            if idx in matched_track_indices:
                continue
            if target_classes is not None and tr.cls_id not in target_classes:
                continue
            if tr.ttl > 1 and tr.mask.shape == (h, w):
                updated_tracks.append(
                    _TrackedMask(cls_id=tr.cls_id, conf=tr.conf, box=tr.box, mask=tr.mask, ttl=tr.ttl - 1)
                )

        self._tracks = updated_tracks

        boxes = [tr.box for tr in self._tracks]
        masks = [tr.mask for tr in self._tracks]
        return boxes, masks