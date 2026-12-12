# evaluation/eval_privacy_utility.py
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy import stats
import torch
from ultralytics import YOLO
import yaml

from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask

CLASS_NAMES = {
    0: "S-01_Pantallas",
    1: "S-02_Documentos",
    2: "S-03_Credenciales",
    3: "S-04_Rostros",
}

CONDITIONS = [
    {"id": "B1_Raw", "label": "B1: Video Crudo (Raw)", "mode": "raw"},
    {"id": "B2_GlobalBlur", "label": "B2: Desenfoque Global (sigma=15)", "mode": "global_blur"},
    {"id": "B3_BBoxBlur", "label": "B3: Censura Rígida BBox", "mode": "policy", "classes": [0, 1, 2, 3], "geom": "bbox", "filter": "blur"},
    {"id": "B4_FacesOnly", "label": "B4: Solo Rostros (tipo LA3D)", "mode": "policy", "classes": [3], "geom": "polygon", "filter": "solid"},
    {"id": "P1_Solid", "label": "P1: Propuesta (Sólido C0=0)", "mode": "policy", "classes": [0, 1, 2, 3], "geom": "polygon", "filter": "solid"},
    {"id": "P1_Pixelate", "label": "P1-Ablación: Propuesta (Pixelado N=16)", "mode": "policy", "classes": [0, 1, 2, 3], "geom": "polygon", "filter": "pixelate"},
    {"id": "P1_Blur", "label": "P1-Ablación: Propuesta (Gaussiano sigma=15)", "mode": "policy", "classes": [0, 1, 2, 3], "geom": "polygon", "filter": "blur"},
]


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            ins = prev_row[j + 1] + 1
            dele = curr_row[j] + 1
            sub = prev_row[j] + (c1 != c2)
            curr_row.append(min(ins, dele, sub))
        prev_row = curr_row
    return prev_row[-1]


class OCREvaluator:
    """Auditoría adversaria de legibilidad textual TLR_OCR y CER_OCR (Sección 3.4.2.C)."""

    def __init__(self):
        self.engine_name = "none"
        self.ocr = None
        try:
            from paddleocr import PaddleOCR
            self.ocr = PaddleOCR(lang="es")
            self.engine_name = "PaddleOCR"
        except Exception as e1:
            try:
                import easyocr
                self.ocr = easyocr.Reader(["es", "en"], gpu=torch.cuda.is_available(), verbose=False)
                self.engine_name = "EasyOCR"
            except Exception as e2:
                print(f"[!] Advertencia: OCR no disponible ({e1} | {e2}). TLR_OCR se omitirá.")

    def extract_text(self, crop: np.ndarray) -> str:
        if self.ocr is None or crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
            return ""
        try:
            if self.engine_name == "PaddleOCR":
                if hasattr(self.ocr, "predict"):
                    res = self.ocr.predict(crop)
                    tokens = []
                    for item in (res or []):
                        texts = item.get("rec_texts", []) if isinstance(item, dict) else getattr(item, "rec_texts", [])
                        scores = item.get("rec_scores", []) if isinstance(item, dict) else getattr(item, "rec_scores", [])
                        for t, s in zip(texts, scores):
                            if float(s) >= 0.40 and str(t).strip():
                                tokens.append(str(t).strip())
                    return " ".join(tokens).strip()
                res = self.ocr.ocr(crop)
                if not res or not res[0]:
                    return ""
                tokens = [line[1][0] for line in res[0] if line and len(line) > 1 and line[1][1] >= 0.40]
                return " ".join(tokens).strip()
            elif self.engine_name == "EasyOCR":
                res = self.ocr.readtext(crop, detail=1)
                tokens = [text for (_, text, conf) in res if conf >= 0.40]
                return " ".join(tokens).strip()
        except Exception:
            return ""
        return ""


def load_gt_instances(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    instances = []
    if not label_path.exists():
        return instances
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        coords = [float(x) for x in parts[1:]]
        mask = np.zeros((img_h, img_w), dtype=np.uint8)

        if len(coords) == 4:
            xc, yc, bw, bh = coords
            x1 = max(0, int((xc - bw / 2.0) * img_w))
            y1 = max(0, int((yc - bh / 2.0) * img_h))
            x2 = min(img_w, int((xc + bw / 2.0) * img_w))
            y2 = min(img_h, int((yc + bh / 2.0) * img_h))
            if x2 <= x1 or y2 <= y1:
                continue
            mask[y1:y2, x1:x2] = 1
        else:
            pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= img_w
            pts[:, 1] *= img_h
            poly = pts.astype(np.int32)
            cv2.fillPoly(mask, [poly], 1)
            ys, xs = np.where(mask > 0)
            if len(xs) == 0:
                continue
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

        area_1080p = float(np.sum(mask)) * ((1920.0 * 1080.0) / float(img_w * img_h))
        if area_1080p < 32 ** 2:
            scale_cat = "small (<32^2)"
        elif area_1080p <= 96 ** 2:
            scale_cat = "medium (32^2..96^2)"
        else:
            scale_cat = "large (>96^2)"

        instances.append(
            {
                "cls_id": cls_id,
                "bbox": (x1, y1, x2, y2),
                "mask": mask,
                "area_px": int(np.sum(mask)),
                "scale_cat": scale_cat,
            }
        )
    return instances


def build_applied_mask(frame_shape: tuple[int, int], boxes: list, masks: list, policy: dict) -> np.ndarray:
    h_img, w_img = frame_shape
    applied = np.zeros((h_img, w_img), dtype=np.uint8)
    if len(boxes) == 0 or len(masks) == 0:
        return applied

    geom = policy.get("mask_geometry", "polygon")
    dilate_px = int(policy.get("dilate_px", 11))
    kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        if dilate_px > 1 and geom == "polygon"
        else None
    )

    for (x1, y1, x2, y2), mask_bin in zip(boxes, masks):
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        if geom == "bbox":
            applied[y1:y2, x1:x2] = 1
        else:
            pad = (dilate_px // 2 + 2) if kernel is not None else 0
            rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
            rx2, ry2 = min(w_img, x2 + pad), min(h_img, y2 + pad)
            sub = mask_bin[ry1:ry2, rx1:rx2].astype(np.uint8)
            if kernel is not None:
                sub = cv2.dilate(sub, kernel, iterations=1)
            applied[ry1:ry2, rx1:rx2] = np.maximum(applied[ry1:ry2, rx1:rx2], sub)
    return applied


def compute_box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def detect_neutral_persons(ref_detector: YOLO, img: np.ndarray, device: int | str) -> list[tuple[tuple[int, int, int, int], float]]:
    res = ref_detector.predict(img, classes=[0], conf=0.35, iou=0.50, device=device, verbose=False)[0]
    out = []
    if res.boxes is not None and len(res.boxes) > 0:
        for box, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            out.append(((int(box[0]), int(box[1]), int(box[2]), int(box[3])), float(conf)))
    return out


def compute_ap50(gt_list: list[list[tuple[int, int, int, int]]], pred_list: list[list[tuple[tuple[int, int, int, int], float]]]) -> float:
    total_gt = sum(len(g) for g in gt_list)
    if total_gt == 0:
        return 1.0
    all_preds = []
    for img_idx, preds in enumerate(pred_list):
        for box, conf in preds:
            all_preds.append((conf, img_idx, box))
    all_preds.sort(key=lambda x: x[0], reverse=True)

    matched = [np.zeros(len(g), dtype=bool) for g in gt_list]
    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)

    for idx, (_, img_idx, pbox) in enumerate(all_preds):
        gts = gt_list[img_idx]
        best_iou, best_j = 0.0, -1
        for j, gbox in enumerate(gts):
            if matched[img_idx][j]:
                continue
            iou = compute_box_iou(pbox, gbox)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= 0.50 and best_j != -1:
            matched[img_idx][best_j] = True
            tp[idx] = 1.0
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / float(total_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx_change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx_change + 1] - mrec[idx_change]) * mpre[idx_change + 1]))


def run_evaluation(
    dataset_yaml: str = "datasets/privacy_seg/dataset.yaml",
    model_path: str = "weights/best.engine",
    pt_model_path: str = "weights/best.pt",
    ref_detector_path: str = "yolov8x.pt",
    out_dir: str = "results",
    save_visuals: int = 12,
):
    out_path = Path(out_dir)
    vis_dir = out_path / "visual_samples"
    out_path.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    yaml_path = Path(dataset_yaml)
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    ds_root = Path(cfg.get("path", yaml_path.parent))
    if not ds_root.is_absolute():
        ds_root = (Path.cwd() / ds_root).resolve()
    test_img_dir = ds_root / cfg.get("test", "images/test")
    test_lbl_dir = ds_root / "labels" / "test"

    img_files = sorted([p for p in test_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    print(f"[*] Corpus de evaluación cargado: {len(img_files)} imágenes en {test_img_dir}")

    # 1. Métricas de segmentación YOLO en split test (mAP@50, Precision, Recall)
    eval_weights = pt_model_path if Path(pt_model_path).exists() else model_path
    print(f"[*] Evaluando mAP@50 de segmentación en test con '{eval_weights}'...")
    yolo_eval = YOLO(eval_weights, task="segment")
    val_res = yolo_eval.val(data=str(yaml_path), split="test", imgsz=640, verbose=False)

    seg_metrics = {
        "mAP50_mask": round(float(val_res.seg.map50), 4),
        "mAP50_95_mask": round(float(val_res.seg.map), 4),
        "precision_mask": round(float(val_res.seg.mp), 4),
        "recall_mask": round(float(val_res.seg.mr), 4),
        "per_class_map50": {},
    }
    for cid, cname in CLASS_NAMES.items():
        if cid < len(val_res.seg.maps):
            seg_metrics["per_class_map50"][cname] = round(float(val_res.seg.ap50[cid]), 4)

    # 2. Inicializar segmentador del middleware, OCR y detector abierto YOLOv8x
    segmenter = InstanceSegmenter(model_path=model_path)
    ocr_eval = OCREvaluator()
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[*] Cargando detector abierto de referencia ({ref_detector_path}) para utilidad analítica...")
    ref_detector = YOLO(ref_detector_path)

    # Precargar ground truth, textos OCR base (B1) y detecciones neutras base (B1)
    cached_items = []
    raw_person_gts = []
    for img_file in img_files:
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_insts = load_gt_instances(test_lbl_dir / f"{img_file.stem}.txt", w, h)

        # Extraer texto OCR base en entidades contextuales (S-01, S-02, S-03)
        for inst in gt_insts:
            if inst["cls_id"] in (0, 1, 2) and ocr_eval.ocr is not None:
                x1, y1, x2, y2 = inst["bbox"]
                inst["raw_text"] = ocr_eval.extract_text(img[y1:y2, x1:x2])
            else:
                inst["raw_text"] = ""

        # Detecciones de personas neutras en video crudo (línea base B1)
        raw_persons = detect_neutral_persons(ref_detector, img, device)
        raw_person_gts.append([b for (b, _) in raw_persons])
        cached_items.append((img_file, img, gt_insts, raw_persons))

    summary_rows = []
    scale_rows = []

    for cond in CONDITIONS:
        cid_name = cond["id"]
        print(f"\n[*] Evaluando condición experimental: {cond['label']} ...")

        cov_all = []
        cov_by_class = {0: [], 1: [], 2: [], 3: []}
        cov_by_scale = {"small (<32^2)": [], "medium (32^2..96^2)": [], "large (>96^2)": []}
        exposed_entities = 0
        total_entities = 0
        exposed_frames = 0
        total_sensitive_frames = 0

        ocr_raw_chars_total = 0
        ocr_leaked_chars_total = 0
        cer_values = []

        pred_persons_all = []
        miou_values = []

        for idx, (img_file, raw_img, gt_insts, raw_persons) in enumerate(cached_items):
            h, w = raw_img.shape[:2]
            segmenter._tracks.clear()  # Imágenes independientes en test

            if cond["mode"] == "raw":
                sanitized = raw_img.copy()
                applied_mask = np.zeros((h, w), dtype=np.uint8)
            elif cond["mode"] == "global_blur":
                sanitized = cv2.GaussianBlur(raw_img, (0, 0), sigmaX=15.0, sigmaY=15.0)
                applied_mask = np.ones((h, w), dtype=np.uint8)
            else:
                pol = DEFAULT_POLICY.copy()
                pol["target_classes"] = cond["classes"]
                pol["mask_geometry"] = cond["geom"]
                pol["filter_type"] = cond["filter"]
                boxes, masks = segmenter.infer(
                    raw_img,
                    target_classes=pol["target_classes"],
                    conf_thresh=pol["conf_threshold"],
                )
                sanitized = apply_selective_mask(raw_img.copy(), boxes, masks, pol)
                applied_mask = build_applied_mask((h, w), boxes, masks, pol)

            # Guardar muestras visuales comparativas
            if idx < save_visuals:
                cv2.imwrite(str(vis_dir / f"{img_file.stem}_{cid_name}.jpg"), sanitized)

            # A. TOE_compuesta (Nivel 1: Área, Nivel 2: ELF, Nivel 3: FLR)
            frame_has_exposure = False
            if len(gt_insts) > 0:
                total_sensitive_frames += 1

            for inst in gt_insts:
                total_entities += 1
                gt_m = inst["mask"]
                inter_px = int(np.sum((applied_mask > 0) & (gt_m > 0)))
                gt_px = max(1, inst["area_px"])
                c_it = (inter_px / float(gt_px)) * 100.0

                cov_all.append(c_it)
                if inst["cls_id"] in cov_by_class:
                    cov_by_class[inst["cls_id"]].append(c_it)
                cov_by_scale[inst["scale_cat"]].append(c_it)

                if c_it < 95.0:  # tau_cov = 95.0% (Sección 3.4.2.A)
                    exposed_entities += 1
                    frame_has_exposure = True

                # B. TLR_OCR y CER_OCR sobre entidades contextuales (S-01..S-03)
                if inst["cls_id"] in (0, 1, 2) and len(inst["raw_text"]) > 0 and ocr_eval.ocr is not None:
                    x1, y1, x2, y2 = inst["bbox"]
                    anon_text = ocr_eval.extract_text(sanitized[y1:y2, x1:x2])
                    raw_t = inst["raw_text"]
                    n_tot = len(raw_t)
                    dist = levenshtein_distance(raw_t, anon_text)
                    cer = min(1.0, dist / float(max(1, n_tot)))
                    leaked = max(0, n_tot - dist)

                    ocr_raw_chars_total += n_tot
                    ocr_leaked_chars_total += leaked
                    cer_values.append(cer)

            if frame_has_exposure:
                exposed_frames += 1

            # C. Utilidad Analítica Downstream (YOLOv8x en clase neutra person)
            anon_persons = detect_neutral_persons(ref_detector, sanitized, device)
            pred_persons_all.append(anon_persons)

            for rbox, _ in raw_persons:
                best_iou = 0.0
                for abox, _ in anon_persons:
                    best_iou = max(best_iou, compute_box_iou(rbox, abox))
                miou_values.append(best_iou)

        toe_area = float(np.mean(cov_all)) if cov_all else 0.0
        elf_pct = (exposed_entities / float(max(1, total_entities))) * 100.0
        flr_pct = (exposed_frames / float(max(1, total_sensitive_frames))) * 100.0

        tlr_ocr = (ocr_leaked_chars_total / float(max(1, ocr_raw_chars_total))) * 100.0 if ocr_raw_chars_total > 0 else 0.0
        cer_ocr = float(np.mean(cer_values)) if cer_values else 1.0

        ap_downstream = compute_ap50(raw_person_gts, pred_persons_all)
        delta_map_pct = max(0.0, (1.0 - ap_downstream) * 100.0)
        miou_downstream = float(np.mean(miou_values)) if miou_values else 1.0

        summary_rows.append(
            {
                "Condicion": cond["label"],
                "ID": cid_name,
                "TOE_area_pct": round(toe_area, 2),
                "ELF_pct": round(elf_pct, 2),
                "FLR_pct": round(flr_pct, 2),
                "TLR_OCR_pct": round(tlr_ocr, 2),
                "CER_OCR": round(cer_ocr, 4),
                "mAP_downstream": round(ap_downstream, 4),
                "Delta_mAP_pct": round(delta_map_pct, 2),
                "mIoU_downstream": round(miou_downstream, 4),
                "TOE_S01_Pantallas": round(float(np.mean(cov_by_class[0])) if cov_by_class[0] else 0.0, 2),
                "TOE_S02_Documentos": round(float(np.mean(cov_by_class[1])) if cov_by_class[1] else 0.0, 2),
                "TOE_S03_Credenciales": round(float(np.mean(cov_by_class[2])) if cov_by_class[2] else 0.0, 2),
                "TOE_S04_Rostros": round(float(np.mean(cov_by_class[3])) if cov_by_class[3] else 0.0, 2),
            }
        )

        for sc_name, vals in cov_by_scale.items():
            scale_rows.append(
                {
                    "Condicion": cond["label"],
                    "Escala_COCO": sc_name,
                    "Instancias": len(vals),
                    "TOE_area_pct": round(float(np.mean(vals)) if vals else 0.0, 2),
                }
            )

    df_summary = pd.DataFrame(summary_rows)
    df_scales = pd.DataFrame(scale_rows)

    df_summary.to_csv(out_path / "privacy_utility_summary.csv", index=False, encoding="utf-8-sig")
    df_scales.to_csv(out_path / "per_class_scale_metrics.csv", index=False, encoding="utf-8-sig")

    full_report = {
        "segmentation_test_metrics": seg_metrics,
        "ocr_engine": ocr_eval.engine_name,
        "reference_detector": ref_detector_path,
        "conditions": summary_rows,
        "scale_stratification": scale_rows,
    }
    (out_path / "full_eval_report.json").write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SEGMENTACIÓN EN TEST SET (YOLOv8s-seg) ===")
    print(json.dumps(seg_metrics, indent=2, ensure_ascii=False))
    print("\n=== TABLA COMPARATIVA PRIVACIDAD Y UTILIDAD (B1-B4 vs P1) ===")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluación Cuantitativa de Privacidad y Utilidad (Hito 4)")
    parser.add_argument("--data", default="datasets/privacy_seg/dataset.yaml")
    parser.add_argument("--model", default="weights/best.engine")
    parser.add_argument("--pt-model", default="weights/best.pt")
    parser.add_argument("--ref-detector", default="yolov8x.pt")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--save-visuals", type=int, default=12)
    args = parser.parse_args()

    run_evaluation(
        dataset_yaml=args.data,
        model_path=args.model,
        pt_model_path=args.pt_model,
        ref_detector_path=args.ref_detector,
        out_dir=args.out_dir,
        save_visuals=args.save_visuals,
    )