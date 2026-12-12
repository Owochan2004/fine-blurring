# evaluation/eval_ocr_only.py
import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask
from evaluation.eval_privacy_utility import CONDITIONS, levenshtein_distance, load_gt_instances


class RobustOCREvaluator:
    """Auditoría adversaria OCR con validación en caliente y respaldo EasyOCR en GPU."""

    def __init__(self):
        self.engine_name = "none"
        self.ocr = None
        dummy_crop = np.full((64, 160, 3), 255, dtype=np.uint8)

        # 1. Intentar PaddleOCR sin oneDNN/PIR
        try:
            from paddleocr import PaddleOCR
            try:
                self.ocr = PaddleOCR(
                    lang="es",
                    enable_mkldnn=False,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                )
            except TypeError:
                self.ocr = PaddleOCR(lang="es", enable_mkldnn=False)

            self.engine_name = "PaddleOCR"
            _ = self._run_raw_ocr(dummy_crop)  # Forzar validación del kernel C++
            print("[*] Motor OCR activo y verificado: PaddleOCR")
            return
        except Exception as e1:
            print(f"[!] PaddleOCR omitido por incompatibilidad de kernel en Windows ({type(e1).__name__}).")
            self.ocr = None
            self.engine_name = "none"

        # 2. Respaldo directo en PyTorch CUDA: EasyOCR
        try:
            import easyocr
            self.ocr = easyocr.Reader(["es", "en"], gpu=torch.cuda.is_available(), verbose=False)
            self.engine_name = "EasyOCR"
            _ = self._run_raw_ocr(dummy_crop)
            print(f"[*] Motor OCR activo y verificado: EasyOCR (GPU={torch.cuda.is_available()})")
        except Exception as e2:
            raise RuntimeError(
                f"No se pudo iniciar ningún motor OCR ({e2}). Ejecuta: pip install easyocr"
            )

    def _run_raw_ocr(self, work: np.ndarray) -> str:
        if self.engine_name == "PaddleOCR":
            if hasattr(self.ocr, "predict"):
                res = self.ocr.predict(work)
                tokens = []
                for item in (res or []):
                    texts = item.get("rec_texts", []) if isinstance(item, dict) else getattr(item, "rec_texts", [])
                    scores = item.get("rec_scores", []) if isinstance(item, dict) else getattr(item, "rec_scores", [])
                    for t, s in zip(texts, scores):
                        if float(s) >= 0.35 and str(t).strip():
                            tokens.append(str(t).strip())
                return " ".join(tokens).strip()
            res = self.ocr.ocr(work)
            if not res or not res[0]:
                return ""
            tokens = [line[1][0] for line in res[0] if line and len(line) > 1 and line[1][1] >= 0.35]
            return " ".join(tokens).strip()

        res = self.ocr.readtext(work, detail=1)
        tokens = [text for (_, text, conf) in res if conf >= 0.35]
        return " ".join(tokens).strip()

    def extract_text(self, crop_bgr: np.ndarray) -> str:
        if self.ocr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 10 or crop_bgr.shape[1] < 10:
            return ""
        work = np.ascontiguousarray(crop_bgr)
        h, w = work.shape[:2]
        if min(h, w) < 96:
            work = cv2.resize(work, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        try:
            return self._run_raw_ocr(work)
        except Exception:
            return ""


def main(
    dataset_yaml: str = "datasets/privacy_seg/dataset.yaml",
    model_path: str = "weights/best.engine",
    results_dir: str = "results",
):
    rdir = Path(results_dir)
    csv_path = rdir / "privacy_utility_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró {csv_path}")

    yaml_path = Path(dataset_yaml)
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    ds_root = Path(cfg.get("path", yaml_path.parent))
    if not ds_root.is_absolute():
        ds_root = (Path.cwd() / ds_root).resolve()

    test_img_dir = ds_root / cfg.get("test", "images/test")
    test_lbl_dir = ds_root / "labels" / "test"
    img_files = sorted([p for p in test_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    ocr_eval = RobustOCREvaluator()
    segmenter = InstanceSegmenter(model_path=model_path)

    text_items = []
    sample_logged = 0
    for img_file in img_files:
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_insts = load_gt_instances(test_lbl_dir / f"{img_file.stem}.txt", w, h)
        valid_ctx = []
        for inst in gt_insts:
            if inst["cls_id"] in (0, 1, 2):
                x1, y1, x2, y2 = inst["bbox"]
                raw_t = ocr_eval.extract_text(img[y1:y2, x1:x2])
                if len(raw_t) >= 3:
                    inst["raw_text"] = raw_t
                    valid_ctx.append(inst)
                    if sample_logged < 3:
                        print(f"  [Muestra OCR Raw] Clase {inst['cls_id']} -> '{raw_t[:60]}'")
                        sample_logged += 1
        if valid_ctx:
            text_items.append((img, valid_ctx))

    print(f"[*] Imágenes con texto legible detectado en B1_Raw: {len(text_items)}")

    ocr_updates = {}
    for cond in CONDITIONS:
        cid = cond["id"]
        raw_chars = 0
        leaked_chars = 0
        cer_vals = []

        for raw_img, valid_ctx in text_items:
            segmenter._tracks.clear()
            if cond["mode"] == "raw":
                sanitized = raw_img
            elif cond["mode"] == "global_blur":
                sanitized = cv2.GaussianBlur(raw_img, (0, 0), sigmaX=15.0, sigmaY=15.0)
            else:
                pol = DEFAULT_POLICY.copy()
                pol["target_classes"] = cond["classes"]
                pol["mask_geometry"] = cond["geom"]
                pol["filter_type"] = cond["filter"]
                boxes, masks = segmenter.infer(
                    raw_img, target_classes=pol["target_classes"], conf_thresh=pol["conf_threshold"]
                )
                sanitized = apply_selective_mask(raw_img.copy(), boxes, masks, pol)

            for inst in valid_ctx:
                x1, y1, x2, y2 = inst["bbox"]
                anon_t = ocr_eval.extract_text(sanitized[y1:y2, x1:x2])
                raw_t = inst["raw_text"]
                n_tot = len(raw_t)
                dist = levenshtein_distance(raw_t, anon_t)
                cer = min(1.0, dist / float(max(1, n_tot)))
                leaked = max(0, n_tot - dist)

                raw_chars += n_tot
                leaked_chars += leaked
                cer_vals.append(cer)

        tlr_pct = (leaked_chars / float(max(1, raw_chars))) * 100.0 if raw_chars > 0 else 0.0
        cer_mean = float(np.mean(cer_vals)) if cer_vals else 1.0
        ocr_updates[cid] = (round(tlr_pct, 2), round(cer_mean, 4))

    df = pd.read_csv(csv_path)
    for idx, row in df.iterrows():
        cid = row["ID"]
        if cid in ocr_updates:
            df.at[idx, "TLR_OCR_pct"] = ocr_updates[cid][0]
            df.at[idx, "CER_OCR"] = ocr_updates[cid][1]

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    json_path = rdir / "full_eval_report.json"
    if json_path.exists():
        rep = json.loads(json_path.read_text(encoding="utf-8"))
        rep["ocr_engine"] = ocr_eval.engine_name
        for c_row in rep.get("conditions", []):
            cid = c_row.get("ID")
            if cid in ocr_updates:
                c_row["TLR_OCR_pct"] = ocr_updates[cid][0]
                c_row["CER_OCR"] = ocr_updates[cid][1]
        json_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== TABLA A ACTUALIZADA CON AUDITORÍA OCR ===")
    print(
        df[["Condicion", "ID", "TOE_area_pct", "TLR_OCR_pct", "CER_OCR", "Delta_mAP_pct", "mIoU_downstream"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()