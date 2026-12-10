# scripts/finetune_mobile_screens.py
import random
import shutil
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def _overlaps(box_a: tuple[int, int, int, int], lines: list[str], w: int, h: int) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    for ln in lines:
        parts = ln.split()
        if len(parts) < 7:
            continue
        xs = [float(parts[i]) * w for i in range(1, len(parts), 2)]
        ys = [float(parts[i]) * h for i in range(2, len(parts), 2)]
        bx1, by1, bx2, by2 = min(xs), min(ys), max(xs), max(ys)
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
            if inter / min(area_a, area_b) > 0.15:
                return True
    return False


def generate_smartphone_samples(base: Path, count: int = 240, seed: int = 99):
    random.seed(seed)
    np.random.seed(seed)

    for old in base.rglob("synth_phone_*.*"):
        old.unlink()

    img_dir = base / "images" / "train"
    lbl_dir = base / "labels" / "train"

    # Extraer texturas de pantallas reales (clase 0)
    screen_crops = []
    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        if lbl_path.stem.startswith("synth_"):
            continue
        img_path = img_dir / f"{lbl_path.stem}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for ln in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) < 7 or int(parts[0]) != 0:
                continue
            coords = np.array([float(x) for x in parts[1:]], dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= w
            coords[:, 1] *= h
            x, y, bw, bh = cv2.boundingRect(coords.astype(np.int32))
            if bw >= 60 and bh >= 60:
                screen_crops.append(img[y : y + bh, x : x + bw].copy())

    bg_candidates = [p for p in sorted(img_dir.glob("*.jpg")) if p.stem.startswith(("coco_", "oid_", "wider_", "lab_"))]
    created = 0

    for idx in range(count):
        bg_path = random.choice(bg_candidates)
        bg_lbl_path = lbl_dir / f"{bg_path.stem}.txt"
        canvas = cv2.imread(str(bg_path))
        if canvas is None or not screen_crops:
            continue

        bh, bw = canvas.shape[:2]
        lines = [ln.strip() for ln in bg_lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        for _ in range(random.randint(1, 2)):
            tex = random.choice(screen_crops)
            # Proporción smartphone vertical u horizontal pequeño
            phone_w = random.randint(36, 108)
            aspect = random.uniform(1.75, 2.15)
            phone_h = int(phone_w * aspect)
            if random.random() < 0.3:
                phone_w, phone_h = phone_h, phone_w

            bezel = max(2, int(min(phone_w, phone_h) * 0.06))
            inner_w = max(20, phone_w - 2 * bezel)
            inner_h = max(20, phone_h - 2 * bezel)

            screen_tex = cv2.resize(tex, (inner_w, inner_h), interpolation=cv2.INTER_AREA)
            # Simular brillo alto típico de pantalla OLED/LCD en cámara
            screen_tex = np.clip(screen_tex.astype(np.float32) * random.uniform(1.05, 1.35) + 12, 0, 255).astype(np.uint8)

            body = np.full((phone_h, phone_w, 3), random.randint(18, 42), dtype=np.uint8)
            body[bezel : bezel + inner_h, bezel : bezel + inner_w] = screen_tex
            mask = np.full((phone_h, phone_w), 255, dtype=np.uint8)

            # Perspectiva e inclinación en mano
            src_q = np.array([[0, 0], [phone_w, 0], [phone_w, phone_h], [0, phone_h]], dtype=np.float32)
            jitter = np.random.uniform(-0.18, 0.18, size=(4, 2)).astype(np.float32)
            jitter[:, 0] *= phone_w
            jitter[:, 1] *= phone_h
            dst_q = src_q + jitter
            dst_q[:, 0] -= dst_q[:, 0].min()
            dst_q[:, 1] -= dst_q[:, 1].min()
            ow = int(np.ceil(dst_q[:, 0].max()))
            oh = int(np.ceil(dst_q[:, 1].max()))
            if ow < 24 or oh < 24 or ow >= bw - 20 or oh >= bh - 20:
                continue

            H = cv2.getPerspectiveTransform(src_q, dst_q)
            w_body = cv2.warpPerspective(body, H, (ow, oh))
            w_mask = cv2.warpPerspective(mask, H, (ow, oh), flags=cv2.INTER_NEAREST)

            placed = False
            for _ in range(12):
                px = random.randint(5, max(5, bw - ow - 5))
                py = random.randint(5, max(5, bh - oh - 5))
                if not _overlaps((px, py, px + ow, py + oh), lines, bw, bh):
                    placed = True
                    break
            if not placed:
                continue

            roi = canvas[py : py + oh, px : px + ow]
            alpha = (w_mask.astype(np.float32) / 255.0)[:, :, None]
            canvas[py : py + oh, px : px + ow] = (
                w_body.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
            ).astype(np.uint8)

            poly = dst_q + np.array([px, py], dtype=np.float32)
            poly[:, 0] = np.clip(poly[:, 0] / bw, 0.0, 1.0)
            poly[:, 1] = np.clip(poly[:, 1] / bh, 0.0, 1.0)
            poly_str = "0 " + " ".join(f"{x:.6f} {y:.6f}" for x, y in poly)
            lines.append(poly_str)

        stem = f"synth_phone_{idx:04d}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        created += 1

    print(f"[1/3] {created} muestras sintéticas de pantallas móviles generadas en TRAIN.")


def run_safe_finetune():
    base = Path("datasets/privacy_seg")
    v1_pt = Path("weights/best_v1.pt")
    if not v1_pt.exists():
        shutil.copy2("weights/best.pt", v1_pt)

    generate_smartphone_samples(base, count=240)
    for cache_file in base.rglob("*.cache"):
        cache_file.unlink(missing_ok=True)

    print("[2/3] Ejecutando fine-tune seguro (22 épocas, backbone congelado freeze=10)...")
    model = YOLO(str(v1_pt))
    results = model.train(
        data="datasets/privacy_seg/dataset.yaml",
        epochs=22,
        patience=10,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        amp=True,
        freeze=10,
        lr0=0.0008,
        lrf=0.05,
        degrees=15.0,
        scale=0.5,
        project="runs_privacy",
        name="yolov8s_seg_v2",
        exist_ok=True,
    )

    cand_pt = Path(results.save_dir) / "weights" / "best.pt"

    print("[3/3] Comparando best_v1 vs best_v2 sobre partición inédita TEST...")
    m_v1 = YOLO(str(v1_pt)).val(data="datasets/privacy_seg/dataset.yaml", split="test", imgsz=640, iou=0.50, device=0, verbose=False)
    m_v2 = YOLO(str(cand_pt)).val(data="datasets/privacy_seg/dataset.yaml", split="test", imgsz=640, iou=0.50, device=0, verbose=False)

    print(f"  v1 TEST Mask mAP@50: {m_v1.seg.map50:.4f} (screen={m_v1.seg.maps[0]:.4f}, face={m_v1.seg.maps[3]:.4f})")
    print(f"  v2 TEST Mask mAP@50: {m_v2.seg.map50:.4f} (screen={m_v2.seg.maps[0]:.4f}, face={m_v2.seg.maps[3]:.4f})")

    if m_v2.seg.map50 >= m_v1.seg.map50 - 0.005:
        shutil.copy2(cand_pt, "weights/best.pt")
        print("[OK] v2 aprobado y copiado a weights/best.pt. Ejecuta: python -m core.export_trt")
    else:
        shutil.copy2(v1_pt, "weights/best.pt")
        print("[!] v2 degradó métricas en TEST; se restauró automáticamente weights/best_v1.pt.")


if __name__ == "__main__":
    run_safe_finetune()