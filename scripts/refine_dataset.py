# scripts/refine_dataset.py
import random
from pathlib import Path
import cv2
import numpy as np


def poly_str_to_pts(tokens: list[str], w: int, h: int) -> np.ndarray:
    coords = [float(x) for x in tokens]
    pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
    pts[:, 0] *= w
    pts[:, 1] *= h
    return pts


def pts_to_poly_str(cls_id: int, pts: np.ndarray, w: int, h: int) -> str:
    norm = pts.copy()
    norm[:, 0] = np.clip(norm[:, 0] / w, 0.0, 1.0)
    norm[:, 1] = np.clip(norm[:, 1] / h, 0.0, 1.0)
    flat = " ".join(f"{x:.6f} {y:.6f}" for x, y in norm)
    return f"{cls_id} {flat}"


def clean_public_labels(base: Path):
    """Elimina 'book' (clase 1) de COCO/OID y multitudes ruidosas de WIDER FACE."""
    removed_imgs = 0
    cleaned_lbls = 0

    for split in ("train", "val", "test"):
        img_dir = base / "images" / split
        lbl_dir = base / "labels" / split

        for lbl_path in sorted(lbl_dir.glob("*.txt")):
            stem = lbl_path.stem
            # Nunca tocar tus capturas propias etiquetadas en CVAT
            if stem.startswith("lab_"):
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            new_lines = []

            if stem.startswith(("coco_", "oid_")):
                # Conservar solo pantallas (clase 0); descartar 'book' (clase 1)
                for ln in lines:
                    if ln.startswith("0 "):
                        new_lines.append(ln)
            elif stem.startswith("wider_"):
                # Descartar escenas de multitud (> 5 rostros) y rostros muy pequeños
                if len(lines) <= 5:
                    for ln in lines:
                        parts = ln.split()
                        xs = [float(parts[i]) for i in range(1, len(parts), 2)]
                        ys = [float(parts[i]) for i in range(2, len(parts), 2)]
                        if (max(xs) - min(xs)) >= 0.04 and (max(ys) - min(ys)) >= 0.05:
                            new_lines.append(ln)
            else:
                new_lines = lines

            if not new_lines:
                lbl_path.unlink(missing_ok=True)
                img_file = img_dir / f"{stem}.jpg"
                if img_file.exists():
                    img_file.unlink()
                    removed_imgs += 1
            elif len(new_lines) != len(lines):
                lbl_path.write_text("\n".join(new_lines), encoding="utf-8")
                cleaned_lbls += 1

    print(f"[1/2] Limpieza completada: {removed_imgs} imágenes ruidosas removidas, {cleaned_lbls} etiquetas depuradas.")


def collect_cutouts(base: Path, split: str) -> dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Extrae recortes RGBA + polígono de documentos (clase 1) y credenciales (clase 2) del mismo split."""
    cutouts = {1: [], 2: []}
    img_dir = base / "images" / split
    lbl_dir = base / "labels" / split

    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        stem = lbl_path.stem
        if not (stem.startswith("lab_") or stem.startswith("midv_")):
            continue
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        for ln in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) < 7:
                continue
            cls_id = int(parts[0])
            if cls_id not in cutouts:
                continue

            pts = poly_str_to_pts(parts[1:], w, h)
            x, y, bw, bh = cv2.boundingRect(pts.astype(np.int32))
            if bw < 30 or bh < 30:
                continue

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts.astype(np.int32)], 255)

            crop_bgr = img[y : y + bh, x : x + bw].copy()
            crop_mask = mask[y : y + bh, x : x + bw].copy()
            rel_pts = pts - np.array([x, y], dtype=np.float32)
            cutouts[cls_id].append((crop_bgr, crop_mask, rel_pts))

    return cutouts


def _boxes_overlap(box_a: tuple[int, int, int, int], existing_lines: list[str], w: int, h: int) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    for ln in existing_lines:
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
            if inter / min(area_a, area_b) > 0.12:
                return True
    return False


def synthesize_multiscale_samples(base: Path, seed: int = 42):
    """Genera composiciones con perspectiva solo en TRAIN sin ocluir etiquetas existentes."""
    random.seed(seed)
    np.random.seed(seed)

    for old in base.rglob("synth_*.*"):
        old.unlink()

    # Solo sintetizar en TRAIN; mantener VAL 100% real para selección imparcial
    split = "train"
    target_count = 700
    cutouts = collect_cutouts(base, split)
    img_dir = base / "images" / split
    lbl_dir = base / "labels" / split
    bg_candidates = [
        p for p in sorted(img_dir.glob("*.jpg"))
        if p.stem.startswith(("coco_", "oid_", "wider_"))
    ]

    created = 0
    for idx in range(target_count):
        bg_path = random.choice(bg_candidates)
        bg_lbl_path = lbl_dir / f"{bg_path.stem}.txt"
        bg_img = cv2.imread(str(bg_path))
        if bg_img is None:
            continue

        bh, bw = bg_img.shape[:2]
        canvas = bg_img.copy()
        new_lines = (
            [ln.strip() for ln in bg_lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if bg_lbl_path.exists()
            else []
        )

        num_objs = random.randint(1, 3)
        for _ in range(num_objs):
            cls_id = random.choice([1, 1, 2])
            crop_bgr, crop_mask, rel_pts = random.choice(cutouts[cls_id])
            ch, cw = crop_bgr.shape[:2]

            desired_w = random.uniform(0.08, 0.32) * bw
            scale = desired_w / max(cw, 1)
            nw = max(24, int(cw * scale))
            nh = max(24, int(ch * scale))
            if nw >= bw - 30 or nh >= bh - 30:
                continue

            resized_bgr = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            resized_mask = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            scaled_pts = rel_pts * np.array([nw / cw, nh / ch], dtype=np.float32)

            # Deformación en perspectiva + rotación para simular ángulo de cámara CCTV
            src_quad = np.array([[0, 0], [nw, 0], [nw, nh], [0, nh]], dtype=np.float32)
            jitter = np.random.uniform(-0.14, 0.14, size=(4, 2)).astype(np.float32)
            jitter[:, 0] *= nw
            jitter[:, 1] *= nh
            dst_quad = src_quad + jitter
            dst_quad[:, 0] -= dst_quad[:, 0].min()
            dst_quad[:, 1] -= dst_quad[:, 1].min()
            out_w = int(np.ceil(dst_quad[:, 0].max()))
            out_h = int(np.ceil(dst_quad[:, 1].max()))
            if out_w < 24 or out_h < 24 or out_w >= bw - 20 or out_h >= bh - 20:
                continue

            H_mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
            warped_bgr = cv2.warpPerspective(resized_bgr, H_mat, (out_w, out_h))
            warped_mask = cv2.warpPerspective(resized_mask, H_mat, (out_w, out_h), flags=cv2.INTER_NEAREST)
            warped_pts = cv2.perspectiveTransform(scaled_pts.reshape(-1, 1, 2), H_mat).reshape(-1, 2)

            # Variación de luz y brillo especular
            alpha_light = random.uniform(0.75, 1.25)
            warped_bgr = np.clip(warped_bgr.astype(np.float32) * alpha_light, 0, 255).astype(np.uint8)

            # Buscar posición libre sin tapar pantallas o rostros existentes
            placed = False
            for _attempt in range(12):
                px = random.randint(5, max(5, bw - out_w - 5))
                py = random.randint(5, max(5, bh - out_h - 5))
                if not _boxes_overlap((px, py, px + out_w, py + out_h), new_lines, bw, bh):
                    placed = True
                    break
            if not placed:
                continue

            roi = canvas[py : py + out_h, px : px + out_w]
            alpha = cv2.GaussianBlur(warped_mask.astype(np.float32) / 255.0, (3, 3), 0)[:, :, None]
            canvas[py : py + out_h, px : px + out_w] = (
                warped_bgr.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
            ).astype(np.uint8)

            final_pts = warped_pts + np.array([px, py], dtype=np.float32)
            new_lines.append(pts_to_poly_str(cls_id, final_pts, bw, bh))

        out_stem = f"synth_{split}_{idx:04d}"
        cv2.imwrite(str(img_dir / f"{out_stem}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (lbl_dir / f"{out_stem}.txt").write_text("\n".join(new_lines), encoding="utf-8")
        created += 1

    print(f"[2/2] [TRAIN] {created} escenas con perspectiva generadas (VAL 100% real preservado).")


if __name__ == "__main__":
    dataset_root = Path("datasets/privacy_seg")
    clean_public_labels(dataset_root)
    synthesize_multiscale_samples(dataset_root)