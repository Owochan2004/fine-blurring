# scripts/fetch_widerface_subset.py
import math
import random
import zipfile
from pathlib import Path
import cv2
import numpy as np
import requests

SPLIT_ZIP_URL = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip"
TRAIN_ZIP_URL = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_train.zip"

INDOOR_KEYWORDS = (
    "Meeting",
    "Interview",
    "Stock_Market",
    "Waiter",
    "Shoppers",
    "Press_Conference",
    "Doctor",
)


def bbox_to_face_polygon(x1: float, y1: float, bw: float, bh: float, img_w: int, img_h: int, n_pts: int = 16) -> str:
    """Genera un polígono elíptico inicial de 16 vértices para refinar en CVAT."""
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    rx = bw * 0.48
    ry = bh * 0.50
    coords = []
    for k in range(n_pts):
        theta = 2.0 * math.pi * k / n_pts
        px = min(max((cx + rx * math.cos(theta)) / img_w, 0.0), 1.0)
        py = min(max((cy + ry * math.sin(theta)) / img_h, 0.0), 1.0)
        coords.append(f"{px:.6f} {py:.6f}")
    return "3 " + " ".join(coords)


def parse_wider_gt(gt_txt: Path):
    lines = gt_txt.read_text(encoding="utf-8").splitlines()
    idx = 0
    records = {}
    while idx < len(lines):
        rel_path = lines[idx].strip()
        idx += 1
        if not rel_path or idx >= len(lines):
            break
        num_boxes = int(lines[idx].strip())
        idx += 1
        boxes = []
        step = max(num_boxes, 1)
        for b in range(num_boxes):
            parts = list(map(int, lines[idx + b].strip().split()))
            x1, y1, bw, bh = parts[0], parts[1], parts[2], parts[3]
            invalid = parts[7] if len(parts) > 7 else 0
            # Criterio Sección 3.3.3: entidad >= 24x24 px y válida
            if invalid == 0 and bw >= 24 and bh >= 24:
                boxes.append((x1, y1, bw, bh))
        idx += step
        if boxes and any(kw in rel_path for kw in INDOOR_KEYWORDS):
            records[rel_path] = boxes
    return records


def download_and_convert_wider(out_base: str = "datasets/privacy_seg", total_images: int = 600, seed: int = 42):
    random.seed(seed)
    cache_dir = Path("raw_videos/wider_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    split_zip = cache_dir / "wider_face_split.zip"
    train_zip = cache_dir / "WIDER_train.zip"

    if not split_zip.exists():
        print("[*] Descargando anotaciones wider_face_split.zip (~3.5 MB)...")
        r = requests.get(SPLIT_ZIP_URL, timeout=60)
        r.raise_for_status()
        split_zip.write_bytes(r.content)

    with zipfile.ZipFile(split_zip, "r") as zf:
        zf.extractall(cache_dir)

    gt_file = cache_dir / "wider_face_split" / "wider_face_train_bbx_gt.txt"
    indoor_records = parse_wider_gt(gt_file)
    selected_keys = random.sample(list(indoor_records.keys()), min(total_images, len(indoor_records)))

    if not train_zip.exists():
        print("[*] Descargando WIDER_train.zip (~1.4 GB) desde espejo HuggingFace...")
        with requests.get(TRAIN_ZIP_URL, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(train_zip, "wb") as f:
                for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)

    # Partición Tabla 12: 420 train / 90 val / 90 test
    splits = (["train"] * 420) + (["val"] * 90) + (["test"] * 90)

    saved = 0
    with zipfile.ZipFile(train_zip, "r") as zf:
        for rel_path, split in zip(selected_keys, splits):
            zip_entry = f"WIDER_train/images/{rel_path}"
            if zip_entry not in zf.namelist():
                continue
            raw_bytes = zf.read(zip_entry)
            img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]

            stem = Path(rel_path).stem
            img_out = Path(out_base) / "images" / split / f"wider_{stem}.jpg"
            lbl_out = Path(out_base) / "labels" / split / f"wider_{stem}.txt"

            img_out.write_bytes(raw_bytes)
            poly_lines = [bbox_to_face_polygon(x1, y1, bw, bh, w, h) for (x1, y1, bw, bh) in indoor_records[rel_path]]
            lbl_out.write_text("\n".join(poly_lines), encoding="utf-8")
            saved += 1

    print(f"[OK] WIDER FACE listo: {saved}/{total_images} imágenes y pre-polígonos faciales generados.")


if __name__ == "__main__":
    download_and_convert_wider()