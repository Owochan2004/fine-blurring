# scripts/fetch_openimages_subset.py
import csv
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import requests

OID_TO_THESIS = {
    "/m/02522": 0,   # Computer monitor -> S-01 (screen)
    "/m/01c648": 0,  # Laptop           -> S-01 (screen)
    "/m/0bt_c3": 1,  # Book / Document  -> S-02 (document)
}

SEG_CSV_URL = "https://storage.googleapis.com/openimages/v5/train-annotations-object-segmentation.csv"
MASK_ZIP_URL = "https://storage.googleapis.com/openimages/v5/train-masks/train-masks-0.zip"
IMG_S3_URL = "https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg"


def mask_png_to_polygon(mask_bytes: bytes, max_vertices: int = 20):
    arr = np.frombuffer(mask_bytes, dtype=np.uint8)
    mask = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 24 * 24:
        return None
    eps = 0.005 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps, True)
    if len(approx) < 4:
        return None
    if len(approx) > max_vertices:
        idx = np.linspace(0, len(approx) - 1, max_vertices, dtype=int)
        approx = approx[idx]
    coords = []
    for pt in approx.reshape(-1, 2):
        nx = min(max(float(pt[0]) / w, 0.0), 1.0)
        ny = min(max(float(pt[1]) / h, 0.0), 1.0)
        coords.append(f"{nx:.6f} {ny:.6f}")
    return " ".join(coords)


def download_and_convert_oid(out_base: str = "datasets/privacy_seg", total_images: int = 350, seed: int = 42):
    random.seed(seed)
    cache_dir = Path("raw_videos/oid_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    mask_zip_path = cache_dir / "train-masks-0.zip"

    print("[*] Filtrando anotaciones de segmentación Open Images (shard 0)...")
    anns_by_img = {}
    with requests.get(SEG_CSV_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        lines = (line.decode("utf-8") for line in r.iter_lines() if line)
        reader = csv.DictReader(lines)
        for row in reader:
            img_id = row["ImageID"]
            if not img_id.startswith("0"):
                continue
            label = row["LabelName"]
            if label not in OID_TO_THESIS:
                continue
            anns_by_img.setdefault(img_id, []).append((OID_TO_THESIS[label], row["MaskPath"]))

    valid_ids = list(anns_by_img.keys())
    selected_ids = random.sample(valid_ids, min(total_images + 40, len(valid_ids)))

    if not mask_zip_path.exists():
        print("[*] Descargando shard de máscaras train-masks-0.zip (~155 MB)...")
        with requests.get(MASK_ZIP_URL, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(mask_zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

    # Extraer polígonos válidos desde el ZIP en memoria
    usable = []
    with zipfile.ZipFile(mask_zip_path, "r") as zf:
        zip_names = set(zf.namelist())
        for img_id in selected_ids:
            poly_lines = []
            for cls_id, mask_name in anns_by_img[img_id]:
                if mask_name not in zip_names:
                    continue
                poly_str = mask_png_to_polygon(zf.read(mask_name))
                if poly_str:
                    poly_lines.append(f"{cls_id} {poly_str}")
            if poly_lines:
                usable.append((img_id, poly_lines))
            if len(usable) >= total_images:
                break

    # Partición Tabla 12: 245 train / 53 val / 52 test
    splits = (["train"] * 245) + (["val"] * 53) + (["test"] * 52)

    def save_one(item):
        (img_id, poly_lines), split = item
        img_out = Path(out_base) / "images" / split / f"oid_{img_id}.jpg"
        lbl_out = Path(out_base) / "labels" / split / f"oid_{img_id}.txt"

        if not img_out.exists():
            resp = requests.get(IMG_S3_URL.format(image_id=img_id), timeout=30)
            if resp.status_code != 200:
                return False
            img_out.write_bytes(resp.content)

        lbl_out.write_text("\n".join(poly_lines), encoding="utf-8")
        return True

    print(f"[*] Descargando {len(usable)} imágenes y guardando etiquetas YOLO-Seg...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        ok = sum(ex.map(save_one, zip(usable, splits)))

    print(f"[OK] Open Images V7 listo: {ok}/{total_images} imágenes y etiquetas generadas.")


if __name__ == "__main__":
    download_and_convert_oid()