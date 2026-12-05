# scripts/fetch_coco_subset.py
import io
import json
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

# Mapeo COCO category_id -> Taxonomía tesis (S-01: screen=0, S-02: document=1)
COCO_TO_THESIS = {
    72: 0,  # tv / monitor -> S-01 (screen)
    73: 0,  # laptop       -> S-01 (screen)
    84: 1,  # book/folder  -> S-02 (document)
}

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def download_and_convert_coco(out_base: str = "datasets/privacy_seg", total_images: int = 350, seed: int = 42):
    random.seed(seed)
    cache_dir = Path("raw_videos/coco_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    ann_file = cache_dir / "instances_train2017.json"

    if not ann_file.exists():
        print("[*] Descargando anotaciones COCO 2017 (~241 MB)...")
        resp = requests.get(ANN_URL, timeout=120)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            with zf.open("annotations/instances_train2017.json") as src, open(ann_file, "wb") as dst:
                dst.write(src.read())

    print("[*] Filtrando instancias con polígonos válidos...")
    with open(ann_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images_by_id = {img["id"]: img for img in coco["images"]}
    anns_by_img = {}

    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        cid = ann["category_id"]
        if cid not in COCO_TO_THESIS:
            continue
        seg = ann.get("segmentation", [])
        if not isinstance(seg, list) or not seg:
            continue
        # Tomar el polígono más grande si la instancia tiene múltiples partes
        poly = max(seg, key=len)
        if len(poly) < 6:
            continue
        anns_by_img.setdefault(ann["image_id"], []).append((COCO_TO_THESIS[cid], poly))

    valid_ids = list(anns_by_img.keys())
    selected_ids = random.sample(valid_ids, min(total_images, len(valid_ids)))

    # Partición Tabla 12: 245 train / 52 val / 53 test
    splits = (["train"] * 245) + (["val"] * 52) + (["test"] * 53)

    def process_one(item):
        img_id, split = item
        info = images_by_id[img_id]
        w, h = info["width"], info["height"]
        fname = info["file_name"]
        stem = Path(fname).stem

        img_out = Path(out_base) / "images" / split / f"coco_{fname}"
        lbl_out = Path(out_base) / "labels" / split / f"coco_{stem}.txt"

        if not img_out.exists():
            r = requests.get(f"http://images.cocodataset.org/train2017/{fname}", timeout=30)
            if r.status_code != 200:
                return False
            img_out.write_bytes(r.content)

        lines = []
        for cls_id, poly in anns_by_img[img_id]:
            norm_coords = []
            for i in range(0, len(poly), 2):
                nx = min(max(poly[i] / w, 0.0), 1.0)
                ny = min(max(poly[i + 1] / h, 0.0), 1.0)
                norm_coords.append(f"{nx:.6f} {ny:.6f}")
            lines.append(f"{cls_id} " + " ".join(norm_coords))

        lbl_out.write_text("\n".join(lines), encoding="utf-8")
        return True

    print(f"[*] Descargando y generando etiquetas YOLO-Seg para {len(selected_ids)} imágenes...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(process_one, zip(selected_ids, splits)))

    print(f"[OK] COCO 2017 listo: {sum(results)}/{len(selected_ids)} imágenes y etiquetas generadas.")


if __name__ == "__main__":
    download_and_convert_coco()