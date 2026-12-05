# scripts/fetch_midv500_subset.py
import json
import random
import urllib.request
import zipfile
from pathlib import Path
import cv2

MIDV_ARCHIVES = [
    ("01_alb_id", "ftp://smartengines.com/midv-500/dataset/01_alb_id.zip"),
    ("02_aut_drvlic_new", "ftp://smartengines.com/midv-500/dataset/02_aut_drvlic_new.zip"),
]


def _progress_hook(block_num: int, block_size: int, total_size: int):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded * 100.0 / total_size, 100.0)
        mb = downloaded / (1024 * 1024)
        tot_mb = total_size / (1024 * 1024)
        print(f"\r    Progreso: {pct:5.1f}% ({mb:.1f}/{tot_mb:.1f} MB)", end="", flush=True)


def download_and_convert_midv(out_base: str = "datasets/privacy_seg", total_images: int = 500, seed: int = 42):
    random.seed(seed)
    cache_dir = Path("raw_videos/midv_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    for doc_name, url in MIDV_ARCHIVES:
        zip_path = cache_dir / f"{doc_name}.zip"
        extract_dir = cache_dir / doc_name
        if not extract_dir.exists():
            if not zip_path.exists():
                print(f"[*] Descargando MIDV-500 {doc_name} vía FTP...")
                urllib.request.urlretrieve(url, str(zip_path), reporthook=_progress_hook)
                print()
            print(f"[*] Extrayendo {doc_name}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(cache_dir)

    samples = []
    for doc_name, _ in MIDV_ARCHIVES:
        doc_dir = cache_dir / doc_name
        for json_file in sorted((doc_dir / "ground_truth").rglob("*.json")):
            if json_file.parent == (doc_dir / "ground_truth"):
                continue
            rel = json_file.relative_to(doc_dir / "ground_truth")
            img_file = (doc_dir / "images" / rel).with_suffix(".tif")
            if not img_file.exists():
                continue

            data = json.loads(json_file.read_text(encoding="utf-8"))
            quad = data.get("quad")
            if not quad or len(quad) != 4:
                continue

            img = cv2.imread(str(img_file))
            if img is None:
                continue
            h, w = img.shape[:2]

            xs = [pt[0] for pt in quad]
            ys = [pt[1] for pt in quad]
            if max(xs) <= 0 or min(xs) >= w or max(ys) <= 0 or min(ys) >= h:
                continue

            coords = []
            for x, y in quad:
                nx = min(max(float(x) / w, 0.0), 1.0)
                ny = min(max(float(y) / h, 0.0), 1.0)
                coords.append(f"{nx:.6f} {ny:.6f}")

            tag = f"midv_{doc_name}_{rel.parent.name}_{img_file.stem}"
            samples.append((tag, img, "2 " + " ".join(coords)))

    selected = random.sample(samples, min(total_images, len(samples)))
    # Partición Tabla 12: 350 train / 75 val / 75 test
    splits = (["train"] * 350) + (["val"] * 75) + (["test"] * 75)

    for (tag, img, label_line), split in zip(selected, splits):
        img_out = Path(out_base) / "images" / split / f"{tag}.jpg"
        lbl_out = Path(out_base) / "labels" / split / f"{tag}.txt"
        cv2.imwrite(str(img_out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lbl_out.write_text(label_line, encoding="utf-8")

    print(f"[OK] MIDV-500 listo: {len(selected)}/{total_images} imágenes y polígonos de credenciales generados.")


if __name__ == "__main__":
    download_and_convert_midv()