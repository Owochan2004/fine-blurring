# scripts/import_cvat_zips.py
import re
import zipfile
from pathlib import Path


def import_cvat_exports(downloads_dir: str | None = None, out_base: str = "datasets/privacy_seg"):
    dl_path = Path(downloads_dir) if downloads_dir else (Path.home() / "Downloads")
    zips = sorted(dl_path.glob("job_*_annotations_*.zip"))

    if not zips:
        print(f"[!] No se encontraron archivos 'job_*_annotations_*.zip' en {dl_path}")
        return

    imported = {"train": 0, "val": 0, "test": 0}

    for zpath in zips:
        print(f"[*] Leyendo {zpath.name}...")
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.namelist():
                fname = Path(member).name
                match = re.match(r"^lab_seq(\d{2})_f\d{4}\.txt$", fname)
                if not match:
                    continue

                seq_num = int(match.group(1))
                if 1 <= seq_num <= 7:
                    split = "train"
                elif 8 <= seq_num <= 9:
                    split = "val"
                elif 10 <= seq_num <= 12:
                    split = "test"
                else:
                    continue

                dst = Path(out_base) / "labels" / split / fname
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(member))
                imported[split] += 1

    # Crear .txt vacío para cuadros propios sin entidades sensibles (fondo neutro)
    bg_frames = 0
    for split in ("train", "val", "test"):
        img_dir = Path(out_base) / "images" / split
        lbl_dir = Path(out_base) / "labels" / split
        for img_file in img_dir.glob("lab_seq*.jpg"):
            lbl_file = lbl_dir / f"{img_file.stem}.txt"
            if not lbl_file.exists():
                lbl_file.write_text("", encoding="utf-8")
                bg_frames += 1

    print(
        f"[OK] Etiquetas importadas -> train: {imported['train']} | val: {imported['val']} | test: {imported['test']}"
    )
    if bg_frames:
        print(f"[i] Cuadros propios sin objetos sensibles (fondo neutro): {bg_frames}")


if __name__ == "__main__":
    import_cvat_exports()