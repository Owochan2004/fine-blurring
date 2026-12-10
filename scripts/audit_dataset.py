# scripts/audit_dataset.py
from pathlib import Path
import cv2

EXPECTED_COUNTS = {"train": 1610, "val": 370, "test": 420}
VALID_CLASSES = {0, 1, 2, 3}


def check_polygon_file(txt_path: Path) -> list[str]:
    errors = []
    content = txt_path.read_text(encoding="utf-8").strip()
    if not content:
        if txt_path.stem.startswith("lab_"):
            return []  # Cuadro de fondo válido sin entidades sensibles en escena
        return ["Archivo de etiquetas vacío"]

    for line_no, line in enumerate(content.splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) < 7:
            errors.append(f"Línea {line_no}: menos de 3 vértices ({len(parts)} tokens)")
            continue
        try:
            cls_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            errors.append(f"Línea {line_no}: valores no numéricos")
            continue

        if cls_id not in VALID_CLASSES:
            errors.append(f"Línea {line_no}: clase inválida {cls_id}")
        if len(coords) % 2 != 0:
            errors.append(f"Línea {line_no}: número impar de coordenadas")
        if any(c < 0.0 or c > 1.0 for c in coords):
            errors.append(f"Línea {line_no}: coordenadas fuera de [0, 1]")
    return errors


def audit_dataset(base_dir: str = "datasets/privacy_seg"):
    base = Path(base_dir)
    total_imgs = 0
    total_labeled = 0
    blurry_lab = []

    print("=== AUDITORÍA DEL DATASET HÍBRIDO (TABLA 12) ===")
    for split, expected in EXPECTED_COUNTS.items():
        img_dir = base / "images" / split
        lbl_dir = base / "labels" / split
        imgs = sorted(img_dir.glob("*.jpg"))
        total_imgs += len(imgs)

        missing_lbl = []
        bad_lbl = 0

        for img_path in imgs:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                missing_lbl.append(img_path.name)
            else:
                errs = check_polygon_file(lbl_path)
                if errs:
                    bad_lbl += 1
                    print(f"  [!] {lbl_path.name}: {errs[0]}")
                else:
                    total_labeled += 1

            # Evaluar nitidez en capturas propias (varianza del Laplaciano)
            if img_path.stem.startswith("lab_"):
                gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if gray is not None:
                    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
                    blurry_lab.append((sharpness, split, img_path.name))

        status = "OK" if len(imgs) == expected else f"DIFIERE (esperado {expected})"
        print(f"[{split.upper()}] Imágenes: {len(imgs)} ({status}) | Etiquetadas: {len(imgs) - len(missing_lbl)} | Pendientes: {len(missing_lbl)} | Inválidas: {bad_lbl}")

    print(f"\nTotal consolidado: {total_imgs}/2400 imágenes | {total_labeled}/2400 con polígonos válidos")

    if blurry_lab:
        blurry_lab.sort(key=lambda x: x[0])
        print("\nTop 10 capturas propias con menor nitidez (revisar si alguna tiene motion blur severo):")
        for score, split, name in blurry_lab[:10]:
            print(f"  - [{split}] {name} -> nitidez={score:.1f}")


if __name__ == "__main__":
    audit_dataset()