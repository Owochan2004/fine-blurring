# scripts/prepare_face_gallery.py
from pathlib import Path
import cv2
import numpy as np
from sklearn.datasets import fetch_lfw_people


def main(out_dir: str = "datasets/face_gallery", max_subjects: int = 30, imgs_per_subject: int = 5):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("[*] Descargando subconjunto LFW (Labeled Faces in the Wild)...")
    lfw = fetch_lfw_people(min_faces_per_person=imgs_per_subject, resize=1.0, color=True)

    saved_subjects = 0
    for person_id in range(len(lfw.target_names)):
        if saved_subjects >= max_subjects:
            break

        indices = np.where(lfw.target == person_id)[0]
        if len(indices) < imgs_per_subject:
            continue

        subj_dir = out_path / f"sujeto_{saved_subjects + 1:02d}"
        subj_dir.mkdir(parents=True, exist_ok=True)

        for k, idx in enumerate(indices[:imgs_per_subject]):
            # LFW viene en float [0, 1] RGB -> convertir a uint8 BGR para OpenCV
            img_rgb = (lfw.images[idx] * 255.0).clip(0, 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            # Bordes neutros para que el detector de rostros opere a escala estándar
            padded = cv2.copyMakeBorder(img_bgr, 120, 120, 120, 120, cv2.BORDER_CONSTANT, value=(128, 128, 128))
            fname = "ref.jpg" if k == 0 else f"probe_{k:02d}.jpg"
            cv2.imwrite(str(subj_dir / fname), padded)

        saved_subjects += 1

    print(f"[*] Listo: {saved_subjects} identidades creadas en '{out_path}' ({imgs_per_subject} fotos c/u: 1 ref + {imgs_per_subject - 1} probes).")


if __name__ == "__main__":
    main()