# scripts/replace_blurry_frame.py
import re
import sys
from pathlib import Path
import cv2


def replace_with_sharpest_neighbor(target_filename: str, window: int = 5):
    match = re.match(r"^lab_seq(\d{2})_f(\d{4})\.jpg$", target_filename)
    if not match:
        print("[!] Formato inválido. Usa el nombre exacto, ej: lab_seq03_f0144.jpg")
        return

    seq_num = int(match.group(1))
    center_frame = int(match.group(2))

    # Ubicar la imagen en train, val o test
    matches = list(Path("datasets/privacy_seg/images").rglob(target_filename))
    if not matches:
        print(f"[!] No se encontró '{target_filename}' en train/val/test.")
        return
    img_path = matches[0]

    video_path = Path("raw_videos") / f"lab_{seq_num:02d}.mp4"
    if not video_path.exists():
        print(f"[!] No se encontró el video fuente: {video_path}")
        return

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_f = max(0, center_frame - window)
    end_f = min(total_frames - 1, center_frame + window)

    best_score = -1.0
    best_frame = None
    best_idx = center_frame
    orig_score = 0.0

    for f_idx in range(start_f, end_f + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()

        if f_idx == center_frame:
            orig_score = score
        if score > best_score:
            best_score = score
            best_frame = frame.copy()
            best_idx = f_idx

    cap.release()

    if best_frame is None or best_idx == center_frame:
        print(f"[=] {target_filename} ya es el cuadro más nítido de su ventana (nitidez={orig_score:.1f}).")
        return

    cv2.imwrite(str(img_path), best_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(
        f"[OK] {img_path} reemplazado con el cuadro {best_idx:04d} de {video_path.name} "
        f"(nitidez: {orig_score:.1f} -> {best_score:.1f})"
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python scripts/replace_blurry_frame.py lab_seq03_f0144.jpg")
    else:
        replace_with_sharpest_neighbor(sys.argv[1])