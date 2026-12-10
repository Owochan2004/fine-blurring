# scripts/record_lab_clip.py
import sys
import time
from pathlib import Path
import cv2


def record_clip(clip_num: int, duration_sec: int = 25, fps: int = 25, cam_index: int = 0):
    out_dir = Path("raw_videos")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"lab_{clip_num:02d}.mp4"

    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    # Desbloquear 25-30 FPS reales en HD forzando MJPG antes de la resolución
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, fps)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = duration_sec * fps
    frame_interval = 1.0 / fps

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    print(f"[*] Grabando {out_path} ({w}x{h} @ {fps} FPS, {duration_sec}s a velocidad 1.0x)...")
    saved = 0
    start_time = time.perf_counter()

    while saved < total_frames:
        ret, frame = cap.read()
        if not ret:
            continue

        now = time.perf_counter()
        expected_frames = int((now - start_time) / frame_interval) + 1

        # Sincronizar con el reloj real para mantener velocidad 1.0x exacta
        while saved < expected_frames and saved < total_frames:
            writer.write(frame)
            saved += 1

        preview = frame.copy()
        rem = max(0.0, duration_sec - (now - start_time))
        cv2.putText(
            preview,
            f"REC {out_path.name} | Restante: {rem:.1f}s ({saved}/{total_frames})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
        cv2.imshow("Grabador de Laboratorio 1.0x (Q para abortar)", preview)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"[OK] Guardado: {out_path} ({saved} cuadros en {time.perf_counter() - start_time:.1f}s reales)")


if __name__ == "__main__":
    num = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    record_clip(num)