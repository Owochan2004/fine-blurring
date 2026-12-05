# scripts/extract_lab_frames.py
import cv2
from pathlib import Path


def extract_sequences(
    raw_dir: str = "raw_videos",
    out_base: str = "datasets/privacy_seg/images",
    step: int = 12,
    max_per_video: int = 50,
):
    videos = sorted(Path(raw_dir).glob("*.mp4"))
    if len(videos) < 12:
        print(f"[!] Se encontraron {len(videos)} videos en '{raw_dir}'. Se requieren 12 secuencias de 25s.")
        return

    splits = (["train"] * 7) + (["val"] * 2) + (["test"] * 3)

    for idx, (vid_path, split) in enumerate(zip(videos[:12], splits), start=1):
        cap = cv2.VideoCapture(str(vid_path))
        frame_idx = 0
        saved = 0
        out_dir = Path(out_base) / split
        out_dir.mkdir(parents=True, exist_ok=True)

        while saved < max_per_video:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                out_name = out_dir / f"lab_seq{idx:02d}_f{frame_idx:04d}.jpg"
                cv2.imwrite(str(out_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
            frame_idx += 1

        cap.release()
        print(f"[OK] {vid_path.name} -> {split} ({saved} cuadros extraídos)")


if __name__ == "__main__":
    extract_sequences()