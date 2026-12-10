# core/train.py
import shutil
from pathlib import Path
from ultralytics import YOLO


def train_segmentation_model():
    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    # Limpiar cachés viejas de etiquetas antes de entrenar
    for cache_file in Path("datasets/privacy_seg").rglob("*.cache"):
        cache_file.unlink(missing_ok=True)

    # Arquitectura base YOLOv8s-seg (Tabla 24)
    model = YOLO("weights/best.pt")

    results = model.train(
        data="datasets/privacy_seg/dataset.yaml",
        epochs=45,
        patience=15,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        amp=True,
        cos_lr=True,
        lr0=0.002,
        lrf=0.01,
        degrees=10.0,
        scale=0.6,
        copy_paste=0.3,
        mixup=0.1,
        project="runs_privacy",
        name="yolov8s_seg",
        exist_ok=True,
    )

    best_trained = Path(results.save_dir) / "weights" / "best.pt"
    best_target = weights_dir / "best.pt"
    shutil.copy2(best_trained, best_target)
    print(f"\n[OK] Mejor modelo guardado en: {best_target}")

    # Evaluación estándar mAP@50 sobre partición inédita 'test' (sin truncar conf)
    trained_model = YOLO(str(best_target))
    test_metrics = trained_model.val(
        data="datasets/privacy_seg/dataset.yaml",
        split="test",
        imgsz=640,
        iou=0.50,
        device=0,
    )
    print(f"[TEST] Box mAP@50: {test_metrics.box.map50:.4f} | Mask mAP@50: {test_metrics.seg.map50:.4f}")


if __name__ == "__main__":
    train_segmentation_model()