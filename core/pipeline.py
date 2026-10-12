# core/pipeline.py
import cv2
import time
from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask

def run_local_pipeline(source=0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir la fuente {source}")
        return

    segmenter = InstanceSegmenter(model_path="yolov8n-seg.pt")
    policy = DEFAULT_POLICY

    prev_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.perf_counter()

        # 1. Segmentación de instancias (Inferencia GPU)
        boxes, masks = segmenter.infer(
            frame, 
            target_classes=policy["target_classes"],
            conf_thresh=policy["conf_threshold"]
        )

        # 2. Enmascaramiento dinámico optimizado por ROI
        sanitized_frame = apply_selective_mask(frame, boxes, masks, policy)

        # 3. Telemetría
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000.0

        current_time = time.time()
        fps = 1.0 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time

        cv2.putText(sanitized_frame, f"Latencia: {latency_ms:.1f} ms | FPS: {fps:.1f}", 
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Middleware de Privacidad - En-Memory", sanitized_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_local_pipeline(source=0)