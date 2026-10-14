# core/pipeline.py
import cv2
import time
import torch
from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask

# Nombres legibles para mostrar en el HUD del video
CLASS_NAMES = {
    0: "Personas/Rostros",
    62: "Monitores/TV",
    63: "Laptops",
    67: "Celulares",
    73: "Documentos/Libros"
}

def draw_telemetry_hud(frame, latency_ms, fps, policy, num_Detections):
    """Dibuja un panel de telemetría e información de políticas activas sobre el video."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (430, 195), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Semáforo de cumplimiento del RNF-01 (<= 50 ms)
    color_lat = (0, 255, 0) if latency_ms <= 50.0 else (0, 0, 255)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    cv2.putText(frame, f"GPU: {device_name}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, f"Latencia In-Memory: {latency_ms:.1f} ms (SLA <=50ms)", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_lat, 2)
    cv2.putText(frame, f"Rendimiento: {fps:.1f} FPS | ROIs Activas: {num_Detections}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.putText(frame, f"Filtro Activo [Tecla F]: {policy['filter_type'].upper()}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 1)

    # Mostrar qué clases se están censurando en tiempo real
    active_names = [CLASS_NAMES.get(c, str(c)) for c in policy["target_classes"]]
    cv2.putText(frame, "Politicas de Censura Activas (Hot-Reload):", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, ", ".join(active_names) if active_names else "NINGUNA (Raw Stream)", (20, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 255, 100), 1)
    cv2.putText(frame, "[1]Persona [2]Pantallas [3]Celular [4]Docs [F]Filtro [Q]Salir", (20, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

def toggle_class(target_list, cls_ids):
    for cid in cls_ids:
        if cid in target_list:
            target_list.remove(cid)
        else:
            target_list.append(cid)

def run_local_pipeline(source=0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir la fuente {source}")
        return

    segmenter = InstanceSegmenter(model_path="yolov8n-seg.pt")
    policy = DEFAULT_POLICY.copy()
    policy["target_classes"] = list(DEFAULT_POLICY["target_classes"])

    prev_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.perf_counter()

        # 1. Inferencia de máscaras (CU-03)
        boxes, masks = segmenter.infer(
            frame, 
            target_classes=policy["target_classes"],
            conf_thresh=policy["conf_threshold"]
        )

        # 2. Enmascaramiento selectivo in-memory (CU-04)
        sanitized_frame = apply_selective_mask(frame, boxes, masks, policy)

        # 3. Cálculo de telemetría (CU-06)
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000.0

        current_time = time.time()
        fps = 1.0 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time

        # Dibujar panel de telemetría
        draw_telemetry_hud(sanitized_frame, latency_ms, fps, policy, len(boxes))

        cv2.imshow("Middleware On-Premise - Sanitizacion In-Memory", sanitized_frame)

        # Controles interactivos en caliente para la demostración
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('f'):
            policy["filter_type"] = "pixelate" if policy["filter_type"] == "blur" else "blur"
        elif key == ord('1'):
            toggle_class(policy["target_classes"], [0])        # Activar/Desactivar Personas
        elif key == ord('2'):
            toggle_class(policy["target_classes"], [62, 63])   # Activar/Desactivar Monitores y Laptops
        elif key == ord('3'):
            toggle_class(policy["target_classes"], [67])       # Activar/Desactivar Celulares
        elif key == ord('4'):
            toggle_class(policy["target_classes"], [73])       # Activar/Desactivar Documentos

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_local_pipeline(source=0)