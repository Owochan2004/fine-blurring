# core/pipeline.py
import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

import argparse
import time
import cv2
import torch
from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask
from streaming.capture import RTSPCapture
from streaming.publisher import RTSPPublisher

CLASS_NAMES = {
    0: "Personas/Rostros",
    62: "Monitores/TV",
    63: "Laptops",
    67: "Celulares",
    73: "Documentos/Libros",
}


def draw_telemetry_hud(frame, t_e2e_ms, t_proc_ms, fps, policy, num_detections):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (460, 200), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    color_lat = (0, 255, 0) if t_e2e_ms <= 50.0 else (0, 0, 255)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    cv2.putText(frame, f"GPU: {device_name}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    cv2.putText(
        frame,
        f"T_e2e: {t_e2e_ms:.1f} ms (Proc: {t_proc_ms:.1f} ms) | SLA <=50ms",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        color_lat,
        2,
    )
    cv2.putText(
        frame,
        f"Fluidez: {fps:.1f} FPS | ROIs Activas: {num_detections}",
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        1,
    )
    cv2.putText(
        frame,
        f"Filtro Activo [F]: {policy['filter_type'].upper()}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 200, 0),
        1,
    )

    active_names = [CLASS_NAMES.get(c, str(c)) for c in policy["target_classes"]]
    cv2.putText(frame, "Politicas Activas (Hot-Reload):", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(
        frame,
        ", ".join(active_names) if active_names else "NINGUNA (Raw Stream)",
        (20, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (100, 255, 100),
        1,
    )
    cv2.putText(
        frame,
        "[1]Persona [2]Pantallas [3]Celular [4]Docs [F]Filtro [Q]Salir",
        (20, 188),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (180, 180, 180),
        1,
    )


def toggle_class(target_list, cls_ids):
    for cid in cls_ids:
        if cid in target_list:
            target_list.remove(cid)
        else:
            target_list.append(cid)


def run_rtsp_middleware(
    input_rtsp: str = "rtsp://localhost:8554/raw_cam01",
    output_rtsp: str = "rtsp://localhost:8554/anon_cam01",
    model_path: str = "yolov8n-seg.pt",
    ffmpeg_bin: str = "ffmpeg",
    preview: bool = True,
):
    capture = RTSPCapture(rtsp_url=input_rtsp)
    print(f"[*] Conectando a ingesta RTSP: {input_rtsp} ...")
    if not capture.start():
        print(f"[!] Error: No se pudo abrir el stream RTSP de entrada: {input_rtsp}")
        return

    publisher = RTSPPublisher(
        output_rtsp_url=output_rtsp,
        width=capture.width,
        height=capture.height,
        fps=capture.fps,
        ffmpeg_bin=ffmpeg_bin,
    )
    if not publisher.start():
        capture.stop()
        return

    segmenter = InstanceSegmenter(model_path=model_path)
    policy = DEFAULT_POLICY.copy()
    policy["target_classes"] = list(DEFAULT_POLICY["target_classes"])

    last_id = -1
    prev_time = time.perf_counter()

    print("[*] Middleware Privacy-by-Design operativo. Presiona Ctrl+C (o 'Q' en ventana preview) para detener.")

    try:
        while True:
            ok, frame, t_capture, frame_id = capture.read_latest(last_processed_id=last_id)
            if not ok or frame is None:
                time.sleep(0.002)  # Evitar busy-waiting de CPU
                continue

            last_id = frame_id
            t_proc_start = time.perf_counter()

            # 1. Segmentación de instancias sensibles (CU-03)
            boxes, masks = segmenter.infer(
                frame,
                target_classes=policy["target_classes"],
                conf_thresh=policy["conf_threshold"],
            )

            # 2. Enmascaramiento selectivo in-memory (CU-04)
            sanitized_frame = apply_selective_mask(frame, boxes, masks, policy)
            t_proc_end = time.perf_counter()

            # 3. Métricas de latencia y fluidez (CU-06)
            now = time.perf_counter()
            fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0.0
            prev_time = now

            t_proc_ms = (t_proc_end - t_proc_start) * 1000.0
            t_e2e_ms = (now - t_capture) * 1000.0

            if preview:
                draw_telemetry_hud(sanitized_frame, t_e2e_ms, t_proc_ms, fps, policy, len(boxes))

            # 4. Re-emisión RTSP sanitizada hacia MediaMTX (CU-05 / IF-06)
            publisher.publish(sanitized_frame)
            if frame_id % 30 == 0:
                sla_status = "OK" if t_e2e_ms <= 50.0 else "EXCEDIDO"
                print(f"[Telemetría] Frame #{frame_id} | T_e2e: {t_e2e_ms:.1f} ms ({sla_status}) | Proc: {t_proc_ms:.1f} ms | FPS: {fps:.1f} | ROIs: {len(boxes)}")

            if preview:
                cv2.imshow("Middleware On-Premise - Stream Sanitizado (IF-06)", sanitized_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("f"):
                    policy["filter_type"] = "pixelate" if policy["filter_type"] == "blur" else "blur"
                elif key == ord("1"):
                    toggle_class(policy["target_classes"], [0])
                elif key == ord("2"):
                    toggle_class(policy["target_classes"], [62, 63])
                elif key == ord("3"):
                    toggle_class(policy["target_classes"], [67])
                elif key == ord("4"):
                    toggle_class(policy["target_classes"], [73])

    except KeyboardInterrupt:
        print("\n[*] Deteniendo middleware por interrupción de usuario...")
    finally:
        capture.stop()
        publisher.stop()
        if preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Middleware de Sanitización Visual RTSP")
    parser.add_argument("--in-rtsp", default="rtsp://localhost:8554/raw_cam01", help="URL RTSP de entrada")
    parser.add_argument("--out-rtsp", default="rtsp://localhost:8554/anon_cam01", help="URL RTSP de salida")
    parser.add_argument("--model", default="yolov8n-seg.pt", help="Ruta al modelo YOLOv8-seg")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Ruta al ejecutable ffmpeg")
    parser.add_argument("--no-preview", action="store_true", help="Ejecutar en modo headless sin ventana OpenCV")
    args = parser.parse_args()

    run_rtsp_middleware(
        input_rtsp=args.in_rtsp,
        output_rtsp=args.out_rtsp,
        model_path=args.model,
        ffmpeg_bin=args.ffmpeg,
        preview=not args.no_preview,
    )