# core/pipeline.py
import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask
from streaming.buffer import VolatileRingBuffer
from streaming.capture import RTSPCapture
from streaming.publisher import RTSPPublisher

CLASS_NAMES = {
    0: "Pantallas (S-01)",
    1: "Documentos (S-02)",
    2: "Credenciales (S-03)",
    3: "Rostros (S-04)",
}


def resolve_model_path(requested_path: str) -> str:
    req = Path(requested_path)
    if req.exists():
        return str(req)
    onnx_fallback = req.with_suffix(".onnx")
    if onnx_fallback.exists():
        print(f"[!] {req} no encontrado; usando respaldo ONNX: {onnx_fallback}")
        return str(onnx_fallback)
    return requested_path


def draw_telemetry_hud(frame, t_e2e_ms, t_proc_ms, t_enq_ms, fps, policy, num_detections):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (520, 205), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    color_lat = (0, 255, 0) if t_e2e_ms <= 50.0 else (0, 0, 255)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    cv2.putText(frame, f"GPU: {device_name}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    cv2.putText(
        frame,
        f"T_e2e: {t_e2e_ms:.1f} ms (Proc: {t_proc_ms:.1f} | Enq: {t_enq_ms:.2f} ms)",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        color_lat,
        2,
    )
    cv2.putText(
        frame,
        f"Fluidez: {fps:.1f} FPS | ROIs Activas: {num_detections} | SLA <=50ms",
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 255, 255),
        1,
    )
    cv2.putText(
        frame,
        f"Filtro Activo [F]: {policy['filter_type'].upper()} | Buffer: Redis Ring (N=5)",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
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
        0.44,
        (100, 255, 100),
        1,
    )
    cv2.putText(
        frame,
        "[1]Pantallas [2]Docs [3]Credencial [4]Rostros [F]Filtro [Q]Salir",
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
    model_path: str = "weights/best.engine",
    ffmpeg_bin: str = "ffmpeg",
    redis_host: str = "localhost",
    redis_port: int = 6379,
    preview: bool = True,
):
    resolved_model = resolve_model_path(model_path)

    ring_buffer = None
    try:
        ring_buffer = VolatileRingBuffer(
            stream_id="cam01",
            host=redis_host,
            port=redis_port,
            max_capacity=5,
            ttl_ms=200,
        )
        print(f"[*] Frame Buffer Volátil conectado en Redis ({redis_host}:{redis_port}) | N=5, TTL=200ms, volatile-lru")
    except Exception as e:
        print(f"[!] Advertencia: Redis no disponible ({e}). Operando con buffer RAM local de respaldo.")

    capture = RTSPCapture(rtsp_url=input_rtsp, ring_buffer=ring_buffer)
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

    segmenter = InstanceSegmenter(model_path=resolved_model)
    policy = DEFAULT_POLICY.copy()
    policy["target_classes"] = [0, 1, 2, 3]

    last_id = -1
    prev_time = time.perf_counter()
    e2e_history, proc_history, enq_history, fps_history = [], [], [], []

    print(f"[*] Middleware activo con modelo '{resolved_model}'. Presiona Ctrl+C (o 'Q' en preview) para detener.")

    try:
        while True:
            ok, frame, t_capture, frame_id = capture.read_latest(last_processed_id=last_id)
            if not ok or frame is None:
                time.sleep(0.001)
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
            t_enq_ms, dropped_total = capture.telemetry

            if frame_id > 5:  # Descartar primeros 5 cuadros de warm-up
                e2e_history.append(t_e2e_ms)
                proc_history.append(t_proc_ms)
                enq_history.append(t_enq_ms)
                fps_history.append(fps)

            if preview:
                draw_telemetry_hud(sanitized_frame, t_e2e_ms, t_proc_ms, t_enq_ms, fps, policy, len(boxes))

            # 4. Re-emisión RTSP sanitizada hacia MediaMTX (CU-05 / IF-06)
            publisher.publish(sanitized_frame)
            if frame_id % 30 == 0:
                sla_status = "OK" if t_e2e_ms <= 50.0 else "EXCEDIDO"
                print(
                    f"[Telemetría] Frame #{frame_id} | T_e2e: {t_e2e_ms:.1f} ms ({sla_status}) | "
                    f"Enq: {t_enq_ms:.2f} ms | Proc: {t_proc_ms:.1f} ms | FPS: {fps:.1f} | "
                    f"ROIs: {len(boxes)} | Evictados: {dropped_total}"
                )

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
                    toggle_class(policy["target_classes"], [1])
                elif key == ord("3"):
                    toggle_class(policy["target_classes"], [2])
                elif key == ord("4"):
                    toggle_class(policy["target_classes"], [3])

    except KeyboardInterrupt:
        print("\n[*] Deteniendo middleware por interrupción de usuario...")
    finally:
        capture.stop()
        publisher.stop()
        if preview:
            cv2.destroyAllWindows()

        if e2e_history:
            arr_e2e = np.array(e2e_history)
            arr_proc = np.array(proc_history)
            arr_enq = np.array(enq_history)
            arr_fps = np.array(fps_history)
            sla_pct = float(np.mean(arr_e2e <= 50.0) * 100.0)
            print(f"\n=== RESUMEN TELEMETRÍA END-TO-END ({len(e2e_history)} cuadros) ===")
            print(f"  T_enq  (Redis)   : {arr_enq.mean():.2f} ms (P95: {np.percentile(arr_enq, 95):.2f} ms)")
            print(f"  T_proc (TRT+Mask): {arr_proc.mean():.2f} ms (P95: {np.percentile(arr_proc, 95):.2f} ms)")
            print(f"  T_e2e  Total     : {arr_e2e.mean():.2f} ms (P95: {np.percentile(arr_e2e, 95):.2f} ms)")
            print(f"  Fluidez Media    : {arr_fps.mean():.1f} FPS | Cumplimiento SLA <=50ms: {sla_pct:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Middleware de Sanitización Visual RTSP")
    parser.add_argument("--in-rtsp", default="rtsp://localhost:8554/raw_cam01", help="URL RTSP de entrada")
    parser.add_argument("--out-rtsp", default="rtsp://localhost:8554/anon_cam01", help="URL RTSP de salida")
    parser.add_argument("--model", default="weights/best.engine", help="Ruta al motor TensorRT/ONNX/PT")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Ruta al ejecutable ffmpeg")
    parser.add_argument("--redis-host", default="localhost", help="Host de Redis")
    parser.add_argument("--redis-port", type=int, default=6379, help="Puerto de Redis")
    parser.add_argument("--no-preview", action="store_true", help="Ejecutar en modo headless sin ventana OpenCV")
    args = parser.parse_args()

    run_rtsp_middleware(
        input_rtsp=args.in_rtsp,
        output_rtsp=args.out_rtsp,
        model_path=args.model,
        ffmpeg_bin=args.ffmpeg,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        preview=not args.no_preview,
    )