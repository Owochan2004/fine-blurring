# core/pipeline.py
import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import cv2
import numpy as np
import torch
from api.server import SharedRuntimeState, create_app
from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask
from streaming.buffer import VolatileRingBuffer
from streaming.capture import RTSPCapture
from streaming.publisher import RTSPPublisher

try:
    import psutil
except ImportError:
    psutil = None

CLASS_NAMES = {
    0: "Pantallas (S-01)",
    1: "Documentos (S-02)",
    2: "Credenciales (S-03)",
    3: "Rostros (S-04)",
}

MEDIA_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".ts", ".flv", ".jpg", ".jpeg", ".png", ".bmp", ".raw", ".yuv", ".rdb", ".aof"}


def audit_filesystem_media_bytes(roots: list[Path]) -> int:
    total = 0
    for root in roots:
        if not root.exists():
            continue
        try:
            for item in root.iterdir():
                if item.is_file() and item.suffix.lower() in MEDIA_EXTS:
                    total += item.stat().st_size
        except Exception:
            pass
    return total


class AsyncRTSPPublisherWorker:
    """Hilo dedicado de re-codificación y egreso RTSP (Algoritmo 1, Hilo 3)."""

    def __init__(self, publisher: RTSPPublisher):
        self.publisher = publisher
        self._cond = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray):
        with self._cond:
            self._latest_frame = frame
            self._cond.notify()

    def _loop(self):
        while self._running:
            with self._cond:
                while self._running and self._latest_frame is None:
                    self._cond.wait(timeout=0.05)
                if not self._running:
                    break
                frame = self._latest_frame
                self._latest_frame = None
            if frame is not None:
                self.publisher.publish(frame)

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.5)


def get_gpu_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            timeout=0.5,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated(0) / (1024.0 ** 2))
        return 0.0


def resolve_model_path(requested_path: str) -> str:
    req = Path(requested_path)
    if req.exists():
        return str(req)
    onnx_fallback = req.with_suffix(".onnx")
    if onnx_fallback.exists():
        print(f"[!] {req} no encontrado; usando respaldo ONNX: {onnx_fallback}")
        return str(onnx_fallback)
    return requested_path


def draw_telemetry_hud(frame, t_e2e_ms, t_proc_ms, t_enq_ms, fps, policy, num_detections, contingency):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (545, 210), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    color_lat = (0, 255, 0) if t_e2e_ms <= 50.0 else (0, 0, 255)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    cv2.putText(frame, f"GPU: {device_name}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
    cv2.putText(
        frame,
        f"T_e2e: {t_e2e_ms:.1f} ms (Proc: {t_proc_ms:.1f} | SHM+Redis: {t_enq_ms:.2f} ms)",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color_lat,
        2,
    )
    cv2.putText(
        frame,
        f"Fluidez: {fps:.1f} FPS | ROIs: {num_detections} | Contingencia: {'ON' if contingency else 'OFF'}",
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        1,
    )
    cv2.putText(
        frame,
        f"Filtro [F]: {policy['filter_type'].upper()} | Buffer: SharedRAM + Redis FIFO (N=5)",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 200, 0),
        1,
    )

    active_names = [CLASS_NAMES.get(c, str(c)) for c in policy["target_classes"]]
    cv2.putText(frame, "Politicas Activas (REST / Hot-Reload):", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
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
        "[1]Pantallas [2]Docs [3]Credencial [4]Rostros [F]Filtro (Solid/Pix/Blur) [Q]Salir",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (180, 180, 180),
        1,
    )


def start_api_server_thread(state: SharedRuntimeState, port: int):
    try:
        import uvicorn
        app = create_app(state)
        config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
        server = uvicorn.Server(config)
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        print(f"[*] API REST de Políticas y Telemetría (C-06 / IF-05) activa en http://localhost:{port}/api/policy")
    except Exception as exc:
        print(f"[!] Advertencia: No se pudo iniciar FastAPI en puerto {port} ({exc}).")


def run_rtsp_middleware(
    input_rtsp: str = "rtsp://localhost:8554/raw_cam01",
    output_rtsp: str = "rtsp://localhost:8554/anon_cam01",
    model_path: str = "weights/best.engine",
    ffmpeg_bin: str = "ffmpeg",
    redis_host: str = "localhost",
    redis_port: int = 6379,
    api_port: int = 8000,
    enable_api: bool = True,
    preview: bool = True,
    max_frames: int = 0,
    save_telemetry_json: str = "",
):
    resolved_model = resolve_model_path(model_path)
    audit_roots = [Path("."), Path(tempfile.gettempdir())]
    fs_bytes_start = audit_filesystem_media_bytes(audit_roots)

    proc = psutil.Process(os.getpid()) if psutil is not None else None
    ipc_bytes_start = proc.io_counters().write_bytes if proc is not None else 0
    if proc is not None:
        proc.cpu_percent(interval=None)

    ring_buffer = None
    try:
        ring_buffer = VolatileRingBuffer(
            stream_id="cam01",
            host=redis_host,
            port=redis_port,
            max_capacity=5,
            ttl_ms=200,
        )
        print(
            f"[*] Frame Buffer Volátil conectado (SharedMemory IPC + Redis {redis_host}:{redis_port}) | N=5, TTL=200ms"
        )
    except Exception as e:
        print(f"[!] Advertencia: Redis no disponible ({e}). Operando con buffer RAM local de respaldo.")

    shared_state = SharedRuntimeState(
        initial_policy=DEFAULT_POLICY,
        redis_client=ring_buffer.client if ring_buffer is not None else None,
        stream_id="cam01",
    )
    if enable_api:
        start_api_server_thread(shared_state, port=api_port)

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

    async_pub = AsyncRTSPPublisherWorker(publisher)
    async_pub.start()

    segmenter = InstanceSegmenter(model_path=resolved_model)

    last_id = -1
    processed_count = 0
    low_fps_streak = 0
    contingency_active = False
    prev_time = time.perf_counter()

    e2e_history, proc_history, enq_history, fps_history = [], [], [], []
    vram_samples, ram_samples, cpu_samples = [], [], []

    print(f"[*] Middleware activo con modelo '{resolved_model}' (Filtro por defecto: SOLID). Ctrl+C para detener.")

    try:
        while True:
            ok, frame, t_capture, frame_id = capture.read_latest(last_processed_id=last_id)
            if not ok or frame is None:
                time.sleep(0.001)
                continue

            last_id = frame_id
            processed_count += 1
            policy = shared_state.get_policy_snapshot()
            t_proc_start = time.perf_counter()

            boxes, masks = segmenter.infer(
                frame,
                target_classes=policy["target_classes"],
                conf_thresh=policy["conf_threshold"],
            )

            if contingency_active:
                sanitized_frame = cv2.GaussianBlur(frame, (0, 0), sigmaX=21.0)
            else:
                sanitized_frame = apply_selective_mask(frame, boxes, masks, policy)

            t_proc_end = time.perf_counter()

            out_frame = sanitized_frame.copy() if preview else sanitized_frame
            async_pub.submit(out_frame)

            now = time.perf_counter()
            fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0.0
            prev_time = now

            t_proc_ms = (t_proc_end - t_proc_start) * 1000.0
            t_e2e_ms = (now - t_capture) * 1000.0
            t_enq_ms, dropped_total = capture.telemetry

            if processed_count > 15:
                if fps < 14.0:
                    low_fps_streak += 1
                    if low_fps_streak >= 15:
                        contingency_active = True
                else:
                    low_fps_streak = 0
                    if fps >= 20.0:
                        contingency_active = False

            if processed_count > 10:
                e2e_history.append(t_e2e_ms)
                proc_history.append(t_proc_ms)
                enq_history.append(t_enq_ms)
                fps_history.append(fps)

            if processed_count % 30 == 0:
                vram_mb = get_gpu_vram_mb()
                ram_mb = (proc.memory_info().rss / (1024.0 ** 2)) if proc is not None else 0.0
                cpu_pct = (proc.cpu_percent(interval=None) / max(1, os.cpu_count() or 1)) if proc is not None else 0.0
                tpd_mb = max(0.0, (audit_filesystem_media_bytes(audit_roots) - fs_bytes_start) / (1024.0 ** 2))

                vram_samples.append(vram_mb)
                ram_samples.append(ram_mb)
                cpu_samples.append(cpu_pct)

                shared_state.update_telemetry(
                    {
                        "t_e2e_ms": round(t_e2e_ms, 2),
                        "t_proc_ms": round(t_proc_ms, 2),
                        "t_enq_ms": round(t_enq_ms, 2),
                        "fps": round(fps, 1),
                        "rois_active": len(boxes),
                        "vram_mb": round(vram_mb, 1),
                        "ram_mb": round(ram_mb, 1),
                        "tpd_mb": round(tpd_mb, 3),
                        "contingency_active": contingency_active,
                    }
                )

                sla_status = "OK" if t_e2e_ms <= 50.0 else "EXCEDIDO"
                print(
                    f"[Telemetría] Frame #{frame_id} | T_e2e: {t_e2e_ms:.1f} ms ({sla_status}) | "
                    f"Enq: {t_enq_ms:.2f} ms | Proc: {t_proc_ms:.1f} ms | FPS: {fps:.1f} | "
                    f"VRAM: {vram_mb:.0f} MB | TPD_disco: {tpd_mb:.3f} MB | ROIs: {len(boxes)}"
                )

            if preview:
                draw_telemetry_hud(
                    sanitized_frame, t_e2e_ms, t_proc_ms, t_enq_ms, fps, policy, len(boxes), contingency_active
                )
                cv2.imshow("Middleware On-Premise - Stream Sanitizado (IF-06)", sanitized_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("f"):
                    shared_state.cycle_filter()
                elif key == ord("1"):
                    shared_state.toggle_class(0)
                elif key == ord("2"):
                    shared_state.toggle_class(1)
                elif key == ord("3"):
                    shared_state.toggle_class(2)
                elif key == ord("4"):
                    shared_state.toggle_class(3)

            if max_frames > 0 and len(e2e_history) >= max_frames:
                break

    except KeyboardInterrupt:
        print("\n[*] Deteniendo middleware por interrupción de usuario...")
    finally:
        async_pub.stop()
        capture.stop()
        publisher.stop()
        if preview:
            cv2.destroyAllWindows()

        fs_bytes_end = audit_filesystem_media_bytes(audit_roots)
        tpd_disk_mb = max(0.0, (fs_bytes_end - fs_bytes_start) / (1024.0 ** 2))
        ipc_pipe_mb = (
            max(0.0, (proc.io_counters().write_bytes - ipc_bytes_start) / (1024.0 ** 2))
            if proc is not None
            else 0.0
        )
        redis_volatile_ok = ring_buffer.verify_zero_disk_persistence() if ring_buffer is not None else True

        if e2e_history:
            arr_e2e = np.array(e2e_history)
            arr_proc = np.array(proc_history)
            arr_enq = np.array(enq_history)
            arr_fps = np.array(fps_history)
            sla_pct = float(np.mean(arr_e2e <= 50.0) * 100.0)

            p50_e2e = float(np.percentile(arr_e2e, 50))
            p95_e2e = float(np.percentile(arr_e2e, 95))
            p99_e2e = float(np.percentile(arr_e2e, 99))
            vram_peak = float(max(vram_samples)) if vram_samples else get_gpu_vram_mb()
            ram_peak = float(max(ram_samples)) if ram_samples else 0.0
            cpu_mean = float(np.mean(cpu_samples)) if cpu_samples else 0.0

            print(f"\n=== RESUMEN TELEMETRÍA END-TO-END ({len(e2e_history)} cuadros) ===")
            print(f"  T_enq  (SHM+Redis): Media={arr_enq.mean():.2f} ms | P95={np.percentile(arr_enq, 95):.2f} ms")
            print(f"  T_proc (TRT+Mask) : Media={arr_proc.mean():.2f} ms | P95={np.percentile(arr_proc, 95):.2f} ms")
            print(f"  T_e2e  Total      : Media={arr_e2e.mean():.2f} ms | P50={p50_e2e:.2f} ms | P95={p95_e2e:.2f} ms | P99={p99_e2e:.2f} ms")
            print(f"  Fluidez Media     : {arr_fps.mean():.1f} FPS | Cumplimiento SLA <=50ms: {sla_pct:.1f}%")
            print(f"  Recursos Nodo     : VRAM_pico={vram_peak:.1f} MB | RAM_pico={ram_peak:.1f} MB | CPU_media={cpu_mean:.1f}%")
            print(f"  Cero Persistencia : TPD_Disco={tpd_disk_mb:.3f} MB | Redis_RDB_AOF_Off={redis_volatile_ok} | IPC_Pipe_RAM={ipc_pipe_mb:.1f} MB")

            if save_telemetry_json:
                out_json = Path(save_telemetry_json)
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(
                    json.dumps(
                        {
                            "frames": len(e2e_history),
                            "t_enq_mean_ms": round(float(arr_enq.mean()), 3),
                            "t_proc_mean_ms": round(float(arr_proc.mean()), 3),
                            "t_e2e_mean_ms": round(float(arr_e2e.mean()), 3),
                            "t_e2e_p50_ms": round(p50_e2e, 3),
                            "t_e2e_p95_ms": round(p95_e2e, 3),
                            "t_e2e_p99_ms": round(p99_e2e, 3),
                            "fps_mean": round(float(arr_fps.mean()), 2),
                            "sla_50ms_pct": round(sla_pct, 2),
                            "vram_peak_mb": round(vram_peak, 2),
                            "ram_peak_mb": round(ram_peak, 2),
                            "cpu_mean_pct": round(cpu_mean, 2),
                            "tpd_disk_mb": round(tpd_disk_mb, 4),
                            "redis_volatile_verified": redis_volatile_ok,
                            "ipc_pipe_ram_mb": round(ipc_pipe_mb, 2),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )


if __name__ == "__main__":
    default_ffmpeg = r".\bin\ffmpeg.exe" if Path(r"bin\ffmpeg.exe").exists() else "ffmpeg"
    parser = argparse.ArgumentParser(description="Middleware de Sanitización Visual RTSP")
    parser.add_argument("--in-rtsp", default="rtsp://localhost:8554/raw_cam01", help="URL RTSP de entrada")
    parser.add_argument("--out-rtsp", default="rtsp://localhost:8554/anon_cam01", help="URL RTSP de salida")
    parser.add_argument("--model", default="weights/best.engine", help="Ruta al motor TensorRT/ONNX/PT")
    parser.add_argument("--ffmpeg", default=default_ffmpeg, help="Ruta al ejecutable ffmpeg")
    parser.add_argument("--redis-host", default="localhost", help="Host de Redis")
    parser.add_argument("--redis-port", type=int, default=6379, help="Puerto de Redis")
    parser.add_argument("--api-port", type=int, default=8000, help="Puerto HTTP de FastAPI (C-06)")
    parser.add_argument("--no-api", action="store_true", help="Desactivar servidor FastAPI")
    parser.add_argument("--no-preview", action="store_true", help="Ejecutar en modo headless sin ventana OpenCV")
    parser.add_argument("--max-frames", type=int, default=0, help="Detener tras N cuadros válidos (0 = infinito)")
    parser.add_argument("--save-telemetry-json", default="", help="Ruta JSON para guardar telemetría")
    args = parser.parse_args()

    run_rtsp_middleware(
        input_rtsp=args.in_rtsp,
        output_rtsp=args.out_rtsp,
        model_path=args.model,
        ffmpeg_bin=args.ffmpeg,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        api_port=args.api_port,
        enable_api=not args.no_api,
        preview=not args.no_preview,
        max_frames=args.max_frames,
        save_telemetry_json=args.save_telemetry_json,
    )