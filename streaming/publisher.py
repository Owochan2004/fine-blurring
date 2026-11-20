# streaming/publisher.py
import subprocess
import shutil
import threading
import time
import torch
import numpy as np
from typing import Optional


class RTSPPublisher:
    """
    Publicador RTSP asíncrono de salida (Componente C-05 / Interfaz IF-06).
    Desacopla la codificación H.264 del bucle de inferencia mediante un hilo dedicado
    que alimenta stdin en RAM a tasa constante, evitando bloqueos y pérdida de referencia en VMS/VLC.
    """

    def __init__(
        self,
        output_rtsp_url: str,
        width: int,
        height: int,
        fps: float = 30.0,
        ffmpeg_bin: str = "ffmpeg",
        use_hw_accel: bool = True,
    ):
        self.output_rtsp_url = output_rtsp_url
        self.width = width
        self.height = height
        self.fps = int(round(fps)) if fps > 0 else 30
        self.ffmpeg_bin = ffmpeg_bin
        self.use_hw_accel = use_hw_accel and torch.cuda.is_available()

        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._latest_bytes: Optional[bytes] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        if shutil.which(self.ffmpeg_bin) is None and self.ffmpeg_bin == "ffmpeg":
            print("[!] Error: No se encontró 'ffmpeg' en el PATH ni en la ruta especificada.")
            return False

        cmd = self._build_ffmpeg_command(use_nvenc=self.use_hw_accel)
        try:
            self._process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._running = True
            self._thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._thread.start()

            encoder_used = "h264_nvenc (GPU)" if self.use_hw_accel else "libx264 (CPU)"
            print(f"[*] Publicador RTSP asíncrono iniciado [{encoder_used}] -> {self.output_rtsp_url}")
            return True
        except Exception as e:
            print(f"[!] Fallo al iniciar FFmpeg publisher: {e}")
            return False

    def _build_ffmpeg_command(self, use_nvenc: bool) -> list:
        gop = max(10, self.fps // 2)  # Keyframe cada 0.5 s para recuperación instantánea en VLC/VMS
        base_input = [
            self.ffmpeg_bin,
            "-loglevel", "error",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-i", "-",
        ]

        if use_nvenc:
            codec_args = [
                "-c:v", "h264_nvenc",
                "-preset", "p1",
                "-tune", "ull",
                "-bf", "0",
                "-rc", "cbr",
                "-b:v", "3M",
                "-maxrate", "3M",
                "-bufsize", "1M",
                "-g", str(gop),
            ]
        else:
            codec_args = [
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-tune", "zerolatency",
                "-bf", "0",
                "-b:v", "3M",
                "-g", str(gop),
            ]

        output_args = [
            "-pix_fmt", "yuv420p",
            "-f", "rtsp",
            "-rtsp_transport", "tcp",
            self.output_rtsp_url,
        ]
        return base_input + codec_args + output_args

    def publish(self, frame: np.ndarray) -> bool:
        """Actualiza el último fotograma sanitizado en RAM sin bloquear la inferencia."""
        if not self._running:
            return False
        raw = frame.tobytes()
        with self._lock:
            self._latest_bytes = raw
        return True

    def _writer_loop(self):
        interval = 1.0 / self.fps
        while self._running:
            t0 = time.perf_counter()
            if self._process is None or self._process.stdin is None:
                break

            if self._process.poll() is not None:
                if self.use_hw_accel:
                    self.use_hw_accel = False
                    cmd = self._build_ffmpeg_command(use_nvenc=False)
                    self._process = subprocess.Popen(
                        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                else:
                    break

            with self._lock:
                payload = self._latest_bytes

            if payload is not None:
                try:
                    self._process.stdin.write(payload)
                except BrokenPipeError:
                    break

            elapsed = time.perf_counter() - t0
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._process is not None:
            try:
                if self._process.stdin:
                    self._process.stdin.close()
                self._process.terminate()
                self._process.wait(timeout=2.0)
            except Exception:
                self._process.kill()
            self._process = None