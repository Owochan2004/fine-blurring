# streaming/capture.py
import cv2
import time
import threading
from typing import Optional, Tuple
import numpy as np


class RTSPCapture:
    """
    Productor RTSP de baja latencia en memoria volátil (IF-01 -> IF-02).
    Mantiene un hilo lector continuo que descarta cuadros rezagados en el socket
    para evitar deriva temporal (buffer bloat) y garantizar cero persistencia en disco.
    """

    def __init__(self, rtsp_url: str, reconnect_delay: float = 2.0):
        self.rtsp_url = rtsp_url
        self.reconnect_delay = reconnect_delay

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_timestamp: float = 0.0
        self._frame_id: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self.width: int = 0
        self.height: int = 0
        self.fps: float = 30.0

    def start(self) -> bool:
        self._cap = self._open_stream()
        if self._cap is None or not self._cap.isOpened():
            return False

        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        detected_fps = self._cap.get(cv2.CAP_PROP_FPS)
        if detected_fps and 1.0 <= detected_fps <= 120.0:
            self.fps = detected_fps

        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True

    def _open_stream(self) -> cv2.VideoCapture:
        # Forzar transporte TCP en FFmpeg para evitar pérdida de paquetes P/B en H.264
        import os
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _reader_loop(self):
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                time.sleep(self.reconnect_delay)
                self._cap = self._open_stream()
                continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                print(f"[!] Pérdida temporal de trama en {self.rtsp_url}. Reintentando...")
                self._cap.release()
                time.sleep(self.reconnect_delay)
                self._cap = self._open_stream()
                continue

            now = time.perf_counter()
            with self._lock:
                self._latest_frame = frame
                self._latest_timestamp = now
                self._frame_id += 1

    def read_latest(self, last_processed_id: int = -1) -> Tuple[bool, Optional[np.ndarray], float, int]:
        """
        Retorna el fotograma más reciente disponible en RAM.
        Si no hay un frame nuevo respecto a last_processed_id, retorna (False, None, 0.0, last_processed_id).
        """
        with self._lock:
            if self._latest_frame is None or self._frame_id == last_processed_id:
                return False, None, 0.0, last_processed_id
            # Copia en memoria RAM para evitar condiciones de carrera durante el enmascarado
            return True, self._latest_frame.copy(), self._latest_timestamp, self._frame_id

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()