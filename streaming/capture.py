# streaming/capture.py
import os
import cv2
import time
import threading
from typing import Optional, Tuple
import numpy as np
from streaming.buffer import VolatileRingBuffer


class RTSPCapture:
    """
    Productor RTSP de baja latencia en memoria volátil (Componente C-01 / IF-01 -> IF-02).
    Decodifica tramas H.264 en RAM y las deposita en el Frame Buffer Volátil (Redis Ring Buffer)
    con TTL=200 ms y capacidad N=5, garantizando cero persistencia en disco (RNF-04).
    """

    def __init__(
        self,
        rtsp_url: str,
        ring_buffer: Optional[VolatileRingBuffer] = None,
        reconnect_delay: float = 2.0,
    ):
        self.rtsp_url = rtsp_url
        self.ring_buffer = ring_buffer
        self.reconnect_delay = reconnect_delay

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_timestamp: float = 0.0
        self._frame_id: int = 0
        self._last_enqueue_ms: float = 0.0
        self._dropped_frames: int = 0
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
            next_id = self._frame_id + 1

            # Inserción en Cola Circular Volátil en Redis (IF-02 / Algoritmo 1)
            if self.ring_buffer is not None:
                try:
                    t_enq, dropped = self.ring_buffer.push_frame(frame, now, next_id)
                    with self._lock:
                        self._frame_id = next_id
                        self._last_enqueue_ms = t_enq
                        self._dropped_frames += dropped
                except Exception as e:
                    print(f"[!] Error escribiendo en Redis Ring Buffer: {e}")
            else:
                with self._lock:
                    self._latest_frame = frame
                    self._latest_timestamp = now
                    self._frame_id = next_id

    @property
    def telemetry(self) -> Tuple[float, int]:
        """Retorna (último T_enqueue en ms, total de frames evictados por backpressure)."""
        with self._lock:
            return self._last_enqueue_ms, self._dropped_frames

    def read_latest(self, last_processed_id: int = -1) -> Tuple[bool, Optional[np.ndarray], float, int]:
        if self.ring_buffer is not None:
            ok, frame, ts, fid = self.ring_buffer.pop_latest()
            if not ok or fid == last_processed_id:
                return False, None, 0.0, last_processed_id
            return True, frame, ts, fid

        with self._lock:
            if self._latest_frame is None or self._frame_id == last_processed_id:
                return False, None, 0.0, last_processed_id
            return True, self._latest_frame.copy(), self._latest_timestamp, self._frame_id

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
        if self.ring_buffer is not None:
            self.ring_buffer.clear()