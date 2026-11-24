# streaming/buffer.py
import time
import struct
import redis
import numpy as np
from typing import Optional, Tuple


class VolatileRingBuffer:
    """
    Frame Buffer Volátil en Redis (Componente C-02 / Algoritmo 1 / Tabla 22).
    Cola circular FIFO en memoria RAM con capacidad máxima N=5, TTL=200 ms
    y política volatile-lru para control de backpressure sin persistencia en disco (RNF-04).
    """

    def __init__(
        self,
        stream_id: str = "cam01",
        host: str = "localhost",
        port: int = 6379,
        max_capacity: int = 5,
        ttl_ms: int = 200,
    ):
        self.stream_id = stream_id
        self.queue_key = f"buffer:queue:{stream_id}"
        self.max_capacity = max_capacity
        self.ttl_ms = ttl_ms

        self.client = redis.Redis(
            host=host,
            port=port,
            db=0,
            decode_responses=False,
            protocol=2,  # Compatibilidad RESP2 con Redis 5.0.14 Windows
        )
        self._verify_volatile_config()

    def _verify_volatile_config(self):
        """Verifica conexión y fuerza modo estrictamente volátil en RAM (RNF-04)."""
        self.client.ping()
        try:
            self.client.config_set("maxmemory-policy", "volatile-lru")
            self.client.config_set("save", "")
        except redis.ResponseError:
            pass

    def push_frame(self, frame: np.ndarray, capture_ts: float, frame_id: int) -> Tuple[float, int]:
        t0 = time.perf_counter()
        h, w, c = frame.shape
        header = struct.pack("<IIIId", h, w, c, frame_id, capture_ts)
        frame_key = f"buffer:frame:{self.stream_id}:{frame_id}"

        pipe = self.client.pipeline(transaction=False)
        pipe.psetex(frame_key, self.ttl_ms, header + memoryview(frame).tobytes())
        pipe.rpush(self.queue_key, frame_key)
        pipe.pexpire(self.queue_key, self.ttl_ms * 2)
        pipe.llen(self.queue_key)
        _, _, _, q_len = pipe.execute()

        dropped = 0
        if q_len > self.max_capacity:
            excess = q_len - self.max_capacity
            evict_pipe = self.client.pipeline(transaction=False)
            for _ in range(excess):
                evict_pipe.lpop(self.queue_key)
            old_keys = [k for k in evict_pipe.execute() if k]
            if old_keys:
                self.client.delete(*old_keys)
                dropped = len(old_keys)

        t_enqueue_ms = (time.perf_counter() - t0) * 1000.0
        return t_enqueue_ms, dropped

    def pop_latest(self) -> Tuple[bool, Optional[np.ndarray], float, int]:
        """
        Extrae el fotograma más reciente de la cola volátil y purga los rezagados
        para evitar latencia acumulada (Algoritmo 1, línea 12).
        """
        latest_key = self.client.rpop(self.queue_key)
        if not latest_key:
            return False, None, 0.0, -1

        stale_keys = self.client.lrange(self.queue_key, 0, -1)
        if stale_keys:
            pipe = self.client.pipeline(transaction=False)
            pipe.delete(self.queue_key)
            pipe.delete(*stale_keys)
            pipe.execute()

        pipe = self.client.pipeline(transaction=True)
        pipe.get(latest_key)
        pipe.delete(latest_key)
        raw_blob, _ = pipe.execute()
        if not raw_blob or len(raw_blob) < 24:
            return False, None, 0.0, -1

        h, w, c, frame_id, capture_ts = struct.unpack("<IIIId", raw_blob[:24])
        frame = np.frombuffer(raw_blob[24:], dtype=np.uint8).reshape((h, w, c)).copy()
        return True, frame, capture_ts, frame_id

    def clear(self):
        """Elimina cualquier clave residual de memoria RAM al detener el servicio."""
        keys = self.client.keys(f"buffer:*:{self.stream_id}*")
        if keys:
            self.client.delete(*keys)