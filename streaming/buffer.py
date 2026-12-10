# streaming/buffer.py
import struct
import time
from typing import Optional, Tuple
import numpy as np
import redis

_LUA_PUSH_FRAME = """
local queue_key = KEYS[1]
local frame_key = KEYS[2]
local payload = ARGV[1]
local ttl_ms = tonumber(ARGV[2])
local max_cap = tonumber(ARGV[3])

redis.call('PSETEX', frame_key, ttl_ms, payload)
redis.call('RPUSH', queue_key, frame_key)
redis.call('PEXPIRE', queue_key, ttl_ms * 2)

local q_len = redis.call('LLEN', queue_key)
local dropped = 0
if q_len > max_cap then
    local excess = q_len - max_cap
    for i = 1, excess do
        local old_key = redis.call('LPOP', queue_key)
        if old_key then
            redis.call('DEL', old_key)
            dropped = dropped + 1
        end
    end
end
return dropped
"""

_LUA_POP_LATEST = """
local queue_key = KEYS[1]
local latest_key = redis.call('RPOP', queue_key)
if not latest_key then
    return nil
end

local stale = redis.call('LRANGE', queue_key, 0, -1)
redis.call('DEL', queue_key)
if #stale > 0 then
    redis.call('DEL', unpack(stale))
end

local blob = redis.call('GET', latest_key)
redis.call('DEL', latest_key)
return blob
"""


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
            protocol=2,
        )
        self._verify_volatile_config()
        self._push_script = self.client.register_script(_LUA_PUSH_FRAME)
        self._pop_script = self.client.register_script(_LUA_POP_LATEST)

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
        payload = header + memoryview(frame).tobytes()

        dropped = int(
            self._push_script(
                keys=[self.queue_key, frame_key],
                args=[payload, self.ttl_ms, self.max_capacity],
            )
        )
        t_enqueue_ms = (time.perf_counter() - t0) * 1000.0
        return t_enqueue_ms, dropped

    def pop_latest(self) -> Tuple[bool, Optional[np.ndarray], float, int]:
        """
        Extrae atómicamente el fotograma más reciente y purga todos los rezagados
        en un único viaje TCP para minimizar latencia end-to-end (Algoritmo 1).
        """
        raw_blob = self._pop_script(keys=[self.queue_key])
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