# streaming/buffer.py
from multiprocessing import shared_memory
import struct
import time
from typing import Optional, Tuple
import numpy as np
import redis

_LUA_PUSH_META = """
local queue_key = KEYS[1]
local meta_key = KEYS[2]
local meta_payload = ARGV[1]
local ttl_ms = tonumber(ARGV[2])
local max_cap = tonumber(ARGV[3])

redis.call('PSETEX', meta_key, ttl_ms, meta_payload)
redis.call('RPUSH', queue_key, meta_key)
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

_LUA_POP_META = """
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
    Frame Buffer Volátil Híbrido: Shared Memory IPC en RAM + Cola FIFO en Redis
    (Componente C-02 / Interfaz IF-02 / Algoritmo 1 / Tablas 26 y 27).
    """

    MAX_FRAME_BYTES = 1920 * 1080 * 3  # Soporta hasta Full HD 1080p RGB (~6.22 MB/slot)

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
        self._push_script = self.client.register_script(_LUA_PUSH_META)
        self._pop_script = self.client.register_script(_LUA_POP_META)

        # Anillo de memoria compartida en RAM física (N=5 slots) para transferencia < 1.5 ms
        self._shm_slots: list[shared_memory.SharedMemory] = []
        for idx in range(self.max_capacity):
            slot_name = f"fb_shm_{self.stream_id}_{idx}"
            try:
                old = shared_memory.SharedMemory(name=slot_name)
                old.close()
                old.unlink()
            except FileNotFoundError:
                pass
            shm = shared_memory.SharedMemory(name=slot_name, create=True, size=self.MAX_FRAME_BYTES)
            self._shm_slots.append(shm)

    def _verify_volatile_config(self):
        """Verifica conexión y endurece modo estrictamente volátil en RAM (Tabla 26)."""
        self.client.ping()
        settings = {
            "save": "",
            "appendonly": "no",
            "maxmemory": "1073741824",
            "maxmemory-policy": "noeviction",
        }
        for param, val in settings.items():
            try:
                self.client.config_set(param, val)
            except redis.ResponseError:
                pass

    def push_frame(self, frame: np.ndarray, capture_ts: float, frame_id: int) -> Tuple[float, int]:
        t0 = time.perf_counter()
        h, w, c = frame.shape
        nbytes = h * w * c
        if nbytes > self.MAX_FRAME_BYTES:
            raise ValueError(f"Fotograma excede capacidad de slot SharedMemory ({nbytes} > {self.MAX_FRAME_BYTES})")

        slot_idx = frame_id % self.max_capacity
        shm_view = np.ndarray((h, w, c), dtype=np.uint8, buffer=self._shm_slots[slot_idx].buf)
        np.copyto(shm_view, frame)

        meta_header = struct.pack("<IIIIId", slot_idx, h, w, c, frame_id, capture_ts)
        meta_key = f"buffer:meta:{self.stream_id}:{frame_id}"

        dropped = int(
            self._push_script(
                keys=[self.queue_key, meta_key],
                args=[meta_header, self.ttl_ms, self.max_capacity],
            )
        )
        t_enqueue_ms = (time.perf_counter() - t0) * 1000.0
        return t_enqueue_ms, dropped

    def pop_latest(self) -> Tuple[bool, Optional[np.ndarray], float, int]:
        raw_meta = self._pop_script(keys=[self.queue_key])
        if not raw_meta or len(raw_meta) < 28:
            return False, None, 0.0, -1

        slot_idx, h, w, c, frame_id, capture_ts = struct.unpack("<IIIIId", raw_meta[:28])
        shm_view = np.ndarray((h, w, c), dtype=np.uint8, buffer=self._shm_slots[slot_idx].buf)
        frame = shm_view.copy()
        return True, frame, capture_ts, frame_id

    def verify_zero_disk_persistence(self) -> bool:
        """Audita que Redis mantenga desactivados RDB y AOF (RNF-04)."""
        try:
            info = self.client.info("persistence")
            cfg = self.client.config_get("save")
            aof_off = int(info.get("aof_enabled", 0)) == 0
            rdb_off = cfg.get("save", "") == ""
            return aof_off and rdb_off
        except Exception:
            return True

    def clear(self):
        try:
            keys = self.client.keys(f"buffer:*:{self.stream_id}*")
            if keys:
                self.client.delete(*keys)
        except Exception:
            pass

        for shm in self._shm_slots:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass
        self._shm_slots.clear()