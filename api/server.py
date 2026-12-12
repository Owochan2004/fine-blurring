# api/server.py
import json
import threading
from typing import List, Literal, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

VALID_FILTERS = ("solid", "pixelate", "blur")


class PolicyUpdateRequest(BaseModel):
    target_classes: Optional[List[int]] = Field(default=None, description="Lista de IDs [0..3]")
    filter_type: Optional[Literal["solid", "pixelate", "blur"]] = None
    blur_sigma: Optional[float] = Field(default=None, ge=1.0, le=50.0)
    pixelate_block: Optional[int] = Field(default=None, ge=4, le=64)
    dilate_px: Optional[int] = Field(default=None, ge=1, le=35)


class SharedRuntimeState:
    """Estado compartido thread-safe entre API REST (C-06), Redis (IF-04) y Motor de Visión."""

    def __init__(self, initial_policy: dict, redis_client=None, stream_id: str = "cam01"):
        self._lock = threading.Lock()
        self.policy = initial_policy.copy()
        self.policy["target_classes"] = list(initial_policy.get("target_classes", [0, 1, 2, 3]))
        self.redis_client = redis_client
        self.stream_id = stream_id
        self.telemetry = {
            "t_e2e_ms": 0.0,
            "t_proc_ms": 0.0,
            "t_enq_ms": 0.0,
            "fps": 0.0,
            "rois_active": 0,
            "vram_mb": 0.0,
            "ram_mb": 0.0,
            "tpd_mb": 0.0,
            "contingency_active": False,
        }

    def get_policy_snapshot(self) -> dict:
        with self._lock:
            snap = self.policy.copy()
            snap["target_classes"] = list(self.policy["target_classes"])
            return snap

    def update_policy(self, updates: dict) -> dict:
        with self._lock:
            if "target_classes" in updates and updates["target_classes"] is not None:
                classes = updates["target_classes"]
                if any(c not in (0, 1, 2, 3) for c in classes):
                    raise ValueError("Las clases permitidas son 0 (screen), 1 (document), 2 (credential), 3 (face).")
                self.policy["target_classes"] = sorted(list(set(classes)))

            if "filter_type" in updates and updates["filter_type"] is not None:
                if updates["filter_type"] not in VALID_FILTERS:
                    raise ValueError(f"Filtro inválido. Opciones: {VALID_FILTERS}")
                self.policy["filter_type"] = updates["filter_type"]

            for num_key in ("blur_sigma", "pixelate_block", "dilate_px"):
                if num_key in updates and updates[num_key] is not None:
                    self.policy[num_key] = updates[num_key]

            snapshot = self.policy.copy()
            snapshot["target_classes"] = list(self.policy["target_classes"])

        self._publish_redis_hot_reload(snapshot)
        return snapshot

    def cycle_filter(self) -> str:
        with self._lock:
            curr = self.policy.get("filter_type", "solid")
            nxt = VALID_FILTERS[(VALID_FILTERS.index(curr) + 1) % len(VALID_FILTERS)] if curr in VALID_FILTERS else "solid"
            self.policy["filter_type"] = nxt
            snapshot = self.policy.copy()
            snapshot["target_classes"] = list(self.policy["target_classes"])
        self._publish_redis_hot_reload(snapshot)
        return nxt

    def toggle_class(self, cls_id: int) -> list[int]:
        with self._lock:
            tlist = self.policy["target_classes"]
            if cls_id in tlist:
                tlist.remove(cls_id)
            else:
                tlist.append(cls_id)
                tlist.sort()
            snapshot = self.policy.copy()
            snapshot["target_classes"] = list(tlist)
        self._publish_redis_hot_reload(snapshot)
        return snapshot["target_classes"]

    def _publish_redis_hot_reload(self, snapshot: dict):
        if self.redis_client is None:
            return
        try:
            payload = json.dumps(
                {
                    "stream_id": self.stream_id,
                    "target_classes": snapshot["target_classes"],
                    "filter_type": snapshot["filter_type"],
                    "blur_sigma": snapshot["blur_sigma"],
                    "pixelate_block": snapshot["pixelate_block"],
                    "dilate_px": snapshot["dilate_px"],
                }
            )
            pipe = self.redis_client.pipeline(transaction=False)
            pipe.set(f"policy:active:{self.stream_id}", payload)
            pipe.publish("policy:hot_reload", payload)
            pipe.execute()
        except Exception:
            pass

    def update_telemetry(self, metrics: dict):
        with self._lock:
            self.telemetry.update(metrics)

    def get_telemetry(self) -> dict:
        with self._lock:
            return self.telemetry.copy()


def create_app(state: SharedRuntimeState) -> FastAPI:
    app = FastAPI(
        title="Middleware de Sanitización Visual On-Premise (API Control C-06)",
        version="1.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health():
        return {"status": "online", "stream_id": state.stream_id}

    @app.get("/api/policy")
    def get_policy():
        """Consulta la política activa en memoria volátil (IF-05)."""
        return {"status": "ok", "policy": state.get_policy_snapshot()}

    @app.post("/api/policy")
    def post_policy(req: PolicyUpdateRequest):
        """Actualiza reglas de ofuscación en caliente vía Redis Pub/Sub (CU-01 / IF-04)."""
        try:
            updated = state.update_policy(req.model_dump(exclude_none=True))
            return {"status": "applied", "policy": updated}
        except ValueError as exc:
            # Flujo Alternativo A1 de CU-01: rechazo de parámetros inválidos
            raise HTTPException(status_code=422, detail=str(exc))

    @app.get("/api/telemetry")
    def get_telemetry():
        """Retorna telemetría en tiempo real de latencia, FPS, VRAM y TPD (CU-06)."""
        return {"status": "ok", "telemetry": state.get_telemetry()}

    return app