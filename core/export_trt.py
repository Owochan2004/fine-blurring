# core/export_trt.py
import json
import time
from pathlib import Path
import numpy as np
import tensorrt as trt
import torch
from ultralytics import YOLO


def maybe_convert_onnx_fp16(onnx_path: Path) -> tuple[Path, str]:
    """Convierte el grafo ONNX a FP16 (mantiene E/S en FP32) si onnxconverter_common está disponible."""
    try:
        import onnx
        from onnxconverter_common import float16

        fp16_path = onnx_path.with_name(f"{onnx_path.stem}_fp16.onnx")
        model = onnx.load(str(onnx_path))
        model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(model_fp16, str(fp16_path))
        return fp16_path, "FP16 (ONNX Strongly-Typed)"
    except Exception:
        return onnx_path, "FP32/Auto (TensorRT 11 Strongly-Typed)"


def build_engine_from_onnx(onnx_path: Path, engine_path: Path, metadata: dict, workspace_gb: int = 4) -> str:
    target_onnx, precision_label = maybe_convert_onnx_fp16(onnx_path)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(target_onnx)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("Error al parsear ONNX en TensorRT:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))

    # Compatibilidad con TensorRT 10.x; en TensorRT 11+ se usa el tipado del grafo ONNX
    if hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
        precision_label = "FP16 (BuilderFlag)"

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT no pudo serializar el motor.")

    # Empaquetar cabecera JSON compatible con Ultralytics YOLO(..., task="segment")
    meta_bytes = json.dumps(metadata).encode("utf-8")
    with open(engine_path, "wb") as f:
        f.write(len(meta_bytes).to_bytes(4, byteorder="little"))
        f.write(meta_bytes)
        f.write(serialized_engine)

    return precision_label


def export_and_benchmark_tensorrt(
    pt_path: str = "weights/best.pt",
    imgsz: int = 640,
    warmup_iters: int = 100,
    bench_iters: int = 300,
):
    pt_file = Path(pt_path)
    if not pt_file.exists():
        raise FileNotFoundError(f"No se encontró {pt_file}. Ejecuta primero python -m core.train")

    onnx_file = pt_file.with_suffix(".onnx")
    engine_file = pt_file.with_suffix(".engine")

    print(f"[*] GPU detectada: {torch.cuda.get_device_name(0)} | TensorRT {trt.__version__}")
    model_pt = YOLO(str(pt_file))

    # Fase 1 -> 2: Exportar ONNX estático (1x3x640x640) si no existe
    if not onnx_file.exists():
        print("[1/3] Exportando grafo normalizado ONNX (1x3x640x640)...")
        model_pt.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True, opset=17)
    else:
        print(f"[1/3] Reutilizando grafo ONNX existente: {onnx_file}")

    # Fase 2 -> 3: Compilar motor binario TensorRT (.engine)
    print("[2/3] Compilando motor NVIDIA TensorRT nativo (puede tardar 1-3 min)...")
    metadata = {
        "stride": 32,
        "task": "segment",
        "batch": 1,
        "imgsz": [imgsz, imgsz],
        "names": {str(k): v for k, v in model_pt.names.items()},
    }
    precision_used = build_engine_from_onnx(onnx_file, engine_file, metadata, workspace_gb=4)
    print(f"[OK] TensorRT Engine generado ({precision_used}): {engine_file} ({engine_file.stat().st_size / (1024 * 1024):.1f} MB)")

    # Fase 3 -> 4: Benchmarking de latencia T_inf y VRAM (Tabla 24)
    print(f"[3/3] Ejecutando benchmark TensorRT ({warmup_iters} warmup + {bench_iters} cuadros)...")
    trt_model = YOLO(str(engine_file), task="segment")
    dummy_frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

    for _ in range(warmup_iters):
        trt_model.predict(dummy_frame, imgsz=imgsz, conf=0.45, iou=0.50, device=0, verbose=False)

    torch.cuda.synchronize()
    latencies_ms = []
    for _ in range(bench_iters):
        t0 = time.perf_counter()
        trt_model.predict(dummy_frame, imgsz=imgsz, conf=0.45, iou=0.50, device=0, verbose=False)
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    free_b, total_b = torch.cuda.mem_get_info(0)
    used_vram_mb = (total_b - free_b) / (1024 * 1024)

    print("\n=== BENCHMARK MOTOR YOLOv8s-seg + TENSORRT (TABLA 24) ===")
    print(f"  Precisión      : {precision_used}")
    print(f"  T_inf Promedio : {arr.mean():.2f} ms")
    print(f"  T_inf P50      : {np.percentile(arr, 50):.2f} ms")
    print(f"  T_inf P95      : {np.percentile(arr, 95):.2f} ms")
    print(f"  T_inf P99      : {np.percentile(arr, 99):.2f} ms")
    print(f"  FPS Teórico    : {1000.0 / arr.mean():.1f} FPS")
    print(f"  VRAM GPU Total : {used_vram_mb:.1f} MB")


if __name__ == "__main__":
    export_and_benchmark_tensorrt()