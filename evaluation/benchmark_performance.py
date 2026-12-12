# evaluation/benchmark_performance.py
import argparse
import json
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
import pandas as pd
from scipy import stats

from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask
from core.pipeline import audit_filesystem_media_bytes, get_gpu_vram_mb

try:
    import psutil
except ImportError:
    psutil = None


def measure_bitrate_kbps(video_path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=bit_rate",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            encoding="utf-8",
            timeout=2.0,
        ).strip()
        if out and out.isdigit():
            return float(out) / 1000.0
    except Exception:
        pass
    return 0.0


def ci95(arr: np.ndarray) -> tuple[float, float]:
    n = len(arr)
    if n < 2:
        m = float(np.mean(arr))
        return m, m
    mean = float(np.mean(arr))
    sem = float(stats.sem(arr))
    margin = float(stats.t.ppf(0.975, df=n - 1) * sem)
    return mean - margin, mean + margin


def run_benchmark(
    video_source: str = "",
    model_path: str = "weights/best.engine",
    runs: int = 10,
    frames_per_run: int = 1000,
    out_dir: str = "results",
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Cargar secuencia Full HD (1920x1080) en RAM para pruebas repetibles sin cuello de disco
    frames_1080p = []
    in_bitrate_kbps = 0.0
    if video_source and Path(video_source).exists():
        vpath = Path(video_source)
        in_bitrate_kbps = measure_bitrate_kbps(vpath)
        cap = cv2.VideoCapture(str(vpath))
        while len(frames_1080p) < 250:
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[1] != 1920 or fr.shape[0] != 1080:
                fr = cv2.resize(fr, (1920, 1080))
            frames_1080p.append(fr)
        cap.release()

    if not frames_1080p:
        # Generar buffer sintético 1080p desde imágenes de test si no se pasó un MP4
        test_imgs = sorted(Path("datasets/privacy_seg/images/test").glob("*.*"))[:120]
        for p in test_imgs:
            im = cv2.imread(str(p))
            if im is not None:
                frames_1080p.append(cv2.resize(im, (1920, 1080)))
    if not frames_1080p:
        frames_1080p = [np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8) for _ in range(30)]

    print(f"[*] Buffer 1080p cargado ({len(frames_1080p)} cuadros base) | {runs} corridas x {frames_per_run} cuadros = {runs * frames_per_run} cuadros/condición")

    segmenter = InstanceSegmenter(model_path=model_path)
    proc = psutil.Process() if psutil is not None else None
    fs_start = audit_filesystem_media_bytes([Path(".")])

    conditions = [
        ("B1_Raw", "raw", [0, 1, 2, 3], "polygon", "solid"),
        ("B2_GlobalBlur", "global_blur", [0, 1, 2, 3], "polygon", "blur"),
        ("B3_BBoxBlur", "policy", [0, 1, 2, 3], "bbox", "blur"),
        ("B4_FacesOnly", "policy", [3], "polygon", "solid"),
        ("P1_Solid", "policy", [0, 1, 2, 3], "polygon", "solid"),
        ("P1_Pixelate", "policy", [0, 1, 2, 3], "polygon", "pixelate"),
        ("P1_Blur", "policy", [0, 1, 2, 3], "polygon", "blur"),
    ]

    all_latencies = {}
    summary_rows = []

    for cid, mode, cls_list, geom, flt in conditions:
        print(f"\n[*] Benchmarking 1080p -> {cid} ...")
        pol = DEFAULT_POLICY.copy()
        pol["target_classes"] = cls_list
        pol["mask_geometry"] = geom
        pol["filter_type"] = flt

        # Warm-up TensorRT (20 cuadros)
        for w_i in range(20):
            fr = frames_1080p[w_i % len(frames_1080p)]
            if mode == "policy":
                b, m = segmenter.infer(fr, target_classes=cls_list, conf_thresh=pol["conf_threshold"])
                _ = apply_selective_mask(fr.copy(), b, m, pol)

        run_latencies = []
        run_fps = []
        vram_peaks = []
        ram_peaks = []
        cpu_vals = []

        if proc is not None:
            proc.cpu_percent(interval=None)

        for r in range(runs):
            segmenter._tracks.clear()
            t_run_start = time.perf_counter()
            for f_idx in range(frames_per_run):
                fr = frames_1080p[f_idx % len(frames_1080p)]
                t0 = time.perf_counter()

                if mode == "raw":
                    _ = fr
                elif mode == "global_blur":
                    _ = cv2.GaussianBlur(fr, (0, 0), sigmaX=15.0, sigmaY=15.0)
                else:
                    boxes, masks = segmenter.infer(fr, target_classes=cls_list, conf_thresh=pol["conf_threshold"])
                    _ = apply_selective_mask(fr.copy(), boxes, masks, pol)

                dt_ms = (time.perf_counter() - t0) * 1000.0
                run_latencies.append(dt_ms)

            elapsed_s = time.perf_counter() - t_run_start
            run_fps.append(frames_per_run / max(1e-6, elapsed_s))
            vram_peaks.append(get_gpu_vram_mb())
            if proc is not None:
                ram_peaks.append(proc.memory_info().rss / (1024.0 ** 2))
                cpu_vals.append(proc.cpu_percent(interval=None) / max(1, psutil.cpu_count() or 1))

        arr = np.array(run_latencies)
        all_latencies[cid] = arr
        low_ci, high_ci = ci95(arr)
        sw_stat, sw_p = stats.shapiro(arr[:5000])  # Shapiro-Wilk (muestra hasta 5000)

        summary_rows.append(
            {
                "Condicion": cid,
                "N_Cuadros": len(arr),
                "Lat_Media_ms": round(float(np.mean(arr)), 2),
                "IC95_Inf_ms": round(low_ci, 2),
                "IC95_Sup_ms": round(high_ci, 2),
                "P50_ms": round(float(np.percentile(arr, 50)), 2),
                "P95_ms": round(float(np.percentile(arr, 95)), 2),
                "P99_ms": round(float(np.percentile(arr, 99)), 2),
                "FPS_Medio": round(float(np.mean(run_fps)), 1),
                "VRAM_Pico_MB": round(float(max(vram_peaks)), 1),
                "RAM_Pico_MB": round(float(max(ram_peaks)) if ram_peaks else 0.0, 1),
                "CPU_Media_pct": round(float(np.mean(cpu_vals)) if cpu_vals else 0.0, 1),
                "Shapiro_W": round(float(sw_stat), 4),
                "Shapiro_p": round(float(sw_p), 6),
                "Normal_alpha05": bool(sw_p > 0.05),
            }
        )

    tpd_disk_mb = max(0.0, (audit_filesystem_media_bytes([Path(".")]) - fs_start) / (1024.0 ** 2))

    # Contraste estadístico no paramétrico: Friedman + Wilcoxon pareado con corrección Bonferroni (Sección 3.6.4)
    cond_keys = list(all_latencies.keys())
    friedman_stat, friedman_p = stats.friedmanchisquare(*[all_latencies[k] for k in cond_keys])

    p1_arr = all_latencies["P1_Solid"]
    num_comparisons = len(cond_keys) - 1
    wilcoxon_rows = []
    for k in cond_keys:
        if k == "P1_Solid":
            continue
        w_stat, p_raw = stats.wilcoxon(p1_arr, all_latencies[k])
        p_bonf = min(1.0, float(p_raw) * num_comparisons)
        # Tamaño de efecto r = Z / sqrt(N)
        diff = p1_arr - all_latencies[k]
        cohen_d = float(np.mean(diff) / max(1e-9, np.std(diff, ddof=1)))
        wilcoxon_rows.append(
            {
                "Comparacion": f"P1_Solid vs {k}",
                "Wilcoxon_W": float(w_stat),
                "p_valor_raw": round(float(p_raw), 6),
                "p_valor_Bonferroni": round(p_bonf, 6),
                "Significativo_alpha05": bool(p_bonf < 0.05),
                "Cohen_d": round(cohen_d, 4),
            }
        )

    df_perf = pd.DataFrame(summary_rows)
    df_wilc = pd.DataFrame(wilcoxon_rows)

    df_perf.to_csv(out_path / "performance_benchmark.csv", index=False, encoding="utf-8-sig")
    df_wilc.to_csv(out_path / "wilcoxon_contrasts.csv", index=False, encoding="utf-8-sig")

    stat_report = {
        "tpd_disk_mb": round(tpd_disk_mb, 4),
        "input_bitrate_kbps": round(in_bitrate_kbps, 1),
        "friedman_chi2": round(float(friedman_stat), 4),
        "friedman_p_value": round(float(friedman_p), 8),
        "wilcoxon_bonferroni": wilcoxon_rows,
    }
    (out_path / "statistical_tests.json").write_text(json.dumps(stat_report, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK DE RENDIMIENTO EN 1080p (N=10 000 CUADROS) ===")
    print(df_perf.to_string(index=False))
    print(f"\nFriedman chi2 = {friedman_stat:.2f}, p = {friedman_p:.6e} | TPD_Disco = {tpd_disk_mb:.3f} MB")
    print("\n=== CONTRASTES PAREADOS WILCOXON + BONFERRONI ===")
    print(df_wilc.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Estadístico de Rendimiento 1080p (Sección 3.6.4)")
    parser.add_argument("--video", default="", help="Ruta opcional a clip MP4 de laboratorio")
    parser.add_argument("--model", default="weights/best.engine")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    run_benchmark(
        video_source=args.video,
        model_path=args.model,
        runs=args.runs,
        frames_per_run=args.frames,
        out_dir=args.out_dir,
    )