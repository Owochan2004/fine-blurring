# evaluation/generate_thesis_tables.py
from pathlib import Path
import pandas as pd


def main(results_dir: str = "results"):
    rdir = Path(results_dir)
    out_md = rdir / "TABLAS_CAPITULO_IV.md"
    sections = ["# Resultados Experimentales Consolidados (Capítulo IV)\n"]

    files = [
        ("Tabla A: Comparativa de Privacidad y Utilidad Analítica (B1–B4 vs. Propuesta P1)", "privacy_utility_summary.csv"),
        ("Tabla B: Estratificación de Cobertura (TOE) por Escala Espacial COCO", "per_class_scale_metrics.csv"),
        ("Tabla C: Auditoría de Riesgo de Reidentificación Facial ArcFace (RIR)", "biometric_rir_results.csv"),
        ("Tabla D: Rendimiento Computacional en Full HD 1080p (N = 10 000 cuadros)", "performance_benchmark.csv"),
        ("Tabla E: Contrastes Estadísticos Pareados Wilcoxon + Bonferroni", "wilcoxon_contrasts.csv"),
    ]

    for title, fname in files:
        fpath = rdir / fname
        if fpath.exists():
            df = pd.read_csv(fpath)
            sections.append(f"## {title}\n\n{df.to_markdown(index=False)}\n")

    out_md.write_text("\n".join(sections), encoding="utf-8")
    print(f"[*] Tablas consolidadas exportadas en: {out_md}")


if __name__ == "__main__":
    main()