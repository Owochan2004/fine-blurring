# evaluation/eval_biometric_rir.py
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

from config.policies import DEFAULT_POLICY
from core.detector import InstanceSegmenter
from core.masker import apply_selective_mask


class ArcFaceAuditor:
    """Extractor biométrico profundo ArcFace (ResNet-100 / InsightFace) para auditoría RIR."""

    def __init__(self, model_pack: str = "antelopev2"):
        from insightface.app import FaceAnalysis

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
        try:
            self.app = FaceAnalysis(name=model_pack, providers=providers)
            self.app.prepare(ctx_id=0 if torch.cuda.is_available() else -1, det_size=(640, 640))
            self.pack_used = model_pack
        except Exception:
            self.app = FaceAnalysis(name="buffalo_l", providers=providers)
            self.app.prepare(ctx_id=0 if torch.cuda.is_available() else -1, det_size=(640, 640))
            self.pack_used = "buffalo_l"

    def get_embedding(self, img_bgr: np.ndarray) -> np.ndarray | None:
        faces = self.app.get(img_bgr)
        if not faces:
            return None
        # Seleccionar rostro principal de mayor área
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        emb = faces[0].normed_embedding
        if emb is None:
            return None
        return emb / max(1e-9, float(np.linalg.norm(emb)))


def build_gallery_and_probes(gallery_dir: Path, auditor: ArcFaceAuditor):
    """
    Estructura esperada en gallery_dir:
      datasets/face_gallery/
        sujeto_01/ ref_01.jpg, probe_01.jpg, probe_02.jpg ...
        sujeto_02/ ref_01.jpg, probe_01.jpg ...
    """
    gallery_embs = []
    gallery_ids = []
    probe_items = []

    if not gallery_dir.exists():
        return gallery_embs, gallery_ids, probe_items

    subject_dirs = sorted([d for d in gallery_dir.iterdir() if d.is_dir()])
    for subj_idx, sdir in enumerate(subject_dirs):
        imgs = sorted([p for p in sdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if len(imgs) < 2:
            continue

        # Primera imagen limpia como registro en Galería G
        ref_img = cv2.imread(str(imgs[0]))
        ref_emb = auditor.get_embedding(ref_img) if ref_img is not None else None
        if ref_emb is None:
            continue

        gallery_embs.append(ref_emb)
        gallery_ids.append(subj_idx)

        # Resto de imágenes como sondas P
        for p_img_path in imgs[1:]:
            p_img = cv2.imread(str(p_img_path))
            if p_img is not None:
                probe_items.append((subj_idx, p_img))

    return gallery_embs, gallery_ids, probe_items


def run_biometric_audit(
    gallery_dir: str = "datasets/face_gallery",
    model_path: str = "weights/best.engine",
    out_dir: str = "results",
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    g_path = Path(gallery_dir)

    auditor = ArcFaceAuditor(model_pack="antelopev2")
    gallery_embs, gallery_ids, probe_items = build_gallery_and_probes(g_path, auditor)

    if len(gallery_embs) < 2 or len(probe_items) == 0:
        print(
            f"[!] Crea al menos 2 carpetas de identidad con >=2 fotos cada una en '{gallery_dir}' "
            f"(ej. datasets/face_gallery/sujeto_01/ref.jpg y probe1.jpg) para ejecutar el ataque 1:N."
        )
        return

    n_id = len(gallery_embs)
    random_guess_pct = 100.0 / float(n_id)
    G_mat = np.vstack(gallery_embs)  # (N_id, 512)

    # Calibrar umbral tau sobre pares impostores (FAR = 10^-4 -> percentil 99.99 de impostores)
    impostor_scores = []
    for i in range(n_id):
        for j in range(i + 1, n_id):
            impostor_scores.append(float(np.dot(G_mat[i], G_mat[j])))
    tau = float(np.percentile(impostor_scores, 99.99)) if impostor_scores else 0.45
    tau = max(tau, 0.35)

    segmenter = InstanceSegmenter(model_path=model_path)

    modes = [
        ("B1_Raw", "raw", "solid"),
        ("B2_GlobalBlur", "global_blur", "blur"),
        ("B3_BBoxBlur", "bbox", "blur"),
        ("P1_Solid", "polygon", "solid"),
        ("P1_Pixelate", "polygon", "pixelate"),
        ("P1_Blur", "polygon", "blur"),
    ]

    rows = []
    for label, geom_mode, flt in modes:
        tar_hits = 0
        rank1_hits = 0
        detected_after_mask = 0
        cos_sims = []

        for true_id, raw_img in probe_items:
            segmenter._tracks.clear()
            if geom_mode == "raw":
                sanitized = raw_img.copy()
            elif geom_mode == "global_blur":
                sanitized = cv2.GaussianBlur(raw_img, (0, 0), sigmaX=15.0, sigmaY=15.0)
            else:
                pol = DEFAULT_POLICY.copy()
                pol["target_classes"] = [3]
                pol["mask_geometry"] = geom_mode
                pol["filter_type"] = flt
                boxes, masks = segmenter.infer(raw_img, target_classes=[3], conf_thresh=pol["conf_threshold"])
                sanitized = apply_selective_mask(raw_img.copy(), boxes, masks, pol)

            p_emb = auditor.get_embedding(sanitized)
            if p_emb is None:
                # Rostro completamente indetectable por ArcFace tras sanitización
                cos_sims.append(0.0)
                continue

            detected_after_mask += 1
            sims = G_mat @ p_emb
            best_k = int(np.argmax(sims))
            best_sim = float(sims[best_k])
            cos_sims.append(best_sim)

            if gallery_ids[best_k] == true_id:
                rank1_hits += 1
                if best_sim >= tau:
                    tar_hits += 1

        m_total = len(probe_items)
        tar_pct = (tar_hits / float(m_total)) * 100.0
        rank1_pct = (rank1_hits / float(m_total)) * 100.0
        rows.append(
            {
                "Condicion": label,
                "Sondas_M": m_total,
                "Identidades_Nid": n_id,
                "Rostros_Detectables_ArcFace": detected_after_mask,
                "Similitud_Coseno_Media": round(float(np.mean(cos_sims)), 4),
                "TAR_at_FAR_1e4_pct": round(tar_pct, 2),
                "Rank1_pct": round(rank1_pct, 2),
                "Umbral_Azar_1_Nid_pct": round(random_guess_pct, 2),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_path / "biometric_rir_results.csv", index=False, encoding="utf-8-sig")
    (out_path / "biometric_rir_results.json").write_text(
        json.dumps({"arcface_pack": auditor.pack_used, "tau_calibrated": round(tau, 4), "results": rows}, indent=2),
        encoding="utf-8",
    )
    print("\n=== AUDITORÍA DE REIDENTIFICACIÓN FACIAL ARCFACE (RIR) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoría Biométrica ArcFace RIR (Sección 3.4.2.B)")
    parser.add_argument("--gallery", default="datasets/face_gallery")
    parser.add_argument("--model", default="weights/best.engine")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    run_biometric_audit(gallery_dir=args.gallery, model_path=args.model, out_dir=args.out_dir)